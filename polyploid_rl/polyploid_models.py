
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from common.rl_base import init_linear as _init_linear


@dataclass
class PolyploidModelConfig:
    """Configuration for per-node-embedding polyploid models."""
    num_hap: int = 4
    per_hap_ctx_dim: int = 3
    embed_dim: int = 32
    hidden_dim: int = 256
    use_flat_mode: bool = False
    # Hand-crafted feature dim. 0 disables fusion. Features are concatenated
    # with node_embed and linearly fused into embed_dim.
    feat_dim: int = 4


def _init_node_encoder(module: nn.Module, cfg: PolyploidModelConfig, n_nodes: int) -> None:
    module.node_embed = nn.Parameter(torch.empty(n_nodes, cfg.embed_dim))
    nn.init.xavier_uniform_(module.node_embed)
    module.feat_dim = int(cfg.feat_dim)
    if module.feat_dim > 0:
        module.feat_fuse = nn.Linear(cfg.embed_dim + module.feat_dim, cfg.embed_dim)
        _init_linear(module.feat_fuse)
        module.register_buffer("node_feats", torch.zeros(n_nodes, module.feat_dim))
    else:
        module.feat_fuse = None
        module.node_feats = None


def _set_node_feats(module: nn.Module, feats: torch.Tensor) -> None:
    buf = getattr(module, "node_feats", None)
    if buf is None:
        return
    src = feats.detach().to(dtype=buf.dtype, device=buf.device)
    n = min(src.shape[0], buf.shape[0])
    k = min(src.shape[1], buf.shape[1])
    buf.zero_()
    buf[:n, :k] = src[:n, :k]


def _encode_graph(module: nn.Module, n: int) -> torch.Tensor:
    h = module.node_embed[:n]
    if module.feat_fuse is not None and module.node_feats is not None:
        h = module.feat_fuse(torch.cat([h, module.node_feats[:n]], dim=-1))
    return h


def _eager_module(module: nn.Module) -> nn.Module:
    """Module that owns the parameters, even if ``module`` was torch.compile'd."""
    return getattr(module, "_orig_mod", module)


class _HostLinear:
    """Read-only CPU copy of one ``nn.Linear``, snapped once per rollout."""

    __slots__ = ("weight", "bias")

    def __init__(self, layer: nn.Linear):
        self.weight = layer.weight.detach().cpu()
        self.bias = None if layer.bias is None else layer.bias.detach().cpu()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias)


class _HostMLP:
    """CPU snapshot of the rollout MLP. Built once, reused for every read."""

    __slots__ = ("flat", "ctx", "hidden", "out", "per_hap")

    def __init__(self, module: nn.Module, *, critic: bool):
        eager = _eager_module(module)
        self.flat = bool(eager._flat_mode)
        if self.flat:
            self.ctx = _HostLinear(eager.ctx_proj[0])
        else:
            self.ctx = _HostLinear(eager.per_hap_proj[0])
        head = eager.value_head if critic else (eager.decoder if self.flat else eager.hap_scorer)
        self.hidden = _HostLinear(head[0])
        self.out = _HostLinear(head[2])
        self.per_hap = None if critic else int(eager.cfg.num_hap)


def _graph_mean(node_embed: torch.Tensor) -> torch.Tensor:
    """``node_embed.mean(dim=0)``, computed once per rollout.

    The embedding does not change during a rollout, so this vector is the
    same on every read. ATen parallelises a reduction once it has more than
    32768 elements. At embed_dim 32 that is ``n > 1024``, and the reduction
    then launches the whole OpenMP pool. That pool is already busy when
    several trainings share the machine, so one tiny mean costs far more
    than the MLP, and it used to be paid twice per read. One call here is
    the same reduction as before; only the repetition is gone, so the
    per-read logits and values do not change. It stays one reduction at
    several thousand reads.
    """
    if node_embed.shape[0] == 0:
        return node_embed.new_zeros(node_embed.shape[1])
    return node_embed.mean(dim=0)


def _snapshot_rollout(actor: nn.Module, critic: nn.Module, n: int):
    """One host copy of the weights, the fused node embedding, and its mean.

    A per-read ``.cpu()`` of the parameters is itself a device sync, which
    is the stall this path exists to avoid. Snapshotting once per rollout
    matches ``encode_graph`` being called once per rollout.
    """
    actor_embed = host_node_embed(actor, n)
    critic_embed = host_node_embed(critic, n)
    return (
        actor_embed,
        critic_embed,
        _graph_mean(actor_embed),
        _graph_mean(critic_embed),
        _HostMLP(actor, critic=False),
        _HostMLP(critic, critic=True),
    )


@torch.no_grad()
def host_node_embed(module: nn.Module, n: int) -> torch.Tensor:
    """``encode_graph`` on the host, once per rollout.

    Called once, then reused for every read. Re-encoding inside the per-read
    loop would multiply the fused embedding by the read count. The fused
    embedding is computed on the training device (one kernel) and copied
    back once; the per-read MLP then runs entirely on the host.
    """
    eager = _eager_module(module)
    return _encode_graph(eager, n).detach().cpu()


@torch.no_grad()
def host_actor_logits(
    mlp: _HostMLP,
    node_embed: torch.Tensor,
    current_idx: torch.Tensor,
    per_hap_ctx: torch.Tensor | None = None,
    context_feats: torch.Tensor | None = None,
    temperature: float = 1.0,
    graph_ctx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Same logits as ``actor.decode``, evaluated on the host.

    Rollout is one read at a time. Launching that MLP on a shared GPU and
    then syncing the sample blocks the epoch once per read. The host path
    uses the identical weights and the identical Linear/ReLU graph, so the
    policy is unchanged; PPO still updates the GPU copy. ``mlp``,
    ``node_embed`` and ``graph_ctx`` come from ``snapshot_rollout`` and are
    reused for every read of the rollout. ``graph_ctx`` is
    ``node_embed.mean(dim=0)``; omitting it recomputes that same mean.
    """
    b = current_idx.shape[0]
    if graph_ctx is None:
        graph_ctx = _graph_mean(node_embed)
    global_graph_ctx = graph_ctx.view(1, -1).expand(b, -1)
    current_ctx = node_embed[current_idx]

    if mlp.flat:
        if context_feats is None:
            raise ValueError("flat_mode requires context_feats")
        ctx_projected = torch.relu(mlp.ctx(context_feats))
        x = torch.cat([current_ctx, global_graph_ctx, ctx_projected], dim=-1)
        hidden = torch.relu(mlp.hidden(x))
        logits = mlp.out(hidden)
    else:
        if per_hap_ctx is None:
            raise ValueError("equivariant mode requires per_hap_ctx")
        K = mlp.per_hap
        per_hap_ctx_proj = torch.relu(mlp.ctx(per_hap_ctx))
        current_ctx_k = current_ctx.unsqueeze(1).expand(-1, K, -1)
        global_graph_ctx_k = global_graph_ctx.unsqueeze(1).expand(-1, K, -1)
        x = torch.cat([current_ctx_k, global_graph_ctx_k, per_hap_ctx_proj], dim=-1)
        hidden = torch.relu(mlp.hidden(x))
        logits = mlp.out(hidden).squeeze(-1)

    temp = max(float(temperature), 1e-4)
    return logits / temp


@torch.no_grad()
def host_critic_values(
    mlp: _HostMLP,
    node_embed: torch.Tensor,
    current_idx: torch.Tensor,
    per_hap_ctx: torch.Tensor | None = None,
    context_feats: torch.Tensor | None = None,
    graph_ctx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Same values as ``critic.decode``, evaluated on the host.

    ``graph_ctx`` is ``node_embed.mean(dim=0)`` from ``snapshot_rollout``.
    Omitting it recomputes that same mean.
    """
    b = current_idx.shape[0]
    if graph_ctx is None:
        graph_ctx = _graph_mean(node_embed)
    global_graph_ctx = graph_ctx.view(1, -1).expand(b, -1)
    current_ctx = node_embed[current_idx]

    if mlp.flat:
        if context_feats is None:
            raise ValueError("flat_mode requires context_feats")
        ctx_projected = torch.relu(mlp.ctx(context_feats))
        x = torch.cat([current_ctx, global_graph_ctx, ctx_projected], dim=-1)
    else:
        if per_hap_ctx is None:
            raise ValueError("equivariant mode requires per_hap_ctx")
        pooled_hap_ctx_proj = torch.relu(mlp.ctx(per_hap_ctx.mean(dim=1)))
        x = torch.cat([current_ctx, global_graph_ctx, pooled_hap_ctx_proj], dim=-1)

    hidden = torch.relu(mlp.hidden(x))
    return mlp.out(hidden).squeeze(-1)


def snapshot_rollout(actor: nn.Module, critic: nn.Module, n: int):
    """Public wrapper so trainers do not depend on the private snapshot type."""
    return _snapshot_rollout(actor, critic, n)


class PolyploidActor(nn.Module):
    """Actor for polyploid assembly with per-node embeddings.

    Two modes:
    - flat_mode: ctx_proj + decoder for 1-dim context
    - equivariant: hap_scorer for K-dim per-hap context (default)
    """

    def __init__(self, cfg: PolyploidModelConfig, n_nodes: int):
        super().__init__()
        self.cfg = cfg
        _init_node_encoder(self, cfg, n_nodes)

        self._flat_mode = cfg.use_flat_mode

        if self._flat_mode:
            self.ctx_proj = nn.Sequential(
                nn.Linear(cfg.per_hap_ctx_dim, cfg.embed_dim),
                nn.ReLU(),
            )
            _init_linear(self.ctx_proj[0])
            self.decoder = nn.Sequential(
                nn.Linear(cfg.embed_dim * 3, cfg.hidden_dim),
                nn.ReLU(),
                nn.Linear(cfg.hidden_dim, cfg.num_hap),
            )
            head = self.decoder
        else:
            self.per_hap_proj = nn.Sequential(
                nn.Linear(cfg.per_hap_ctx_dim, cfg.embed_dim),
                nn.ReLU(),
            )
            _init_linear(self.per_hap_proj[0])

            scorer_in = cfg.embed_dim * 3
            self.hap_scorer = nn.Sequential(
                nn.Linear(scorer_in, cfg.hidden_dim),
                nn.ReLU(),
                nn.Linear(cfg.hidden_dim, 1),
            )
            head = self.hap_scorer

        for m in head:
            if isinstance(m, nn.Linear):
                _init_linear(m)

    def set_node_feats(self, feats: torch.Tensor) -> None:
        """Copy a precomputed [n, feat_dim] feature matrix into the frozen buffer."""
        _set_node_feats(self, feats)

    def encode_graph(self, n: int) -> torch.Tensor:
        """Fuse the first n learnable IDs with standardized hand-crafted features."""
        return _encode_graph(self, n)

    def decode(
        self,
        node_embed: torch.Tensor,
        current_idx: torch.Tensor,
        per_hap_ctx: torch.Tensor | None = None,
        context_feats: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        b = current_idx.shape[0]
        K = self.cfg.num_hap
        global_graph_ctx = node_embed.mean(dim=0, keepdim=True).expand(b, -1)
        current_ctx = node_embed[current_idx]

        if self._flat_mode:
            if context_feats is None:
                raise ValueError("flat_mode requires context_feats")
            ctx_projected = self.ctx_proj(context_feats)
            x = torch.cat([current_ctx, global_graph_ctx, ctx_projected], dim=-1)
            logits = self.decoder(x)
        else:
            if per_hap_ctx is None:
                raise ValueError("equivariant mode requires per_hap_ctx")
            per_hap_ctx_proj = self.per_hap_proj(per_hap_ctx)
            current_ctx_k = current_ctx.unsqueeze(1).expand(-1, K, -1)
            global_graph_ctx_k = global_graph_ctx.unsqueeze(1).expand(-1, K, -1)
            x = torch.cat([current_ctx_k, global_graph_ctx_k, per_hap_ctx_proj], dim=-1)
            logits = self.hap_scorer(x).squeeze(-1)

        temp = max(float(temperature), 1e-4)
        return logits / temp

    def forward(
        self,
        n: int,
        current_idx: torch.Tensor | None = None,
        per_hap_ctx: torch.Tensor | None = None,
        context_feats: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        h = self.encode_graph(n)
        return self.decode(h, current_idx, per_hap_ctx=per_hap_ctx,
                           context_feats=context_feats, temperature=temperature)


class PolyploidCritic(nn.Module):
    """Critic for polyploid assembly with per-node embeddings."""

    def __init__(self, cfg: PolyploidModelConfig, n_nodes: int):
        super().__init__()
        self.cfg = cfg
        _init_node_encoder(self, cfg, n_nodes)

        self._flat_mode = cfg.use_flat_mode

        if self._flat_mode:
            self.ctx_proj = nn.Sequential(
                nn.Linear(cfg.per_hap_ctx_dim, cfg.embed_dim),
                nn.ReLU(),
            )
            _init_linear(self.ctx_proj[0])
            self.value_head = nn.Sequential(
                nn.Linear(cfg.embed_dim * 3, cfg.hidden_dim),
                nn.ReLU(),
                nn.Linear(cfg.hidden_dim, 1),
            )
        else:
            self.per_hap_proj = nn.Sequential(
                nn.Linear(cfg.per_hap_ctx_dim, cfg.embed_dim),
                nn.ReLU(),
            )
            _init_linear(self.per_hap_proj[0])

            value_in = cfg.embed_dim * 3
            self.value_head = nn.Sequential(
                nn.Linear(value_in, cfg.hidden_dim),
                nn.ReLU(),
                nn.Linear(cfg.hidden_dim, 1),
            )

        for m in self.value_head:
            if isinstance(m, nn.Linear):
                _init_linear(m)

    def set_node_feats(self, feats: torch.Tensor) -> None:
        _set_node_feats(self, feats)

    def encode_graph(self, n: int) -> torch.Tensor:
        return _encode_graph(self, n)

    def decode(
        self,
        node_embed: torch.Tensor,
        current_idx: torch.Tensor,
        per_hap_ctx: torch.Tensor | None = None,
        context_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = current_idx.shape[0]
        global_graph_ctx = node_embed.mean(dim=0, keepdim=True).expand(b, -1)
        current_ctx = node_embed[current_idx]

        if self._flat_mode:
            if context_feats is None:
                raise ValueError("flat_mode requires context_feats")
            ctx_projected = self.ctx_proj(context_feats)
            x = torch.cat([current_ctx, global_graph_ctx, ctx_projected], dim=-1)
        else:
            if per_hap_ctx is None:
                raise ValueError("equivariant mode requires per_hap_ctx")
            pooled_hap_ctx_proj = self.per_hap_proj(per_hap_ctx.mean(dim=1))
            x = torch.cat([current_ctx, global_graph_ctx, pooled_hap_ctx_proj], dim=-1)

        return self.value_head(x).squeeze(-1)

    def forward(
        self,
        n: int,
        current_idx: torch.Tensor | None = None,
        per_hap_ctx: torch.Tensor | None = None,
        context_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.encode_graph(n)
        return self.decode(h, current_idx, per_hap_ctx=per_hap_ctx,
                           context_feats=context_feats)
