from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch

from common.mec import MECEvaluator, MECResult
from common.swer import SWEREvaluator
from common.utils import (
    NODE_ORDER_MODES,
    format_hap_counts,
    get_device,
    save_matrix_txt,
    save_best_assignment_txt,
)
from .polyploid_graph_builder import PolyploidReadGraph
from .polyploid_models import (
    PolyploidModelConfig,
    PolyploidActor,
    PolyploidCritic,
    host_actor_logits,
    host_critic_values,
    snapshot_rollout,
)
from .polyploid_ppo import PPOAgent, PPOConfig, RolloutBatch
from .node_features import compute_handcrafted_features, handcrafted_feat_dim
from common.rl_base import BaseRLTrainer


@dataclass
class DiploidTrainConfig:
    """Training configuration for diploid (K=2) flat mode."""
    device: str = "cuda:0"
    num_hap: int = 2
    epochs: int = 600
    node_order_mode: str = "hybrid"
    degree_first_prob: float = 0.6

    local_corr_reward_coef: float = 1.0

    ils_local_passes: int = 2
    ils_tabu_epochs: int = 3
    ils_kick_ratio: float = 0.08
    ils_max_iters: int = 3
    enable_ils: bool = True

    # Same range as config.py::DEFAULT_CONFIG and the manuscript (Materials and methods)
    # ("basic policy temperature anneals linearly from 2.2 to 0.5"). Every
    # entry point passes these explicitly, so the defaults only apply to a bare
    # ``DiploidTrainConfig()``; they match the paper so that reading this class
    # in isolation cannot suggest a different schedule for the diploid model.
    enable_temperature: bool = True
    temperature_start: float = 2.2
    temperature_end: float = 0.5
    adaptive_entropy_threshold: float = 0.15
    adaptive_boost_factor: float = 1.5

    use_torch_compile: bool = True
    output_dir: str = "outputs_diploid_rl"

    profiler_interval: int = 20
    record_mec_curve: bool = False


@dataclass
class GraphInstance:
    name: str
    source_path: str
    graph: PolyploidReadGraph
    adj: torch.Tensor
    adj_no_self: torch.Tensor
    read_count: int
    n_snps: int
    snv_matrix: torch.Tensor
    adj_no_self_np: np.ndarray = None
    abs_corr_degree_np: np.ndarray = None
    confidence_order: torch.Tensor | None = None
    confidence_score: torch.Tensor | None = None
    node_feats: torch.Tensor | None = None
    best_mec: float = float("inf")
    best_result: MECResult | None = None
    best_labels: np.ndarray | None = None
    best_swer: float | None = None
    swer_evaluator: SWEREvaluator | None = None


class DiploidRLTrainer(BaseRLTrainer):
    """Diploid (K=2) RL trainer with flat context mode.

    Key features:
    - 1-dim flat context: [per_hap_corr]
    - Sign-aware local consistency reward
    """

    def __init__(
        self,
        instances: list[GraphInstance],
        actor: PolyploidActor,
        critic: PolyploidCritic,
        ppo_cfg: PPOConfig,
        train_cfg: DiploidTrainConfig,
        evaluator: MECEvaluator,
    ):
        if train_cfg.num_hap != 2:
            raise ValueError("DiploidRLTrainer requires num_hap=2.")
        if train_cfg.node_order_mode not in NODE_ORDER_MODES:
            raise ValueError(
                f"node_order_mode={train_cfg.node_order_mode!r} not valid."
            )
        if not (0.0 <= train_cfg.degree_first_prob <= 1.0):
            raise ValueError("degree_first_prob must be in [0, 1].")

        self.instances = instances
        self.train_cfg = train_cfg
        self.evaluator = evaluator
        self.device = get_device(str(train_cfg.device))

        actor = actor.to(self.device)
        critic = critic.to(self.device)

        if train_cfg.use_torch_compile and hasattr(torch, "compile"):
            try:
                actor = torch.compile(actor)
                critic = torch.compile(critic)
                print("[Init] torch.compile enabled for actor/critic")
            except Exception as exc:
                print(f"[Init] torch.compile failed ({exc}), using eager mode")

        self.actor = actor
        self.critic = critic
        self.agent = PPOAgent(self.actor, self.critic, ppo_cfg, self.device)
        self._initial_actor_state = self._snapshot_state_dict(self.actor)
        self._initial_critic_state = self._snapshot_state_dict(self.critic)
        self._recent_entropies: list[float] = []

    def _temperature(self, epoch: int, avg_entropy: float | None = None) -> float:
        """Temperature annealing with adaptive entropy boost."""
        if not self.train_cfg.enable_temperature:
            return 1.0
        total = max(self.train_cfg.epochs - 1, 1)
        ratio = min(max(epoch / total, 0.0), 1.0)
        base = self.train_cfg.temperature_start + ratio * (
            self.train_cfg.temperature_end - self.train_cfg.temperature_start
        )
        if avg_entropy is not None:
            max_entropy = float(np.log(self.train_cfg.num_hap))
            entropy_ratio = avg_entropy / max(max_entropy, 1e-8)
            if entropy_ratio < self.train_cfg.adaptive_entropy_threshold:
                base *= self.train_cfg.adaptive_boost_factor
        return float(base)


    def _confidence_score(self, instance: GraphInstance) -> torch.Tensor:
        """Coverage + degree score, cached on the instance."""
        if instance.confidence_score is not None:
            return instance.confidence_score
        n = instance.read_count
        coverage = (instance.snv_matrix != 0).sum(dim=1).float() / max(float(instance.n_snps), 1.0)
        deg = instance.adj_no_self.sum(dim=1).float() / max(float(n), 1.0)
        instance.confidence_score = coverage + 0.5 * deg
        return instance.confidence_score

    def _confidence_order(self, instance: GraphInstance) -> torch.Tensor:
        """Coverage + degree score descending order (cached)."""
        if instance.confidence_order is not None:
            return instance.confidence_order
        instance.confidence_order = torch.argsort(-self._confidence_score(instance))
        return instance.confidence_order


    def _compute_flat_context_np(
        self,
        instance: GraphInstance,
        assignments_np: np.ndarray,
        current_idx: int,
    ) -> np.ndarray:
        neighbors = instance.adj_no_self_np[current_idx]
        assigned_mask = assignments_np >= 0
        nbr_assigned = neighbors & assigned_mask

        if not nbr_assigned.any():
            return np.array([0.0, 0.0], dtype=np.float32)

        corr_row = instance.graph.corr[current_idx]
        nbr_idx = np.nonzero(nbr_assigned)[0]
        corr_vals = corr_row[nbr_idx]
        neigh_labels = assignments_np[nbr_idx]
        abs_sum = float(np.abs(corr_vals).sum(dtype=np.float32)) + 1e-8

        evidence = np.zeros(2, dtype=np.float32)
        for k in [0, 1]:
            mask = (neigh_labels == k)
            evidence[k] = float(corr_vals[mask].sum(dtype=np.float32)) / abs_sum if mask.any() else 0.0

        return evidence

    def _compute_reward_np(
        self,
        instance: GraphInstance,
        assignments_np: np.ndarray,
        current_idx: int,
    ) -> float:
        """Diploid reward: simple local consistency only."""
        r_corr = self._local_consistency_reward_np(instance, assignments_np, current_idx)
        reward = float(self.train_cfg.local_corr_reward_coef) * r_corr
        return float(reward)

    @torch.no_grad()
    def _rollout(
        self,
        instance: GraphInstance,
        temperature: float,
        epoch: int,
    ) -> tuple[RolloutBatch, MECResult, np.ndarray, float, dict[str, float]]:
        """Sample one full episode for diploid flat mode."""
        n = instance.read_count
        profile = {"ctx": 0.0, "actor_critic": 0.0, "reward": 0.0}

        # One forward per read. On a shared GPU each of those launches is
        # queued behind the other process and then synced with ``.item()``,
        # so the epoch time becomes (reads x scheduling latency). The host
        # path is the same Linear/ReLU graph on the same weights (see
        # ``host_actor_logits``); only the device the step runs on changes.
        # The node embedding is encoded once per rollout, as before.
        # PPO still updates the GPU parameters.
        actor_embed, critic_embed, actor_ctx, critic_ctx, actor_mlp, critic_mlp = snapshot_rollout(
            self.actor, self.critic, n
        )
        order = self._build_order(instance)
        order_np = order.detach().to("cpu").numpy()

        assignments_np = np.full(n, -1, dtype=np.int64)

        actions_buf = np.empty(n, dtype=np.int64)
        logps_buf = np.empty(n, dtype=np.float32)
        values_buf = np.empty(n, dtype=np.float32)
        entropy_buf = np.empty(n, dtype=np.float32)
        ep_context_feats: list[np.ndarray] = []
        ep_rewards: list[float] = []

        for step in range(n):
            current_idx = int(order_np[step])

            t0 = time.perf_counter()
            context_feats_np = self._compute_flat_context_np(
                instance, assignments_np, current_idx
            )
            profile["ctx"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            idx_t = torch.tensor([current_idx], dtype=torch.long)
            context_feats_t = torch.from_numpy(context_feats_np).unsqueeze(0)

            logits = host_actor_logits(
                actor_mlp,
                actor_embed,
                idx_t,
                context_feats=context_feats_t,
                temperature=temperature,
                graph_ctx=actor_ctx,
            )
            dist = torch.distributions.Categorical(logits=logits)
            action_t = dist.sample()
            log_prob_t = dist.log_prob(action_t)
            entropy_t = dist.entropy()
            value_t = host_critic_values(
                critic_mlp,
                critic_embed,
                idx_t,
                context_feats=context_feats_t,
                graph_ctx=critic_ctx,
            )
            action = int(action_t)
            actions_buf[step] = action
            logps_buf[step] = float(log_prob_t)
            values_buf[step] = float(value_t)
            entropy_buf[step] = float(entropy_t)
            profile["actor_critic"] += time.perf_counter() - t0

            assignments_np[current_idx] = action

            t0 = time.perf_counter()
            reward = self._compute_reward_np(
                instance=instance,
                assignments_np=assignments_np,
                current_idx=current_idx,
            )
            profile["reward"] += time.perf_counter() - t0
            ep_context_feats.append(context_feats_np)
            ep_rewards.append(reward)

        eval_result = self.evaluator.evaluate(instance.graph.snv_matrix, assignments_np)
        eval_labels = assignments_np.astype(np.int64).copy()

        rewards_t = torch.as_tensor(ep_rewards, dtype=torch.float32, device=self.device)
        values_t = torch.as_tensor(values_buf, dtype=torch.float32, device=self.device)
        dones_t = torch.zeros(n, dtype=torch.float32, device=self.device)
        dones_t[-1] = 1.0
        returns_t, adv_t = self.agent.compute_returns_and_advantages(rewards_t, values_t, dones_t)

        batch = RolloutBatch(
            current_idx=torch.as_tensor(order_np, dtype=torch.long, device=self.device),
            context_feats=torch.as_tensor(np.stack(ep_context_feats, axis=0), dtype=torch.float32, device=self.device),
            actions=torch.as_tensor(actions_buf, dtype=torch.long, device=self.device),
            old_log_probs=torch.as_tensor(logps_buf, dtype=torch.float32, device=self.device),
            returns=returns_t,
            advantages=adv_t,
        )

        avg_entropy = float(entropy_buf.mean()) if n else 0.0

        return (
            batch,
            eval_result,
            eval_labels,
            avg_entropy,
            profile,
        )

    def _run_final_ils(self, instance: GraphInstance) -> None:
        if instance.best_result is None or instance.best_labels is None:
            return
        hbc = self._build_hap_base_counts(
            instance.graph.snv_matrix, instance.best_labels, self.train_cfg.num_hap
        )
        final_result, final_labels, _ = self._iterated_local_search(
            instance,
            instance.best_labels,
            hbc,
            np.asarray(instance.best_result.hap_counts, dtype=np.int64).copy(),
        )
        if float(final_result.mec) < float(instance.best_mec):
            instance.best_mec = float(final_result.mec)
            instance.best_result = final_result
            instance.best_labels = final_labels

    def train(self) -> dict[str, float]:
        print(f"[Train] Diploid (K=2) flat-mode trainer")
        print(f"[Train] single-track rollout, ILS post-hoc refinement ON")
        print("[Train] SWER policy: exact, computed once on the best-MEC result")

        self.mec_curve_rows: list[tuple[str, int, float, float]] = []
        for instance in self.instances:
            self._reset_instance_run_state(instance)
            self._reset_to_initial_model()
            self._attach_node_feats(instance)
            self._recent_entropies = []

            adaptive_gamma = self._adaptive_gamma(instance.read_count)
            original_gamma = self.agent.cfg.gamma
            self.agent.cfg.gamma = adaptive_gamma

            print(f"[Train] start graph={instance.name} from initialized model")
            print(f"[Train] reads={instance.read_count}, adaptive_gamma={adaptive_gamma:.4f} (default={original_gamma:.2f})")

            for epoch in range(1, self.train_cfg.epochs + 1):
                avg_recent_entropy = float(np.mean(self._recent_entropies)) if self._recent_entropies else None
                temperature = self._temperature(epoch - 1, avg_entropy=avg_recent_entropy)

                (
                    batch,
                    epoch_best_result,
                    epoch_best_labels,
                    sample_entropy,
                    profile,
                ) = self._rollout(
                    instance=instance,
                    temperature=temperature,
                    epoch=epoch,
                )

                self._recent_entropies.append(sample_entropy)
                if len(self._recent_entropies) > 20:
                    self._recent_entropies.pop(0)

                self.agent.update(
                    batch=batch,
                    n=instance.read_count,
                    temperature=temperature,
                    entropy_coef=self._entropy_coef(epoch),
                )

                new_mec = float(epoch_best_result.mec)
                is_global_best = new_mec <= instance.best_mec
                if is_global_best:
                    instance.best_mec = new_mec
                    instance.best_result = epoch_best_result
                    instance.best_labels = epoch_best_labels

                if self.train_cfg.record_mec_curve:
                    self.mec_curve_rows.append(
                        (instance.name, epoch, float(epoch_best_result.mec), float(instance.best_mec))
                    )

                self._save_best_outputs(
                    instance=instance,
                    phase="pretrain",
                    result=epoch_best_result,
                    labels=epoch_best_labels,
                    is_global_best=is_global_best,
                    swer=None,
                )

                if is_global_best:
                    hap_counts_text = format_hap_counts(epoch_best_result.hap_counts)
                    # Calculate entropy ratio for logging
                    max_entropy = float(np.log(self.train_cfg.num_hap))
                    entropy_ratio = sample_entropy / max(max_entropy, 1e-8)
                    # print(
                    #     f"[Epoch {epoch:03d}] "
                    #     f"MEC={epoch_best_result.mec:.2f} BestMEC={instance.best_mec:.2f} "
                    #     f"hap_reads={hap_counts_text} "
                    #     f"entropy={sample_entropy:.4f} ent_ratio={entropy_ratio:.3f} temp={temperature:.3f}"
                    # )

                if (
                    int(self.train_cfg.profiler_interval) > 0
                    and (epoch % int(self.train_cfg.profiler_interval) == 0)
                ):
                    profile_total = float(sum(profile.values()))
                    # print(
                    #     f"[Profile Epoch {epoch:03d}] "
                    #     f"ctx={profile['ctx']:.3f}s "
                    #     f"actor_critic={profile['actor_critic']:.3f}s "
                    #     f"reward={profile['reward']:.3f}s "
                    #     f"total={profile_total:.3f}s"
                    # )
                # MEC 0 is optimal: later epochs and ILS cannot improve it.
                if new_mec == 0.0:
                    print(f"[Train] MEC=0 at epoch {epoch:03d}; stop early, skip ILS")
                    break

            if self.train_cfg.enable_ils and float(instance.best_mec) > 0.0:
                self._run_final_ils(instance)

            if (
                instance.best_result is not None
                and instance.best_labels is not None
            ):
                final_swer = self._evaluate_swer(
                    instance,
                    instance.best_result.haplotypes,
                )
                instance.best_swer = final_swer
                self._save_best_outputs(
                    instance=instance,
                    phase="pretrain",
                    result=instance.best_result,
                    labels=instance.best_labels,
                    is_global_best=True,
                    swer=final_swer,
                )
        return self.summarize()


def make_diploid_instances(
    graph_items: list[tuple[str, str, PolyploidReadGraph]],
    device: torch.device,
    num_hap: int = 2,
) -> list[GraphInstance]:
    """Build GraphInstance list for diploid (K=2).

    Standardized hand-crafted features are attached for the node encoder.
    Read order is decided at rollout time by ``train_cfg.node_order_mode``.
    """
    instances: list[GraphInstance] = []
    for name, src_path, g in graph_items:
        tensors = g.to_torch(device=device)
        adj = tensors["adj"]
        adj_no_self = adj.clone()
        adj_no_self.fill_diagonal_(False)

        swer_evaluator: SWEREvaluator | None = None
        try:
            swer_evaluator = SWEREvaluator.from_snv_matrix_path(
                src_path,
                num_hap=num_hap,
            )
        except (FileNotFoundError, OSError, ValueError):
            swer_evaluator = None

        adj_no_self_np = np.array(g.adjacency, dtype=bool, copy=True)
        np.fill_diagonal(adj_no_self_np, False)
        abs_corr_degree_np = np.sum(np.abs(g.corr), axis=1, dtype=np.float32)
        n_reads = int(g.snv_matrix.shape[0])
        feat_np = compute_handcrafted_features(
            g.snv_matrix,
            adj_no_self_np,
            Dbar=None,
            include_dosage=False,
        )
        node_feats = torch.from_numpy(np.ascontiguousarray(feat_np)).float()

        instances.append(
            GraphInstance(
                name=name,
                source_path=src_path,
                graph=g,
                adj=adj,
                adj_no_self=adj_no_self,
                read_count=n_reads,
                n_snps=int(g.snv_matrix.shape[1]),
                snv_matrix=tensors["snv_matrix"],
                adj_no_self_np=adj_no_self_np,
                abs_corr_degree_np=abs_corr_degree_np,
                node_feats=node_feats,
                swer_evaluator=swer_evaluator,
            )
        )
    return instances


def make_diploid_models(
    *,
    embed_dim: int | None = None,
    hidden_dim: int | None = None,
    n_nodes: int | None = None,
) -> tuple[PolyploidActor, PolyploidCritic]:
    """Create diploid (K=2) flat-mode actor and critic.

    Uses flat_mode architecture: 1-dim context [per_hap_corr] with ctx_proj + decoder.
    This is distinct from equivariant mode which uses hap_scorer.
    Hand-crafted features are concatenated with the learnable node ID and
    linearly fused into embed_dim.
    """
    if n_nodes is None:
        raise ValueError("n_nodes is required for per-node embedding models.")

    model_cfg = PolyploidModelConfig(
        num_hap=2,
        per_hap_ctx_dim=2,  # Diploid flat mode: 2-dim flat context [evidence_hap0, evidence_hap1]
        use_flat_mode=True,  # Enable flat mode
        feat_dim=handcrafted_feat_dim(2),
    )
    if embed_dim is not None:
        model_cfg.embed_dim = int(embed_dim)
    if hidden_dim is not None:
        model_cfg.hidden_dim = int(hidden_dim)

    actor = PolyploidActor(model_cfg, n_nodes=n_nodes)
    critic = PolyploidCritic(model_cfg, n_nodes=n_nodes)

    return actor, critic
