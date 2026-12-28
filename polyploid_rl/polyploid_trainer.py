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
class TrainConfig:
    device: str = "cuda:0"
    num_hap: int = 4
    epochs: int = 600
    node_order_mode: str = "confidence"  # Default for polyploid mode
    degree_first_prob: float = 0.6

    local_corr_reward_coef: float = 1.0
    consensus_delta_reward_coef: float = 1.5
    likelihood_reward_coef: float = 0.2
    ambiguity_temperature: float = 1.0
    use_prob_guidance: bool = True

    ils_local_passes: int = 2
    ils_tabu_epochs: int = 3
    ils_kick_ratio: float = 0.08
    ils_max_iters: int = 3
    enable_ils: bool = True

    enable_temperature: bool = True
    temperature_start: float = 2.2
    temperature_end: float = 0.5

    # Diploid (K=2) adaptive entropy exploration. The adaptive boost is the only
    # K=2-specific exploration setting: the base annealing range is shared with
    # the polyploid configuration (``temperature_start``/``temperature_end``),
    # so diploid and polyploid both anneal 2.2 -> 0.5.
    adaptive_entropy_threshold: float = 0.15
    adaptive_boost_factor: float = 1.5

    use_torch_compile: bool = True
    output_dir: str = "outputs_polyploid_rl"

    # Main-model policy for K>10: zero the likelihood reward coefficient at
    # trainer construction. The reward-ablation variants (full / -C / -L / -CL)
    # must keep the literal coefficients to stay comparable, so the run scripts
    # pass False for them (see common/ablation.py::REWARD_ABLATIONS).
    auto_zero_likelihood_above_k: bool = True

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
    Dbar: torch.Tensor
    epsilon_hat: float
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


class PolyploidRLTrainer(BaseRLTrainer):
    """Polyploid stepwise RL trainer with ILS refinement."""

    def __init__(
        self,
        instances: list[GraphInstance],
        actor: PolyploidActor,
        critic: PolyploidCritic,
        ppo_cfg: PPOConfig,
        train_cfg: TrainConfig,
        evaluator: MECEvaluator,
    ):
        if train_cfg.num_hap < 2:
            raise ValueError("num_hap must be >= 2.")
        if train_cfg.node_order_mode not in NODE_ORDER_MODES:
            raise ValueError(f"node_order_mode={train_cfg.node_order_mode!r} not valid.")
        if not (0.0 <= train_cfg.degree_first_prob <= 1.0):
            raise ValueError("degree_first_prob must be in [0, 1].")
        # K>10 uses the no_likelihood_reward setting: zero only the likelihood
        # term. ILS, consensus-delta, and local-correlation rewards stay as
        # configured. K<=10 is unchanged. Reward-ablation runs that must keep
        # the literal coefficients opt out via
        # ``auto_zero_likelihood_above_k=False``.
        if int(train_cfg.num_hap) > 10 and bool(
            getattr(train_cfg, "auto_zero_likelihood_above_k", True)
        ):
            train_cfg.likelihood_reward_coef = 0.0
        # Log the coefficients the trainer will actually use, so a run can be
        # identified from its console output alone (K>10 policy included).
        print(
            f"[Init] num_hap={int(train_cfg.num_hap)} "
            f"reward_coefs(local_corr={float(train_cfg.local_corr_reward_coef):.2f}, "
            f"consensus_delta={float(train_cfg.consensus_delta_reward_coef):.2f}, "
            f"likelihood={float(train_cfg.likelihood_reward_coef):.2f}) "
            f"K>10_auto_zero="
            f"{'on' if bool(getattr(train_cfg, 'auto_zero_likelihood_above_k', True)) else 'off'}"
        )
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
        self._last_profile: dict[str, float] = {}

        # Diploid (K=2) adaptive entropy tracking
        self._recent_entropies: list[float] = []

    def _temperature(self, epoch: int, avg_entropy: float | None = None) -> float:
        """Temperature annealing, identical for every ploidy.

        All ploidies anneal linearly from ``temperature_start`` to
        ``temperature_end`` (2.2 -> 0.5 by default, as stated in the
        manuscript (Materials and methods)). K=2 additionally gets the adaptive entropy boost,
        which can raise the current epoch's temperature above the annealed
        value; K>=3 uses the annealed value as is.
        """
        if not self.train_cfg.enable_temperature:
            return 1.0

        K = int(self.train_cfg.num_hap)

        # Linear annealing (same range for diploid and polyploid).
        total = max(self.train_cfg.epochs - 1, 1)
        ratio = min(max(epoch / total, 0.0), 1.0)
        base = self.train_cfg.temperature_start + ratio * (
            self.train_cfg.temperature_end - self.train_cfg.temperature_start
        )

        # Adaptive entropy boost (K=2 only)
        if K == 2 and avg_entropy is not None:
            max_entropy = float(np.log(K))
            entropy_ratio = avg_entropy / max(max_entropy, 1e-8)
            if entropy_ratio < self.train_cfg.adaptive_entropy_threshold:
                base *= self.train_cfg.adaptive_boost_factor

        return float(base)


    def _confidence_score(self, instance: GraphInstance) -> torch.Tensor:
        """Coverage + degree (+ dosage) score, cached on the instance."""
        if instance.confidence_score is not None:
            return instance.confidence_score

        n = instance.read_count
        coverage = (instance.snv_matrix != 0).sum(dim=1).float() / max(float(instance.n_snps), 1.0)
        deg = instance.adj_no_self.sum(dim=1).float() / max(float(n), 1.0)
        score = coverage + 0.5 * deg
        if self.train_cfg.use_prob_guidance:
            max_Dbar = instance.Dbar.max(dim=-1)[0]
            valid = instance.snv_matrix != 0
            read_dosage_conf = torch.zeros(n, device=self.device, dtype=torch.float32)
            for i in range(n):
                pos = valid[i].nonzero(as_tuple=False).squeeze(1)
                if pos.numel() > 0:
                    read_dosage_conf[i] = max_Dbar[pos].mean()
            score = score + read_dosage_conf
        instance.confidence_score = score
        return score

    def _confidence_order(self, instance: GraphInstance) -> torch.Tensor:
        """Confidence score descending order (cached)."""
        if instance.confidence_order is not None:
            return instance.confidence_order
        instance.confidence_order = torch.argsort(-self._confidence_score(instance))
        return instance.confidence_order


    # -----------------------------------------------------------------------
    # Batched per-hap contexts (GPU-efficient)
    # -----------------------------------------------------------------------

    def _compute_per_hap_contexts_np(
        self,
        instance: GraphInstance,
        assignments_np: np.ndarray,
        hap_base_counts_np: np.ndarray,
        current_idx: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-haplotype context for assembly.

        Diploid (K=2): 1-dim context [per_hap_corr] only
        Polyploid (K≥3): 3-dim context [per_hap_corr, consensus_delta, logL]

            [0] per_hap_corr: weighted correlation with each haplotype
            [1] consensus_delta: MEC change if assigned to each haplotype (K≥3 only)
            [2] logL: dosage posterior log-likelihood for each haplotype (K≥3 only)
        """
        K = int(self.train_cfg.num_hap)
        is_diploid = (K == 2)

        corr_row = instance.graph.corr[current_idx]
        neighbors = instance.adj_no_self_np[current_idx]
        abs_corr_sum = float(instance.abs_corr_degree_np[current_idx]) + 1e-8

        per_hap_corr_np = np.zeros(K, dtype=np.float32)
        nbr_assigned = neighbors & (assignments_np >= 0)
        if nbr_assigned.any():
            nbr_idx = np.nonzero(nbr_assigned)[0]
            nbr_lbl = assignments_np[nbr_idx]
            in_range = (nbr_lbl >= 0) & (nbr_lbl < K)
            nbr_idx = nbr_idx[in_range]
            nbr_lbl = nbr_lbl[in_range]
            if nbr_idx.size > 0:
                np.add.at(per_hap_corr_np, nbr_lbl, corr_row[nbr_idx])
        per_hap_corr_np = per_hap_corr_np / abs_corr_sum

        # Diploid mode: return 1-dim context [per_hap_corr] only
        if is_diploid:
            per_hap_ctx_np = per_hap_corr_np[:, None].astype(np.float32)  # [K, 1]
            logL_np = np.zeros(K, dtype=np.float32)  # dummy for interface consistency
            return per_hap_ctx_np, logL_np

        # Polyploid mode: 3-dim context [per_hap_corr, consensus_delta, logL]
        read_snps = instance.graph.snv_matrix[current_idx]
        valid_mask = read_snps != 0
        num_valid = int(valid_mask.sum())
        consensus_delta_np = np.zeros(K, dtype=np.float32)
        logL_np = np.zeros(K, dtype=np.float32)
        use_prob_guidance = bool(self.train_cfg.use_prob_guidance)

        if num_valid > 0:
            valid_positions = np.nonzero(valid_mask)[0]
            bases = read_snps[valid_positions].astype(np.int64) - 1

            counts_local = hap_base_counts_np[:, valid_positions, :]
            maj_count_before = counts_local.max(axis=-1)
            counts_after = counts_local.copy()
            k_idx = np.arange(K)[:, None]
            v_idx = np.arange(num_valid)[None, :]
            bases_bcast = np.broadcast_to(bases[None, :], (K, num_valid))
            counts_after[k_idx, v_idx, bases_bcast] += 1
            maj_count_after = counts_after.max(axis=-1)

            if float(self.train_cfg.consensus_delta_reward_coef) > 0.0:
                consensus_delta_np = (
                    (1.0 + maj_count_before - maj_count_after).sum(axis=-1).astype(np.float32) / float(num_valid)
                )

            if use_prob_guidance:
                eps = max(float(instance.epsilon_hat), 1e-8)
                Dbar_local = instance.graph.Dbar[valid_positions, :]
                counts_local_f = counts_local.astype(np.float32)
                total = counts_local_f.sum(axis=-1)
                alpha = 1.0
                phi = (counts_local_f + alpha * Dbar_local[None, :, :]) / (
                    total[:, :, None] + alpha + 1e-8
                )
                phi_b = np.take_along_axis(phi, bases_bcast[:, :, None], axis=-1).squeeze(-1)
                prob = (1.0 - eps) * phi_b + eps / 3.0 * (1.0 - phi_b)
                logL_np = np.log(prob + 1e-12).sum(axis=-1).astype(np.float32) / float(num_valid)

        per_hap_ctx_np = np.stack(
            [
                per_hap_corr_np,
                consensus_delta_np,
                logL_np,
            ],
            axis=-1,
        ).astype(np.float32)

        return per_hap_ctx_np, logL_np

    def _step_context_np(
        self,
        instance: GraphInstance,
        assignments_np: np.ndarray,
        hap_base_counts_np: np.ndarray,
        current_idx: int,
        step: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-haplotype context for assembly.

        Diploid (K=2):
            per_hap_ctx_np: [K, 1] array with [per_hap_corr]
            logL_np: [K] dummy zeros (unused)

        Polyploid (K≥3):
            per_hap_ctx_np: [K, 3] array with [per_hap_corr, consensus_delta, logL]
            logL_np: [K] array with log-likelihood (used for reward computation)
        """
        per_hap_ctx_np, logL_np = self._compute_per_hap_contexts_np(
            instance,
            assignments_np,
            hap_base_counts_np,
            current_idx,
        )

        return per_hap_ctx_np, logL_np

    # -----------------------------------------------------------------------
    # Reward helpers
    # -----------------------------------------------------------------------


    def _compute_ppo_reward_np(
        self,
        instance: GraphInstance,
        assignments_np: np.ndarray,
        current_idx: int,
        action: int,
        per_hap_ctx_np: np.ndarray,
        logL_np: np.ndarray,
    ) -> float:
        """Compute PPO reward using per-hap context features.

        Diploid (K=2):
            reward = local_corr_coef * r_corr
            No ambiguity_weight, no consensus_delta, no likelihood.

        Polyploid (K≥3):
            reward = consensus_delta_coef * (-consensus_delta)
                   + likelihood_coef * normalized_logL
                   + local_corr_coef * r_corr * ambiguity_weight
        """
        K = int(self.train_cfg.num_hap)
        is_diploid = (K == 2)

        if is_diploid:
            r_corr = self._local_consistency_reward_np(instance, assignments_np, current_idx)
        else:
            r_corr = self._local_corr_reward_np(instance, assignments_np, current_idx)

        # Diploid mode: simple local correlation reward only
        if is_diploid:
            reward = float(self.train_cfg.local_corr_reward_coef) * r_corr
            return float(reward)

        # Polyploid mode: full reward with ambiguity weighting
        # Compute ambiguity weight from logL distribution.
        # High ambiguity (uniform logL) -> low weight on local_corr.
        # Low ambiguity (peaked logL) -> high weight on local_corr.
        if logL_np.size > 1:
            # Normalize logL to probabilities over all haplotypes.
            amb_temp = max(float(self.train_cfg.ambiguity_temperature), 1e-4)
            shifted = logL_np / amb_temp
            shifted = shifted - shifted.max()
            ex = np.exp(shifted)
            probs = ex / (ex.sum() + 1e-12)
            # Compute entropy.
            log_support = float(np.log(logL_np.size))
            entropy = float(-(probs * np.log(probs + 1e-8)).sum()) / max(log_support, 1e-8)
            ambiguity_weight = 1.0 - entropy
        else:
            ambiguity_weight = 1.0  # Single candidate -> no ambiguity

        # per_hap_ctx_np indices for polyploid: [0]=per_hap_corr, [1]=consensus_delta, [2]=logL
        consensus_delta_action = float(per_hap_ctx_np[action, 1])

        # Standardise logL across all K haplotypes.
        logL_mean = float(logL_np.mean())
        logL_std = float(logL_np.std()) + 1e-8
        norm_logL_action = (float(per_hap_ctx_np[action, 2]) - logL_mean) / logL_std

        reward = (
            float(self.train_cfg.consensus_delta_reward_coef) * (-consensus_delta_action)
            + float(self.train_cfg.likelihood_reward_coef) * norm_logL_action
            + float(self.train_cfg.local_corr_reward_coef) * r_corr * ambiguity_weight
        )
        return float(reward)

    # -----------------------------------------------------------------------
    # Iterated Local Search (ILS)
    # -----------------------------------------------------------------------


    # -----------------------------------------------------------------------
    # Single-track stepwise rollout.
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _rollout(
        self,
        instance: GraphInstance,
        temperature: float,
        epoch: int,
    ) -> tuple[RolloutBatch, MECResult, np.ndarray, float, dict[str, float]]:
        """Sample one full episode (= one candidate K-haplotype assignment).

        Returns only what the training loop consumes: the PPO batch, the MEC
        evaluation of the sampled assignment, its labels, the mean policy
        entropy (used to drive temperature annealing), and the step timings.
        SWER is deliberately not computed here -- it is an expensive
        ground-truth metric, needed only once after training + ILS have
        produced the final assignment (see ``_evaluate_swer`` in ``train``).
        """
        n = instance.read_count
        K = self.train_cfg.num_hap
        S = instance.n_snps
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
        hap_counts = np.zeros(K, dtype=np.int64)
        hap_base_counts_np = np.zeros((K, S, 4), dtype=np.int64)

        snv_matrix_np = instance.graph.snv_matrix

        actions_buf = np.empty(n, dtype=np.int64)
        logps_buf = np.empty(n, dtype=np.float32)
        values_buf = np.empty(n, dtype=np.float32)
        entropy_buf = np.empty(n, dtype=np.float32)
        ep_per_hap_ctx: list[np.ndarray] = []
        ep_rewards: list[float] = []

        for step in range(n):
            current_idx = int(order_np[step])
            t0 = time.perf_counter()
            per_hap_ctx_np, logL_np = self._step_context_np(
                instance, assignments_np, hap_base_counts_np, current_idx, step,
            )
            profile["ctx"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            idx_t = torch.tensor([current_idx], dtype=torch.long)
            per_hap_ctx_t = torch.from_numpy(per_hap_ctx_np).unsqueeze(0)

            logits = host_actor_logits(
                actor_mlp,
                actor_embed,
                idx_t,
                per_hap_ctx=per_hap_ctx_t,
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
                per_hap_ctx=per_hap_ctx_t,
                graph_ctx=critic_ctx,
            )
            action = int(action_t)
            actions_buf[step] = action
            logps_buf[step] = float(log_prob_t)
            values_buf[step] = float(value_t)
            entropy_buf[step] = float(entropy_t)
            profile["actor_critic"] += time.perf_counter() - t0

            assignments_np[current_idx] = action
            hap_counts[action] += 1

            read_snps_np = snv_matrix_np[current_idx]
            valid_mask_np = read_snps_np != 0
            if valid_mask_np.any():
                valid_positions_np = np.nonzero(valid_mask_np)[0]
                bases_np = read_snps_np[valid_positions_np].astype(np.int64) - 1
                hap_base_counts_np[action, valid_positions_np, bases_np] += 1

            t0 = time.perf_counter()
            reward = self._compute_ppo_reward_np(
                instance=instance,
                assignments_np=assignments_np,
                current_idx=current_idx,
                action=action,
                per_hap_ctx_np=per_hap_ctx_np,
                logL_np=logL_np,
            )
            profile["reward"] += time.perf_counter() - t0

            ep_per_hap_ctx.append(per_hap_ctx_np)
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
            per_hap_ctx=torch.as_tensor(np.stack(ep_per_hap_ctx, axis=0), dtype=torch.float32, device=self.device),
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

        hap_base_counts_np = np.zeros((self.train_cfg.num_hap, instance.n_snps, 4), dtype=np.int64)
        snv_np = instance.graph.snv_matrix
        labels = np.asarray(instance.best_labels, dtype=np.int64)
        for k in range(self.train_cfg.num_hap):
            reads_k = snv_np[labels == k]
            if reads_k.shape[0] == 0:
                continue
            for b in range(4):
                hap_base_counts_np[k, :, b] = np.sum(reads_k == (b + 1), axis=0)

        final_result, final_labels, _ = self._iterated_local_search(
            instance,
            labels,
            hap_base_counts_np,
            np.asarray(instance.best_result.hap_counts, dtype=np.int64).copy(),
        )
        if float(final_result.mec) < float(instance.best_mec):
            instance.best_mec = float(final_result.mec)
            instance.best_result = final_result
            instance.best_labels = final_labels

    # -----------------------------------------------------------------------
    # Save / Train loop
    # -----------------------------------------------------------------------

    def train(self) -> dict[str, float]:
        print(f"[Train] single-track rollout, ILS post-hoc refinement ON")
        print("[Train] SWER policy: exact, computed once on the best-MEC result")
        self.mec_curve_rows: list[tuple[str, int, float, float]] = []
        for instance in self.instances:
            self._reset_instance_run_state(instance)
            self._reset_to_initial_model()
            self._attach_node_feats(instance)
            # Reset entropy tracking for each instance
            self._recent_entropies = []

            # Apply adaptive gamma based on episode length (reads count)
            adaptive_gamma = self._adaptive_gamma(instance.read_count)
            original_gamma = self.agent.cfg.gamma
            self.agent.cfg.gamma = adaptive_gamma

            print(f"[Train] start graph={instance.name} from initialized model")
            print(f"[Train] reads={instance.read_count}, adaptive_gamma={adaptive_gamma:.4f} (default={original_gamma:.2f})")
            sample_entropy = 0.0
            for epoch in range(1, self.train_cfg.epochs + 1):
                # Compute temperature with adaptive boost (K=2 only)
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

                # Update recent entropy history (K=2 only)
                if self.train_cfg.num_hap == 2:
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
                    print(
                        f"[Epoch {epoch:03d}] "
                        f"MEC={epoch_best_result.mec:.2f} BestMEC={instance.best_mec:.2f} "
                        f"hap_reads={hap_counts_text} "
                        f"entropy={sample_entropy:.4f} ent_ratio={entropy_ratio:.3f} temp={temperature:.3f}"
                    )
                if (
                    int(self.train_cfg.profiler_interval) > 0
                    and (epoch % int(self.train_cfg.profiler_interval) == 0)
                ):
                    profile_total = float(sum(profile.values()))
                    print(
                        f"[Profile Epoch {epoch:03d}] "
                        f"ctx={profile['ctx']:.3f}s "
                        f"actor_critic={profile['actor_critic']:.3f}s "
                        f"reward={profile['reward']:.3f}s "
                        f"total={profile_total:.3f}s"
                    )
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


def make_instances(
    graph_items: list[tuple[str, str, PolyploidReadGraph]],
    device: torch.device,
    num_hap: int = 4,
) -> list[GraphInstance]:
    """Build GraphInstance list with standardized hand-crafted node features.

    Read order is decided at rollout time by ``train_cfg.node_order_mode``.
    """
    instances: list[GraphInstance] = []
    include_dosage = int(num_hap) >= 3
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
            Dbar=g.Dbar if include_dosage else None,
            include_dosage=include_dosage,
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
                Dbar=tensors["Dbar"],
                epsilon_hat=g.epsilon_hat,
                adj_no_self_np=adj_no_self_np,
                abs_corr_degree_np=abs_corr_degree_np,
                node_feats=node_feats,
                swer_evaluator=swer_evaluator,
            )
        )
    return instances


def make_models(
    *,
    num_hap: int = 4,
    embed_dim: int | None = None,
    hidden_dim: int | None = None,
    n_nodes: int | None = None,
    use_flat_mode: bool = False,
) -> tuple[PolyploidActor, PolyploidCritic]:
    """Create polyploid actor and critic with per-node learnable embeddings.

    Always uses equivariant mode (hap_scorer) for K>=2.
    For flat mode (diploid K=2 only), use make_diploid_models in diploid_trainer.py.

    ``embed_dim`` / ``hidden_dim`` are optional overrides; they default to
    whatever ``PolyploidModelConfig`` declares.

    Equivariant mode per_hap_ctx_dim:
      - K=2: 1-dim [per_hap_corr]
      - K>=3: 3-dim [per_hap_corr, consensus_delta, logL]

    Parameters
    ----------
    n_nodes : number of reads (nodes) — required for per-node embedding table.
    """
    if n_nodes is None:
        raise ValueError("n_nodes is required for per-node embedding models.")

    # Auto-detect per_hap_ctx_dim based on ploidy for equivariant mode
    per_hap_ctx_dim = 1 if int(num_hap) == 2 else 3

    model_cfg = PolyploidModelConfig(
        num_hap=num_hap,
        per_hap_ctx_dim=per_hap_ctx_dim,
        use_flat_mode=use_flat_mode,
        feat_dim=handcrafted_feat_dim(num_hap),
    )
    if embed_dim is not None:
        model_cfg.embed_dim = int(embed_dim)
    if hidden_dim is not None:
        model_cfg.hidden_dim = int(hidden_dim)

    actor = PolyploidActor(model_cfg, n_nodes=n_nodes)
    critic = PolyploidCritic(model_cfg, n_nodes=n_nodes)

    return actor, critic
