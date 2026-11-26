"""Code shared by the diploid and polyploid (polyploid_rl) RL pipelines."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def init_linear(layer: nn.Linear) -> None:
    """Xavier-uniform weights, zero bias."""
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class BaseRLTrainer:
    """Trainer methods shared by the diploid and polyploid pipelines.

    Concrete subclasses must define (in their own ``__init__``): ``actor``,
    ``critic``, ``agent``, ``_initial_actor_state``, ``_initial_critic_state``,
    ``instances``, ``device``, ``train_cfg``, and ``evaluator``.
    """

    @staticmethod
    def _snapshot_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _reset_to_initial_model(self) -> None:
        self.actor.load_state_dict(self._initial_actor_state)
        self.critic.load_state_dict(self._initial_critic_state)
        self.agent.reset_optimizers()

    @staticmethod
    def _reset_instance_run_state(instance) -> None:
        """Clear per-run assembly results so a reused GraphInstance starts empty."""
        instance.best_mec = float("inf")
        instance.best_result = None
        instance.best_labels = None
        instance.best_swer = None

    def summarize(self) -> dict[str, float]:
        mecs = [inst.best_mec for inst in self.instances]
        summary = {
            "best_mec_mean": float(np.mean(mecs)),
            "best_mec_std": float(np.std(mecs)),
        }
        swers = [inst.best_swer for inst in self.instances if inst.best_swer is not None]
        if swers:
            summary["best_swer_mean"] = float(np.mean(swers))
            summary["best_swer_std"] = float(np.std(swers))
        print(
            f"[Summary] best MEC across {len(self.instances)} graphs: "
            f"{summary['best_mec_mean']:.2f} +/- {summary['best_mec_std']:.2f}"
        )
        return summary

    def _adaptive_gamma(self, n_reads: int) -> float:
        """Adaptive discount factor based on episode length."""
        if n_reads <= 500:
            return 0.99
        elif n_reads <= 2000:
            return 0.995
        elif n_reads <= 5000:
            return 0.998
        else:
            return 0.999

    def _entropy_coef(self, epoch: int) -> float:
        """Linear entropy coefficient annealing."""
        start = self.agent.cfg.entropy_coef
        end = self.agent.cfg.entropy_coef_end
        total = max(self.train_cfg.epochs - 1, 1)
        ratio = min(max(epoch / total, 0.0), 1.0)
        return start + ratio * (end - start)

    def _degree_order(self, instance) -> torch.Tensor:
        """Reads sorted by descending graph degree."""
        deg = instance.adj_no_self_np.astype(np.float32).sum(axis=1)
        order = np.argsort(-deg)
        return torch.as_tensor(order, dtype=torch.long, device=self.device)

    def _attach_node_feats(self, instance) -> None:
        """Load this graph's standardized hand-crafted features into actor/critic buffers."""
        feats = getattr(instance, "node_feats", None)
        if feats is None:
            return
        if not torch.is_tensor(feats):
            feats = torch.from_numpy(np.ascontiguousarray(feats))
        feats = feats.to(device=self.device, dtype=torch.float32)
        if hasattr(self.actor, "set_node_feats"):
            self.actor.set_node_feats(feats)
        if hasattr(self.critic, "set_node_feats"):
            self.critic.set_node_feats(feats)

    def _build_order(self, instance) -> torch.Tensor:
        """Read access order strategy.

        Supports 4 modes:
        - confidence: coverage + 0.5 * degree (+ dosage if available)
        - random: random permutation
        - degree: descending degree order
        - hybrid: 60% degree + 40% random
        """
        strategy = self.train_cfg.node_order_mode
        if strategy == "confidence":
            return self._confidence_order(instance)
        elif strategy == "random":
            n = instance.read_count
            perm = torch.randperm(n, device=self.device)
            return perm
        elif strategy == "degree":
            return self._degree_order(instance)
        elif strategy == "hybrid":
            prob = float(self.train_cfg.degree_first_prob)
            if np.random.rand() < prob:
                return self._degree_order(instance)
            else:
                n = instance.read_count
                return torch.randperm(n, device=self.device)
        else:
            raise ValueError(f"Unknown node_order_mode: {strategy}")

    def _evaluate_swer(self, instance, rec_hap: list[np.ndarray]) -> float | None:
        """Evaluate SWER if ground truth available."""
        if instance.swer_evaluator is None:
            return None
        return float(instance.swer_evaluator.evaluate(rec_hap))

    def _save_best_outputs(
        self,
        instance,
        phase: str,
        result,
        labels: np.ndarray,
        is_global_best: bool,
        swer: float | None,
    ) -> None:
        """Save haplotypes, labels, assignments to output_dir."""
        if self.train_cfg.output_dir is None:
            return
        import json
        from pathlib import Path
        out = Path(self.train_cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        prefix = f"{instance.name}_{phase}"
        rec_hap = result.haplotypes
        for k, h in enumerate(rec_hap):
            np.savetxt(out / f"{prefix}_hap{k}.txt", h, fmt="%d")
        np.savetxt(out / f"{prefix}_labels.txt", labels, fmt="%d")
        meta = {"mec": float(result.mec), "phase": phase, "is_global_best": is_global_best}
        if swer is not None:
            meta["swer"] = float(swer)
        (out / f"{prefix}_meta.json").write_text(json.dumps(meta, indent=2))

    def _build_hap_base_counts(self, snv_np: np.ndarray, labels: np.ndarray, K: int) -> np.ndarray:
        """Build [K, S, 4] haplotype base counts from assignments."""
        S = snv_np.shape[1]
        hbc = np.zeros((K, S, 4), dtype=np.int64)
        for k in range(K):
            reads_k = snv_np[labels == k]
            if reads_k.shape[0] == 0:
                continue
            for b in range(4):
                hbc[k, :, b] = np.sum(reads_k == (b + 1), axis=0)
        return hbc

    def _delta_mec_for_move_np(
        self,
        read_snps_np: np.ndarray,
        hap_base_counts_np: np.ndarray,
        from_hap: int,
        to_hap: int,
    ) -> float:
        """Compute MEC delta for moving a read between haplotypes."""
        valid_positions = np.flatnonzero(read_snps_np != 0)
        if valid_positions.size == 0:
            return 0.0
        bases = read_snps_np[valid_positions] - 1
        arange = np.arange(valid_positions.size)

        delta = 0.0
        for hap, sign in ((from_hap, -1), (to_hap, +1)):
            counts = hap_base_counts_np[hap, valid_positions, :].astype(np.int64, copy=True)
            cov = counts.sum(axis=-1)
            maj_before = counts.max(axis=-1)
            mec_before = int((cov - maj_before).sum())
            counts[arange, bases] += sign
            cov_after = cov + sign
            maj_after = counts.max(axis=-1)
            mec_after = int((cov_after - maj_after).sum())
            delta += float(mec_after - mec_before)
        return delta

    def _greedy_local_improve_v2(
        self,
        instance,
        labels: np.ndarray,
        hap_base_counts_np: np.ndarray,
        hap_counts: np.ndarray,
        max_passes: int,
        tabu_epochs: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, object, np.ndarray]:
        """Greedy local search with tabu."""
        n = instance.read_count
        K = self.train_cfg.num_hap
        snv_np = instance.graph.snv_matrix

        tabu = np.zeros(n, dtype=np.int64)
        global_step = 0

        for _pass in range(max_passes):
            improved_in_pass = False
            order = np.random.permutation(n)
            for i in order:
                if tabu[i] > global_step:
                    continue
                current_label = int(labels[i])
                best_label = current_label
                best_delta = 0.0
                read_snps_np = snv_np[i]
                for k in range(K):
                    if k == current_label:
                        continue
                    delta = self._delta_mec_for_move_np(
                        read_snps_np, hap_base_counts_np, current_label, k
                    )
                    if delta < best_delta:
                        best_delta = delta
                        best_label = k
                if best_label != current_label:
                    labels[i] = best_label
                    hap_counts[current_label] -= 1
                    hap_counts[best_label] += 1
                    valid_positions = np.flatnonzero(read_snps_np != 0)
                    if valid_positions.size > 0:
                        bases = read_snps_np[valid_positions] - 1
                        hap_base_counts_np[current_label, valid_positions, bases] -= 1
                        hap_base_counts_np[best_label, valid_positions, bases] += 1
                    improved_in_pass = True
                    tabu[i] = global_step + tabu_epochs + 1
                global_step += 1
            if not improved_in_pass:
                break

        final_result = self.evaluator.evaluate(snv_np, labels)
        return labels, hap_base_counts_np, hap_counts, final_result, labels.copy()

    def _perturb_solution(
        self,
        instance,
        labels: np.ndarray,
        hap_base_counts_np: np.ndarray,
        hap_counts: np.ndarray,
        kick_ratio: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Random perturbation."""
        n = instance.read_count
        K = self.train_cfg.num_hap
        snv_np = instance.graph.snv_matrix
        perturb_count = max(1, int(n * kick_ratio / K))
        perturb_idx = np.random.choice(n, size=perturb_count, replace=False)

        for idx in perturb_idx:
            old_label = int(labels[idx])
            new_label = int(np.random.randint(0, K))
            if new_label == old_label:
                continue
            labels[idx] = new_label
            hap_counts[old_label] -= 1
            hap_counts[new_label] += 1
            read_snps_np = snv_np[idx]
            valid_positions = np.flatnonzero(read_snps_np != 0)
            if valid_positions.size > 0:
                bases = read_snps_np[valid_positions] - 1
                hap_base_counts_np[old_label, valid_positions, bases] -= 1
                hap_base_counts_np[new_label, valid_positions, bases] += 1
        return labels, hap_base_counts_np, hap_counts

    def _iterated_local_search(
        self,
        instance,
        assignments_np: np.ndarray,
        hap_base_counts_np: np.ndarray,
        hap_counts: np.ndarray,
    ) -> tuple:
        """Iterated Local Search main loop."""
        labels_init = np.asarray(assignments_np, dtype=np.int64).copy()
        hbc_init = np.asarray(hap_base_counts_np, dtype=np.int64).copy()
        counts_init = np.asarray(hap_counts, dtype=np.int64).copy()

        labels, hbc, counts, best_result, best_labels = self._greedy_local_improve_v2(
            instance, labels_init, hbc_init, counts_init,
            max_passes=self.train_cfg.ils_local_passes,
            tabu_epochs=self.train_cfg.ils_tabu_epochs,
        )
        best_mec = float(best_result.mec)
        best_state_labels = best_labels.copy()
        best_state_hbc = hbc.copy()
        best_state_counts = counts.copy()

        for _ in range(self.train_cfg.ils_max_iters):
            perturbed_labels = best_state_labels.copy()
            perturbed_hbc = best_state_hbc.copy()
            perturbed_counts = best_state_counts.copy()
            perturbed_labels, perturbed_hbc, perturbed_counts = self._perturb_solution(
                instance, perturbed_labels, perturbed_hbc, perturbed_counts,
                kick_ratio=self.train_cfg.ils_kick_ratio,
            )
            perturbed_labels, perturbed_hbc, perturbed_counts, cand_result, cand_labels = (
                self._greedy_local_improve_v2(
                    instance, perturbed_labels, perturbed_hbc, perturbed_counts,
                    max_passes=self.train_cfg.ils_local_passes,
                    tabu_epochs=self.train_cfg.ils_tabu_epochs,
                )
            )
            if cand_result.mec < best_mec:
                best_mec = float(cand_result.mec)
                best_result = cand_result
                best_state_labels = cand_labels.copy()
                best_state_hbc = perturbed_hbc.copy()
                best_state_counts = perturbed_counts.copy()

        return best_result, best_state_labels, best_state_counts

    def _local_consistency_reward_np(
        self,
        instance,
        assignments_np: np.ndarray,
        current_idx: int,
    ) -> float:
        """Diploid (K=2) sign-aware consistency reward.

        Positive-corr neighbors should share the same label; negative-corr
        neighbors should have different labels. Both directions carry
        positive signal when the assignment is correct.

        Used by:
        - DiploidRLTrainer (flat mode K=2)
        - PolyploidRLTrainer (equivariant mode K=2)
        """
        current_label = int(assignments_np[current_idx])
        if current_label < 0:
            return 0.0
        assigned_mask = assignments_np >= 0
        assigned_mask[current_idx] = False
        neigh_mask = instance.adj_no_self_np[current_idx] & assigned_mask
        if not neigh_mask.any():
            return 0.0
        corr_vals = instance.graph.corr[current_idx][neigh_mask]
        neigh_labels = assignments_np[neigh_mask]
        same = neigh_labels == current_label
        consistent = np.where(corr_vals >= 0.0, same, ~same)
        abs_corr = np.abs(corr_vals)
        signed = np.where(consistent, abs_corr, -abs_corr)
        return float(signed.sum(dtype=np.float32)) / (float(abs_corr.sum(dtype=np.float32)) + 1e-8)

    def _local_corr_reward_np(
        self,
        instance,
        assignments_np: np.ndarray,
        current_idx: int,
    ) -> float:
        """Polyploid (K≥3) local correlation reward (non-sign-aware).

        Only rewards same-label neighbors with positive correlation.
        Used by PolyploidRLTrainer for K≥3.
        """
        current_label = int(assignments_np[current_idx])
        if current_label < 0:
            return 0.0
        assigned_mask = assignments_np >= 0
        assigned_mask[current_idx] = False
        neigh_mask = instance.adj_no_self_np[current_idx] & assigned_mask
        if not neigh_mask.any():
            return 0.0
        corr_vals = instance.graph.corr[current_idx][neigh_mask]
        neigh_labels = assignments_np[neigh_mask]
        same = neigh_labels == current_label
        same_corr = corr_vals[same]
        if same_corr.size == 0:
            return 0.0
        return float(same_corr.sum()) / (float(np.abs(corr_vals).sum()) + 1e-8)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation (GAE-lambda) + advantage normalization.

    Same recurrence as before
    (``gae_t = delta_t + gamma * lambda * (1 - done_t) * gae_{t+1}``,
    ``next_value`` starts at 0). The scan runs on the tensor's own device
    and never reads a GPU scalar back into Python, so a contended GPU does
    not insert one device sync per timestep.
    """
    with torch.no_grad():
        t = rewards.shape[0]
        advantages = torch.empty_like(rewards)
        gae = rewards.new_zeros(())
        next_value = rewards.new_zeros(())
        discount = rewards.new_tensor(gamma * gae_lambda)
        gamma_t = rewards.new_tensor(gamma)
        for i in range(t - 1, -1, -1):
            mask = 1.0 - dones[i]
            delta = rewards[i] + gamma_t * next_value * mask - values[i]
            gae = delta + discount * mask * gae
            advantages[i] = gae
            next_value = values[i]
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return returns, advantages


class BasePPOAgent:
    """PPO methods shared by both pipelines' ``PPOAgent``.

    Concrete subclasses must define (in their own ``__init__``): ``actor``,
    ``critic``, ``cfg`` (with ``actor_lr``, ``critic_lr``, ``gamma``,
    ``gae_lambda``), ``actor_opt`` and ``critic_opt``.
    """

    def reset_optimizers(self) -> None:
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr)

    def compute_returns_and_advantages(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return compute_gae(rewards, values, dones, self.cfg.gamma, self.cfg.gae_lambda)
