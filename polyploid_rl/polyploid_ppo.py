"""PPO agent for polyploid pshaplo."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from .polyploid_models import PolyploidActor, PolyploidCritic
from common.rl_base import BasePPOAgent


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.06
    entropy_coef_end: float = 0.001
    value_coef: float = 0.5
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    critic_huber_beta: float = 1.0
    max_grad_norm: float = 1.0
    ppo_epochs: int = 4
    # RL-algorithm ablation (F1). "ppo" is the main model. "a2c" drops PPO
    # clipping (advantage-weighted PG); "reinforce" uses return-weighted PG
    # but the critic is still updated (not a pure REINFORCE baseline-free algo).
    # a2c/reinforce run a single update epoch (on-policy, no importance correction).
    rl_algo: str = "ppo"


@dataclass
class RolloutBatch:
    current_idx: torch.Tensor  # [T]
    per_hap_ctx: torch.Tensor | None = None  # [T, K, C=3] (K>=3 polyploid)
    context_feats: torch.Tensor | None = None  # [T, C] (K=2 diploid flat)
    actions: torch.Tensor = None  # [T]
    old_log_probs: torch.Tensor = None  # [T]
    returns: torch.Tensor = None  # [T]
    advantages: torch.Tensor = None  # [T]


class PPOAgent(BasePPOAgent):
    def __init__(
        self,
        actor: PolyploidActor,
        critic: PolyploidCritic,
        cfg: PPOConfig,
        device: torch.device,
    ):
        self.actor = actor
        self.critic = critic
        self.cfg = cfg
        self.device = device
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

    def update(
        self,
        batch: RolloutBatch,
        n: int,
        temperature: float = 1.0,
        entropy_coef: float | None = None,
    ) -> dict[str, float]:
        """PPO update.

        Parameters
        ----------
        n : number of nodes (reads) — used by encode_graph.
        """
        actor_loss_sum = None
        critic_loss_sum = None
        entropy_sum = None
        value_sum = None
        n_logged = 0
        ent_coef = self.cfg.entropy_coef if entropy_coef is None else float(entropy_coef)

        rl_algo = getattr(self.cfg, "rl_algo", "ppo")
        n_update_epochs = self.cfg.ppo_epochs if rl_algo == "ppo" else 1

        # Determine if we're in flat mode based on batch content
        is_flat_mode = (batch.context_feats is not None)

        for _ in range(n_update_epochs):
            # Re-encode for each epoch to allow gradients to flow
            actor_embed = self.actor.encode_graph(n)
            critic_embed = self.critic.encode_graph(n)

            if is_flat_mode:
                logits = self.actor.decode(
                    node_embed=actor_embed,
                    current_idx=batch.current_idx,
                    context_feats=batch.context_feats,
                    temperature=temperature,
                )
            else:
                logits = self.actor.decode(
                    node_embed=actor_embed,
                    current_idx=batch.current_idx,
                    per_hap_ctx=batch.per_hap_ctx,
                    temperature=temperature,
                )

            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(batch.actions)
            entropy = dist.entropy().mean()

            if rl_algo == "reinforce":
                # Return-weighted PG; critic is still updated below.
                actor_loss = -(new_log_probs * batch.returns).mean()
            elif rl_algo == "a2c":
                # No clipping: advantage-weighted policy gradient.
                actor_loss = -(new_log_probs * batch.advantages).mean()
            else:
                ratio = torch.exp(new_log_probs - batch.old_log_probs)
                surr1 = ratio * batch.advantages
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_ratio, 1.0 + self.cfg.clip_ratio) * batch.advantages
                actor_loss = -torch.min(surr1, surr2).mean()

            if is_flat_mode:
                value_pred = self.critic.decode(
                    node_embed=critic_embed,
                    current_idx=batch.current_idx,
                    context_feats=batch.context_feats,
                )
            else:
                value_pred = self.critic.decode(
                    node_embed=critic_embed,
                    current_idx=batch.current_idx,
                    per_hap_ctx=batch.per_hap_ctx,
                )
            if self.cfg.critic_huber_beta > 0.0:
                critic_loss = nn.functional.smooth_l1_loss(
                    value_pred,
                    batch.returns,
                    beta=float(self.cfg.critic_huber_beta),
                )
            else:
                critic_loss = nn.functional.mse_loss(value_pred, batch.returns)

            loss = actor_loss + self.cfg.value_coef * critic_loss - ent_coef * entropy

            self.actor_opt.zero_grad()
            self.critic_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
            self.actor_opt.step()
            self.critic_opt.step()

            # Keep the running sums on device. A ``.cpu()`` here is a device
            # sync, and under GPU contention it stalls once per PPO epoch.
            # The caller does not read this dict, so one transfer after the
            # whole update is enough and does not change the update itself.
            actor_loss_sum = actor_loss.detach() if actor_loss_sum is None else actor_loss_sum + actor_loss.detach()
            critic_loss_sum = critic_loss.detach() if critic_loss_sum is None else critic_loss_sum + critic_loss.detach()
            entropy_sum = entropy.detach() if entropy_sum is None else entropy_sum + entropy.detach()
            value_mean = value_pred.detach().mean()
            value_sum = value_mean if value_sum is None else value_sum + value_mean
            n_logged += 1

        denom = max(n_logged, 1)
        if n_logged == 0:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "value": 0.0}
        logged = torch.stack([actor_loss_sum, critic_loss_sum, entropy_sum, value_sum]).detach().cpu()
        out = {
            "actor_loss": float(logged[0] / denom),
            "critic_loss": float(logged[1] / denom),
            "entropy": float(logged[2] / denom),
            "value": float(logged[3] / denom),
        }
        return out
