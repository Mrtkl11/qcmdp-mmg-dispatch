"""On-policy comparison methods sharing Q-CMDP sampling, GAE and PPO updates."""
from dataclasses import replace

import numpy as np
import torch
from torch import nn, optim

from src.qcmdp_model_pennylane import GaussianActor
from src.qcmdp_single_mg_training import QCMDPConfig, QCMDPSingleMGTrainer
from .models import ValueNetwork


class ZeroValue(nn.Module):
    """Fill the cost-value slots in the common rollout without fitting a model."""

    def forward(self, obs):
        return obs.new_zeros(obs.shape[0])


class OnPolicyTrainer(QCMDPSingleMGTrainer):
    constrained = False

    def __init__(self, env, config, options):
        self.env = env
        cfg = QCMDPConfig.from_mapping(config)
        if not self.constrained:
            cfg = replace(cfg, initial_lambda=0.0, lambda_lr=0.0)
        self.config = cfg
        self.device = cfg.device
        if not np.isfinite(cfg.cost_scale) or cfg.cost_scale <= 0:
            raise ValueError("cost_scale must be finite and positive")
        obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
        self.actor = GaussianActor(
            obs_dim, act_dim, cfg.actor_hidden, cfg.log_std_init,
            cfg.log_std_min, cfg.log_std_max,
        ).to(self.device)
        if cfg.diesel_mu_bias is not None:
            if not np.isfinite(cfg.diesel_mu_bias):
                raise ValueError("diesel_mu_bias must be finite")
            with torch.no_grad():
                self.actor.mu_layer.bias[0].fill_(cfg.diesel_mu_bias)
        self.reward_critic = self._build_reward_critic(obs_dim, options).to(self.device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.reward_critic_opt = optim.Adam(self.reward_critic.parameters(), lr=cfg.critic_lr)
        self.safety_critic = ZeroValue()
        if self.constrained:
            self.safety_critic = ValueNetwork(obs_dim, options["critic_hidden"]).to(self.device)
            self.safety_critic_opt = optim.Adam(self.safety_critic.parameters(), lr=cfg.critic_lr)
        self.lagrange_multiplier = float(cfg.initial_lambda)

    def _build_reward_critic(self, obs_dim, options):
        return ValueNetwork(obs_dim, options["critic_hidden"])

    def _update_critics(self, obs_tensor, reward_returns, cost_returns, batch_indices):
        if self.constrained:
            return super()._update_critics(
                obs_tensor, reward_returns, cost_returns, batch_indices
            )
        prediction = self.reward_critic(obs_tensor[batch_indices])
        loss = 0.5 * (prediction - reward_returns[batch_indices]).square().mean()
        self.reward_critic_opt.zero_grad(set_to_none=True)
        (loss * self.config.vf_coef).backward()
        nn.utils.clip_grad_norm_(self.reward_critic.parameters(), self.config.max_grad_norm)
        self.reward_critic_opt.step()


class A2CTrainer(OnPolicyTrainer):
    def _update_actor(
        self, obs_tensor, act_tensor, old_logp_tensor, advantages_tensor,
        batch_indices, latent_tensor=None,
    ):
        obs = obs_tensor[batch_indices]
        logp = self.actor.latent_log_prob(obs, latent_tensor[batch_indices])
        loss = -(logp * advantages_tensor[batch_indices]).mean()
        loss -= self.config.ent_coef * self.actor.entropy(obs).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
        self.actor_opt.step()
        # The shared optimizer loop uses the return value for PPO early stopping.
        return 0.0


class PPOTrainer(OnPolicyTrainer):
    """Clipped policy gradient with a classical reward critic."""


class ConstrainedPPOTrainer(OnPolicyTrainer):
    constrained = True
