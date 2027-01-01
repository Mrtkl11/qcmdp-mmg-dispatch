from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim

from .ieee33_mmg_env import IEEE33SingleMGEnv
from .qcmdp_model_pennylane import GaussianActor, QuantumCriticConfig, VQCCritic


@dataclass(frozen=True)
class QCMDPConfig:
    device: str
    seed: int
    n_qubits: int
    n_layers: int
    critic_encoder_hidden: int
    quantum_weight_scale: float
    shots: Optional[int]
    actor_hidden: Sequence[int]
    log_std_init: float
    log_std_min: float
    log_std_max: float
    horizon: int
    batch_size: int
    epochs: int
    updates: int
    lr: float
    critic_lr: float
    gamma: float
    gae_lambda: float
    clip: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    cost_limit: float
    initial_lambda: float
    lambda_lr: float
    cost_scale: float
    cost_critic_coef: float
    reward_adv_scale: float
    cost_adv_scale: float
    target_kl: float
    log_interval: int
    kl_stop_factor: float
    diesel_mu_bias: Optional[float] = None

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "QCMDPConfig":
        return cls(**values)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class RolloutBatch:
    obs: np.ndarray
    act: np.ndarray
    rew: np.ndarray
    cost: np.ndarray
    real_cost: np.ndarray
    done: np.ndarray
    logp: np.ndarray
    val_r: np.ndarray
    next_val_r: np.ndarray
    val_c: np.ndarray
    next_val_c: np.ndarray
    latent: Optional[np.ndarray] = None

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            **({"latent": self.latent} if self.latent is not None else {}),
            "obs": self.obs,
            "act": self.act,
            "rew": self.rew,
            "cost": self.cost,
            "real_cost": self.real_cost,
            "done": self.done,
            "logp": self.logp,
            "val_r": self.val_r,
            "next_val_r": self.next_val_r,
            "val_c": self.val_c,
            "next_val_c": self.next_val_c,
        }


@dataclass
class UpdateStats:
    lambda_value: float
    approx_kl: float
    horizon_cost: float


@dataclass
class TrainIterationStats:
    update_index: int
    episode_return: float
    episode_constraint_cost: float
    lambda_value: float
    approx_kl: float
    horizon_cost: float
    elapsed_seconds: float


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)

    advantages = np.zeros_like(rewards, dtype=np.float32)
    gae = 0.0
    for index in reversed(range(len(rewards))):
        not_done = 1.0 - dones[index]
        td_error = (
            rewards[index] + gamma * next_values[index] * not_done - values[index]
        )
        gae = td_error + gamma * gae_lambda * not_done * gae
        advantages[index] = gae
    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)


def normalize_vector(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return (values - values.mean()) / (values.std() + 1e-8)


def daily_cost_estimate(raw_costs, steps_per_day: int) -> float:
    """Use all unscaled rollout samples, including the partial final day."""
    costs = np.asarray(raw_costs, dtype=np.float64)
    if costs.ndim != 1 or not costs.size or not np.isfinite(costs).all():
        raise ValueError("Expected a nonempty rollout of finite costs")
    if steps_per_day <= 0:
        raise ValueError("steps_per_day must be positive")
    return float(steps_per_day * costs.mean())


class QCMDPSingleMGTrainer:
    def __init__(
        self, env: IEEE33SingleMGEnv, config: Mapping[str, object] | QCMDPConfig,
    ):
        self.env = env
        self.config = (
            config
            if isinstance(config, QCMDPConfig)
            else QCMDPConfig.from_mapping(config)
        )
        self.device = self.config.device
        if not np.isfinite(self.config.cost_scale) or self.config.cost_scale <= 0:
            raise ValueError("cost_scale must be finite and positive")

        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        qcfg = QuantumCriticConfig(
            n_qubits=self.config.n_qubits,
            n_layers=self.config.n_layers,
            encoder_hidden=self.config.critic_encoder_hidden,
            weight_scale=self.config.quantum_weight_scale,
            shots=self.config.shots,
        )

        self.actor = GaussianActor(
            obs_dim,
            act_dim,
            self.config.actor_hidden,
            self.config.log_std_init,
            self.config.log_std_min,
            self.config.log_std_max,
        ).to(self.device)
        if self.config.diesel_mu_bias is not None:
            bias = float(self.config.diesel_mu_bias)
            if not np.isfinite(bias):
                raise ValueError("diesel_mu_bias must be finite")
            with torch.no_grad():
                self.actor.mu_layer.bias[0].fill_(bias)
        self.reward_critic = VQCCritic(obs_dim, 1, qcfg).to(self.device)
        self.safety_critic = VQCCritic(obs_dim, 1, qcfg).to(self.device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.config.lr)
        self.reward_critic_opt = optim.Adam(
            self.reward_critic.parameters(), lr=self.config.critic_lr
        )
        self.safety_critic_opt = optim.Adam(
            self.safety_critic.parameters(), lr=self.config.critic_lr
        )

        self.lagrange_multiplier = float(self.config.initial_lambda)
        self.training_history: List[TrainIterationStats] = []

    def state_dict_bundle(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "reward_critic": self.reward_critic.state_dict(),
            "safety_critic": self.safety_critic.state_dict(),
            "lagrange_multiplier": self.lagrange_multiplier,
            "config": self.config.to_dict(),
        }

    def load_state_dict_bundle(self, bundle: Mapping[str, object]) -> None:
        self.actor.load_state_dict(bundle["actor"])
        self.reward_critic.load_state_dict(bundle["reward_critic"])
        self.safety_critic.load_state_dict(bundle["safety_critic"])
        self.lagrange_multiplier = float(bundle["lagrange_multiplier"])

    def collect_rollout(self) -> Tuple[RolloutBatch, float, float]:
        obs = self.env.reset()
        storage: Dict[str, List[float]] = {
            "obs": [],
            "latent": [],
            "act": [],
            "rew": [],
            "cost": [],
            "real_cost": [],
            "done": [],
            "logp": [],
            "val_r": [],
            "next_val_r": [],
            "val_c": [],
            "next_val_c": [],
        }

        episode_rewards: List[float] = []
        episode_costs: List[float] = []
        cumulative_reward = 0.0
        cumulative_cost = 0.0

        for _ in range(self.config.horizon):
            obs_tensor = torch.tensor(
                obs, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, latent = self.actor.sample_for_ppo(obs_tensor)

            action_np = action.squeeze(0).cpu().numpy().astype(np.float32)
            next_obs, reward, done, info = self.env.step(action_np)
            real_cost = float(info["constraint_cost"])
            scaled_cost = real_cost * self.config.cost_scale

            storage["obs"].append(obs)
            storage["act"].append(action_np)
            storage["latent"].append(latent[0].cpu().numpy())
            storage["rew"].append(float(reward))
            storage["cost"].append(scaled_cost)
            storage["real_cost"].append(real_cost)
            storage["done"].append(bool(done))
            storage["logp"].append(float(log_prob.item()))

            cumulative_reward += float(reward)
            cumulative_cost += real_cost

            if done:
                episode_rewards.append(cumulative_reward)
                episode_costs.append(cumulative_cost)
                cumulative_reward = 0.0
                cumulative_cost = 0.0
                obs = self.env.reset()
            else:
                obs = next_obs

        # Actor sampling does not depend on either value prediction. The critics
        # are frozen throughout this rollout, so evaluate each state once.
        observations = torch.as_tensor(np.asarray([*storage["obs"], obs]),
                                       dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for key, critic in (("val_r", self.reward_critic), ("val_c", self.safety_critic)):
                values = critic(observations).reshape(-1).cpu().numpy()
                storage[key] = values[:-1]
                storage["next_" + key] = np.where(storage["done"], 0.0, values[1:])
        rollout = RolloutBatch(
            obs=np.asarray(storage["obs"], dtype=np.float32),
            act=np.asarray(storage["act"], dtype=np.float32),
            latent=np.asarray(storage["latent"], dtype=np.float32),
            rew=np.asarray(storage["rew"], dtype=np.float32),
            cost=np.asarray(storage["cost"], dtype=np.float32),
            real_cost=np.asarray(storage["real_cost"], dtype=np.float32),
            done=np.asarray(storage["done"], dtype=np.float32),
            logp=np.asarray(storage["logp"], dtype=np.float32),
            val_r=np.asarray(storage["val_r"], dtype=np.float32),
            next_val_r=np.asarray(storage["next_val_r"], dtype=np.float32),
            val_c=np.asarray(storage["val_c"], dtype=np.float32),
            next_val_c=np.asarray(storage["next_val_c"], dtype=np.float32),
        )

        avg_reward = (
            float(np.mean(episode_rewards))
            if episode_rewards
            else float(cumulative_reward)
        )
        avg_cost = (
            float(np.mean(episode_costs)) if episode_costs else float(cumulative_cost)
        )
        return rollout, avg_reward, avg_cost

    def _update_critics(
        self,
        obs_tensor: torch.Tensor,
        reward_returns: torch.Tensor,
        cost_returns: torch.Tensor,
        batch_indices: np.ndarray,
    ) -> None:
        mb_obs = obs_tensor[batch_indices]
        mb_reward_returns = reward_returns[batch_indices]
        mb_cost_returns = cost_returns[batch_indices]

        reward_prediction = self.reward_critic(mb_obs)
        reward_loss = (
            0.5
            * (reward_prediction - mb_reward_returns).pow(2).mean()
            * self.config.vf_coef
        )
        self.reward_critic_opt.zero_grad()
        reward_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.reward_critic.parameters(), self.config.max_grad_norm
        )
        self.reward_critic_opt.step()

        safety_prediction = self.safety_critic(mb_obs)
        safety_loss = (
            0.5
            * (safety_prediction - mb_cost_returns).pow(2).mean()
            * self.config.vf_coef
            * self.config.cost_critic_coef
        )
        self.safety_critic_opt.zero_grad()
        safety_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.safety_critic.parameters(), self.config.max_grad_norm
        )
        self.safety_critic_opt.step()

    def _update_actor(
        self,
        obs_tensor: torch.Tensor,
        act_tensor: torch.Tensor,
        old_logp_tensor: torch.Tensor,
        advantages_tensor: torch.Tensor,
        batch_indices: np.ndarray,
        latent_tensor: Optional[torch.Tensor] = None,
    ) -> float:
        mb_obs = obs_tensor[batch_indices]
        mb_act = act_tensor[batch_indices]
        mb_old_logp = old_logp_tensor[batch_indices]
        mb_adv = advantages_tensor[batch_indices]

        self.actor_opt.zero_grad(set_to_none=True)
        if latent_tensor is None:
            new_logp = self.actor.log_prob(mb_obs, mb_act)
        else:
            new_logp = self.actor.latent_log_prob(mb_obs, latent_tensor[batch_indices])
        log_ratio = new_logp - mb_old_logp
        with torch.no_grad():
            approx_kl = float((torch.expm1(log_ratio) - log_ratio).mean().item())
        if not np.isfinite(approx_kl):
            raise FloatingPointError("Non-finite policy divergence")
        if approx_kl > self.config.kl_stop_factor * self.config.target_kl:
            return approx_kl
        entropy = self.actor.entropy(mb_obs).mean()
        ratio = torch.exp(log_ratio)
        surrogate_1 = ratio * mb_adv
        surrogate_2 = (
            torch.clamp(ratio, 1.0 - self.config.clip, 1.0 + self.config.clip) * mb_adv
        )
        actor_loss = (
            -torch.min(surrogate_1, surrogate_2).mean() - self.config.ent_coef * entropy
        )

        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.config.max_grad_norm
        )
        self.actor_opt.step()
        return approx_kl

    def update(self, rollout: RolloutBatch) -> UpdateStats:
        reward_advantages, reward_returns = compute_gae(
            rollout.rew,
            rollout.val_r,
            rollout.next_val_r,
            rollout.done,
            self.config.gamma,
            self.config.gae_lambda,
        )
        cost_advantages, cost_returns = compute_gae(
            rollout.cost,
            rollout.val_c,
            rollout.next_val_c,
            rollout.done,
            self.config.gamma,
            self.config.gae_lambda,
        )

        # Standardize only after combining the reward and scaled cost advantages.
        compound_advantages = normalize_vector(
            self.config.reward_adv_scale * reward_advantages
            - float(self.lagrange_multiplier)
            * self.config.cost_adv_scale
            * cost_advantages
        )

        obs_tensor = torch.tensor(rollout.obs, dtype=torch.float32, device=self.device)
        act_tensor = torch.tensor(rollout.act, dtype=torch.float32, device=self.device)
        latent_tensor = None if rollout.latent is None else torch.as_tensor(
            rollout.latent, dtype=torch.float32, device=self.device
        )
        old_logp_tensor = torch.tensor(
            rollout.logp, dtype=torch.float32, device=self.device
        )
        reward_returns_tensor = torch.tensor(
            reward_returns, dtype=torch.float32, device=self.device
        )
        cost_returns_tensor = torch.tensor(
            cost_returns, dtype=torch.float32, device=self.device
        )
        advantages_tensor = torch.tensor(
            compound_advantages, dtype=torch.float32, device=self.device
        )

        data_size = len(obs_tensor)
        indices = np.arange(data_size)
        approx_kl = 0.0

        for _ in range(self.config.epochs):
            np.random.shuffle(indices)
            early_stop = False
            for start in range(0, data_size, self.config.batch_size):
                batch_indices = indices[start : start + self.config.batch_size]
                self._update_critics(
                    obs_tensor,
                    reward_returns_tensor,
                    cost_returns_tensor,
                    batch_indices,
                )
                approx_kl = self._update_actor(
                    obs_tensor,
                    act_tensor,
                    old_logp_tensor,
                    advantages_tensor,
                    batch_indices,
                    latent_tensor,
                )
                if approx_kl > self.config.kl_stop_factor * self.config.target_kl:
                    early_stop = True
                    break
            if early_stop:
                break

        horizon_cost = daily_cost_estimate(rollout.real_cost, self.env.episode_horizon)
        dual_error = horizon_cost - self.config.cost_limit
        self.lagrange_multiplier = float(
            max(
                0.0,
                self.lagrange_multiplier + self.config.lambda_lr * dual_error,
            )
        )

        return UpdateStats(
            lambda_value=self.lagrange_multiplier,
            approx_kl=approx_kl,
            horizon_cost=horizon_cost,
        )

    def train(self) -> List[TrainIterationStats]:
        self.training_history = []
        for update_index in range(1, self.config.updates + 1):
            start_time = time.time()
            rollout, avg_reward, avg_cost = self.collect_rollout()
            update_stats = self.update(rollout)
            elapsed = time.time() - start_time

            iteration_stats = TrainIterationStats(
                update_index=update_index,
                episode_return=avg_reward,
                episode_constraint_cost=avg_cost,
                lambda_value=update_stats.lambda_value,
                approx_kl=update_stats.approx_kl,
                horizon_cost=update_stats.horizon_cost,
                elapsed_seconds=elapsed,
            )
            self.training_history.append(iteration_stats)

            if (
                update_index % self.config.log_interval == 0
                or update_index == 1
                or update_index == self.config.updates
            ):
                print(
                    f"Update {update_index:04d}/{self.config.updates} | "
                    f"Ep Ret: {avg_reward:7.3f} | "
                    f"Ep Cost: {avg_cost:8.3f} | "
                    f"DualCost: {update_stats.horizon_cost:8.3f} | "
                    f"Lambda: {update_stats.lambda_value:6.3f} | "
                    f"KL: {update_stats.approx_kl:.4f} | "
                    f"Time: {elapsed:.2f}s"
                )
        return self.training_history

    def save_checkpoint(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        bundle = self.state_dict_bundle()
        torch.save(bundle["actor"], output_dir / "actor_weights.pt")
        torch.save(bundle["reward_critic"], output_dir / "reward_critic_weights.pt")
        torch.save(bundle["safety_critic"], output_dir / "safety_critic_weights.pt")
        torch.save(
            {
                "lagrange_multiplier": bundle["lagrange_multiplier"],
                "config": bundle["config"],
            },
            output_dir / "trainer_state.pt",
        )
