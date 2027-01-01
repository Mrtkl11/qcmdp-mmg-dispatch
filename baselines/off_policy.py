from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch import nn, optim

from src.joint import joint_reset, joint_step
from src.team import _episode_mean
from .models import SACActor, TwinQNetwork


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.capacity = int(capacity)
        self.observations = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_observations = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        index = self.position
        self.observations[index] = observation
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_observations[index] = next_observation
        self.dones[index] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: str) -> Tuple[torch.Tensor, ...]:
        indices = np.random.randint(0, self.size, size=int(batch_size))
        arrays = (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_observations[indices],
            self.dones[indices],
        )
        return tuple(
            torch.as_tensor(array, dtype=torch.float32, device=device)
            for array in arrays
        )


class SACTrainer:
    def __init__(self, env, training, options):
        config = dict(training, **options)
        self.env = env
        self.config = SimpleNamespace(**config)
        self.device = config["device"]
        obs_dim = int(env.observation_space.shape[0])
        act_dim = int(env.action_space.shape[0])
        hidden = config["critic_hidden"]
        self.actor = SACActor(
            obs_dim,
            act_dim,
            config["actor_hidden"],
            config["log_std_min"],
            config["log_std_max"],
        ).to(self.device)
        self.critic = TwinQNetwork(obs_dim, act_dim, hidden).to(self.device)
        self.target_critic = TwinQNetwork(obs_dim, act_dim, hidden).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=float(config["lr"])
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=float(config["critic_lr"])
        )
        self.log_alpha = torch.tensor(
            float(config["log_alpha_init"]),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.alpha_optimizer = optim.Adam(
            [self.log_alpha], lr=float(config["alpha_lr"])
        )
        self.target_entropy = float(config["target_entropy"])
        self.replay = ReplayBuffer(int(config["buffer_size"]), obs_dim, act_dim)
        self.total_steps = 0
        env.action_space.seed(config['seed'] + env.mg_id)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
        }

    def load_state_dict_bundle(self, bundle: Dict[str, Any]) -> None:
        self.actor.load_state_dict(bundle["actor"])
        self.critic.load_state_dict(bundle["critic"])
        self.target_critic.load_state_dict(
            bundle.get("target_critic", bundle["critic"])
        )
        if "log_alpha" in bundle:
            self.log_alpha.data.copy_(
                torch.as_tensor(
                    bundle["log_alpha"], dtype=torch.float32, device=self.device
                )
            )

    def update(self) -> float:
        if self.replay.size < max(
            int(self.config.batch_size), int(self.config.update_after)
        ):
            return 0.0
        observations, actions, rewards, next_observations, dones = self.replay.sample(
            int(self.config.batch_size), self.device
        )
        with torch.no_grad():
            next_actions, next_logp, _ = self.actor.sample(next_observations)
            target_q1, target_q2 = self.target_critic(next_observations, next_actions)
            target_q = (
                torch.minimum(target_q1, target_q2) - self.alpha.detach() * next_logp
            )
            target = rewards + float(self.config.gamma) * (1.0 - dones) * target_q
        q1, q2 = self.critic(observations, actions)
        critic_loss = 0.5 * ((q1 - target).pow(2) + (q2 - target).pow(2)).mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(
            self.critic.parameters(), float(self.config.max_grad_norm)
        )
        self.critic_optimizer.step()
        new_actions, logp, _ = self.actor.sample(observations)
        actor_q1, actor_q2 = self.critic(observations, new_actions)
        actor_loss = (
            self.alpha.detach() * logp - torch.minimum(actor_q1, actor_q2)
        ).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(
            self.actor.parameters(), float(self.config.max_grad_norm)
        )
        self.actor_optimizer.step()
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        tau = float(self.config.tau)
        with torch.no_grad():
            for target_parameter, parameter in zip(
                self.target_critic.parameters(), self.critic.parameters()
            ):
                target_parameter.mul_(1.0 - tau).add_(tau * parameter)
        return float(critic_loss.detach().cpu())

    @torch.no_grad()
    def action(self, obs, active):
        if active and self.total_steps < self.config.start_steps:
            return self.env.action_space.sample()
        x = torch.as_tensor(obs, device=self.device, dtype=torch.float32)[None]
        return self.actor.act(x)[0][0].cpu().numpy()


def sac_rollout(workers, active):
    """Collect transitions on the common feeder, with one replay buffer per client."""
    envs = [w.env for w in workers]
    joint = len(envs) > 1
    obs = joint_reset(envs) if joint else [envs[0].reset()]
    horizon = workers[0].config.horizon
    rewards = np.zeros((len(workers), horizon))
    costs = np.zeros_like(rewards)
    done = np.zeros(horizon, dtype=bool)
    for k in range(horizon):
        actions = [w.action(x, w.env.mg_id in active) for w, x in zip(workers, obs)]
        rows = joint_step(envs, actions) if joint else [envs[0].step(actions[0])]
        done[k] = rows[0][2]
        for i, (worker, (state, reward, terminal, info)) in enumerate(zip(workers, rows)):
            if bool(terminal) != done[k]:
                raise RuntimeError("Clients must end together")
            rewards[i, k] = reward
            costs[i, k] = info["constraint_cost"]
            if worker.env.mg_id in active:
                worker.replay.add(obs[i], actions[i], reward, state, terminal)
                worker.total_steps += 1
                for _ in range(worker.config.update_epochs):
                    worker.update()
        obs = [row[0] for row in rows]
        if done[k] and k + 1 < horizon:
            obs = joint_reset(envs) if joint else [envs[0].reset()]

    return [
        dict(episode_return=_episode_mean(rewards[i], done),
             episode_constraint_cost=_episode_mean(costs[i], done),
             alpha=float(w.alpha.detach().cpu()), replay_size=w.replay.size)
        for i, w in enumerate(workers)
    ]
