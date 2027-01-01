"""Synchronous rollouts for five local Q-CMDP policies on a shared feeder."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from .joint import joint_reset, joint_step
from .qcmdp_single_mg_training import QCMDPSingleMGTrainer, RolloutBatch


def _episode_mean(values, done):
    ends = np.flatnonzero(done) + 1
    if not len(ends):
        return float(values.sum(dtype=np.float64))
    # The final incomplete day remains in the training batch only.
    sums = np.add.reduceat(values[:ends[-1]], np.r_[0, ends[:-1]], dtype=np.float64)
    return float(sums.mean())


@torch.no_grad()
def collect_team(
    trainers: Sequence[QCMDPSingleMGTrainer],
) -> list[tuple[RolloutBatch, float, float]]:
    """Collect a batch per trainer. The caller chooses which models to update."""
    envs = [trainer.env for trainer in trainers]
    if [env.mg_id for env in envs] != [1, 2, 3, 4, 5]:
        raise ValueError("Supply the trainers for MG1 through MG5 in order")
    horizon = trainers[0].config.horizon
    if horizon <= 0 or any(t.config.horizon != horizon for t in trainers):
        raise ValueError("All trainers need the same positive rollout horizon")

    obs = joint_reset(envs)
    states = np.empty((len(envs), horizon + 1, len(obs[0])), dtype=np.float32)
    actions = np.empty((len(envs), horizon, envs[0].action_space.shape[0]), dtype=np.float32)
    latent = np.empty_like(actions)
    use_latent = [hasattr(t.actor, "sample_for_ppo") for t in trainers]
    logp = np.empty((len(envs), horizon), dtype=np.float32)
    rewards = np.empty_like(logp)
    costs = np.empty_like(logp)
    done = np.empty(horizon, dtype=np.float32)
    states[:, 0] = obs
    for k in range(horizon):
        for i, trainer in enumerate(trainers):
            x = torch.as_tensor(states[i, k], device=trainer.device).unsqueeze(0)
            if use_latent[i]:
                action, prob, z = trainer.actor.sample_for_ppo(x)
                latent[i, k] = z[0].cpu().numpy()
            else:
                action, prob = trainer.actor.act(x, deterministic=False)
            actions[i, k] = action[0].cpu().numpy()
            logp[i, k] = prob.item()
        transitions = joint_step(envs, actions[:, k])
        terminal = (k + 1) % envs[0].episode_horizon == 0
        if len(transitions) != len(envs) or any(bool(s[2]) != terminal for s in transitions):
            raise RuntimeError("Clients must end together at the daily horizon")
        for i, (next_obs, reward, _, info) in enumerate(transitions):
            states[i, k + 1] = next_obs
            rewards[i, k] = reward
            costs[i, k] = info["constraint_cost"]
        done[k] = terminal
        if terminal and k + 1 < horizon:
            states[:, k + 1] = joint_reset(envs)

    results = []
    for i, trainer in enumerate(trainers):
        x = torch.as_tensor(states[i], device=trainer.device)
        vr = trainer.reward_critic(x).reshape(-1).cpu().numpy()
        vc = trainer.safety_critic(x).reshape(-1).cpu().numpy()
        batch = RolloutBatch(
            obs=states[i, :-1], act=actions[i], rew=rewards[i],
            latent=latent[i] if use_latent[i] else None,
            cost=costs[i] * trainer.config.cost_scale, real_cost=costs[i],
            done=done.copy(), logp=logp[i],
            val_r=vr[:-1], next_val_r=np.where(done, 0.0, vr[1:]),
            val_c=vc[:-1], next_val_c=np.where(done, 0.0, vc[1:]),
        )
        results.append((batch, _episode_mean(batch.rew, done),
                        _episode_mean(batch.real_cost, done)))
    return results
