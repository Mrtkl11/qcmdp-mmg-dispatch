"""Shared collection and model synchronization for comparison algorithms."""
from dataclasses import asdict

import numpy as np
import torch

from src.protocol import append
from src.team import collect_team
from .off_policy import SACTrainer, sac_rollout


def synchronize(worker, shared):
    worker.load_state_dict_bundle(shared)
    # Local replay stays on its own microgrid. Reset Adam moments on model exchange.
    for option in vars(worker).values():
        if isinstance(option, torch.optim.Optimizer):
            option.state.clear()


def train_step(workers, active, index, step, out):
    if isinstance(workers[0], SACTrainer):
        metrics = sac_rollout(workers, active)
    else:
        batches = collect_team(workers) if len(workers) > 1 else [workers[0].collect_rollout()]
        metrics = []
        for worker, (rollout, reward, cost) in zip(workers, batches):
            stats = {}
            if worker.env.mg_id in active:
                stats = asdict(worker.update(rollout))
            metrics.append(dict(episode_return=reward, episode_constraint_cost=cost, **stats))
    for worker, row in zip(workers, metrics):
        if worker.env.mg_id in active:
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError("Nonfinite baseline training metric")
            append(out / "training.csv", dict(round=index, mg=worker.env.mg_id, update=step, **row))
    return metrics
