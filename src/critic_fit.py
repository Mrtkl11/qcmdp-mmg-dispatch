"""Frozen-policy MG1 value estimation and analytical peak/valley inference."""
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .qcmdp_model_pennylane import VQCCritic
from .joint import joint_dispatch


STEPS = 96


def discounted_returns(values, gamma):
    """One day's Monte Carlo returns with zero continuation after midnight."""
    result = np.empty(len(values), dtype=float)
    total = 0.0
    for i in reversed(range(len(values))):
        total = float(values[i]) + gamma * total
        result[i] = total
    return result


def rolling_folds(train_days, test_days):
    dates = [date.fromisoformat(d) for d in (*train_days, *test_days)]
    if dates != sorted(set(dates)):
        raise ValueError("Expected ordered, disjoint training and evaluation dates")
    if len(train_days) < 2 or not test_days:
        raise ValueError("Need at least two training days and one evaluation day")
    # Preselected expanding prefixes, each validated on the next training day.
    ends = sorted({max(1, len(train_days) * k // 4) for k in (1, 2, 3)})
    return [(train_days[:i], train_days[i]) for i in ends]


@dataclass
class Trajectory:
    obs: np.ndarray
    reward: np.ndarray
    cost: np.ndarray
    load: np.ndarray


@torch.no_grad()
def _collect(make_env, trainer, days):
    obs, reward, cost, load = [], [], [], []
    for day in days:
        envs = [make_env(i, day) for i in range(1, 6)]
        try:
            states = []
            history = joint_dispatch(trainer, envs, states)[0]
            if len(states) != STEPS or len(history) != STEPS:
                raise ValueError(f"Expected 96 transitions on {day}")
            obs.extend(states)
            rewards = [r["reward"] for r in history]
            costs = [r["constraint_cost"] for r in history]
            load.extend(r["load_demand"] for r in history)
            reward.extend(discounted_returns(rewards, trainer.config.gamma))
            cost.extend(discounted_returns(costs, trainer.config.gamma))
        finally:
            for env in envs:
                if hasattr(env, "close"):
                    env.close()
    trajectory = Trajectory(np.stack(obs), np.array(reward), np.array(cost), np.array(load))
    if not all(np.isfinite(x).all() for x in vars(trajectory).values()):
        raise ValueError("Non-finite observation, load or target")
    return trajectory


@dataclass
class Estimate:
    model: VQCCritic
    center: float
    scale: float

    @torch.no_grad()
    def predict(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=next(self.model.parameters()).device)
        prediction = self.model(x).cpu().double().numpy() * self.scale + self.center
        if not np.isfinite(prediction).all():
            raise FloatingPointError("Non-finite value prediction")
        return prediction


def _optimize(trainer, obs, target, seed, epochs):
    """Yield snapshots at candidate epochs along a single optimization path."""
    cfg = trainer.config
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = VQCCritic(obs.shape[1], 1, trainer.reward_critic.qcfg).to(trainer.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.critic_lr)
    center, scale = float(target.mean()), float(target.std()) or 1.0
    x = torch.as_tensor(obs, dtype=torch.float32, device=trainer.device)
    y = torch.as_tensor((target - center) / scale, dtype=torch.float32, device=trainer.device)
    for epoch in range(1, max(epochs) + 1):
        model.train()
        order = rng.permutation(len(obs))
        for start in range(0, len(order), cfg.batch_size):
            batch = order[start:start + cfg.batch_size]
            loss = (model(x[batch]) - y[batch]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm,
                                            error_if_nonfinite=True)
            opt.step()
        if epoch in epochs:
            yield epoch, Estimate(model.eval(), center, scale)


def _errors(prediction, truth):
    residual = prediction - truth
    return float(np.mean(residual ** 2) ** .5), float(np.mean(abs(residual)))


def _fit_one(trainer, train, folds, seed, candidates, validation):
    rseed, cseed = map(int, np.random.SeedSequence(seed).generate_state(2))
    scores = {epoch: [] for epoch in candidates}
    for prefix, day in folds:
        n = len(prefix) * STEPS
        for epoch, estimator in _optimize(trainer, train.obs[:n], train.cost[:n], cseed, candidates):
            pred = estimator.predict(train.obs[n:n + STEPS])
            rmse, mae = _errors(pred, train.cost[n:n + STEPS])
            scores[epoch].append(rmse)
            validation.append(dict(seed=seed, train_days=len(prefix), train_end=prefix[-1],
                                   validation_day=day, epochs=epoch, cost_rmse=rmse, cost_mae=mae))
    best = min(candidates, key=lambda e: (np.mean(scores[e]), e))
    settings = dict(seed=seed, reward_seed=rseed, cost_seed=cseed,
                    reward_epochs=candidates[0], cost_epochs=best)
    models = {}
    for channel in ("reward", "cost"):
        _, models[channel] = next(_optimize(
            trainer, train.obs, getattr(train, channel), settings[channel + "_seed"],
            [settings[channel + "_epochs"]]))
        settings[channel + "_center"] = models[channel].center
        settings[channel + "_scale"] = models[channel].scale
    return settings, models


def _peak_valley(trainer, test, days, output):
    # Use the original RL critics. Their safety readout is in scaled units.
    ix = np.array([test.load.argmax(), test.load.argmin()])
    x = test.obs[ix]
    reward = Estimate(trainer.reward_critic, 0., 1.).predict(x)
    cost = Estimate(trainer.safety_critic, 0., 1.).predict(x)
    pd.DataFrame(dict(state=["peak", "valley"], day=np.asarray(days)[ix // STEPS],
                      step=ix % STEPS, load_kw=test.load[ix], reward=reward,
                      cost_scaled=cost, cost=cost / trainer.config.cost_scale,
                      observation=[json.dumps(v.tolist()) for v in x])).to_csv(
                          output / "peak_valley.csv", index=False)


def fit(make_env, trainer, train_days, test_days, seeds, output, *, smoke=False):
    """Estimate errors from independent fits to one fixed actor's trajectories."""
    seeds = list(map(int, seeds))
    folds = rolling_folds(train_days, test_days)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct fit seeds")
    if not smoke and (len(seeds) != 5 or len(test_days) != 8):
        raise ValueError("Expected five fits and eight evaluation days")
    cfg = trainer.config
    if cfg.cost_scale <= 0 or not trainer.reward_critic.analytic or not trainer.safety_critic.analytic:
        raise ValueError("Use analytical simulation and a positive cost scale")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    epochs = 1 if smoke else cfg.epochs
    candidates = [epochs, 2 * epochs]
    validation, estimates, settings = [], [], []
    train = _collect(make_env, trainer, train_days)
    with torch.random.fork_rng(devices=None if torch.cuda.is_available() else []):
        for seed in seeds:
            params, models = _fit_one(trainer, train, folds, seed, candidates, validation)
            estimates.append(models)
            settings.append(params)
            torch.save({name: model.model.state_dict() for name, model in models.items()},
                       output / f"critics_{seed}.pt")
    # Freeze model choices before reading the first held-out observation.
    pd.DataFrame(validation).to_csv(output / "rolling_validation.csv", index=False)
    protocol = dict(smoke=smoke, train_days=list(train_days), evaluation_days=list(test_days),
                    fits=settings, gamma=cfg.gamma, batch_size=cfg.batch_size,
                    critic_lr=cfg.critic_lr, cost_scale=cfg.cost_scale, mg_id=1,
                    deterministic_actor=True, joint_dispatch=True, cost_epochs=candidates,
                    rolling="Expanding training quarters, next-day mean RMSE, shorter epoch ties",
                    scaling="Fit-window target mean and population SD, metrics in original units",
                    peak_valley="First load maximum and minimum across MG1 evaluation days, original RL critics")
    (output / "fit_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    test = _collect(make_env, trainer, test_days)
    _peak_valley(trainer, test, test_days, output)
    rows, metrics = [], []
    for seed, models in zip(seeds, estimates):
        values = dict(seed=seed, day=np.repeat(test_days, STEPS),
                      step=np.tile(np.arange(STEPS), len(test_days)))
        record = dict(seed=seed)
        for name, estimator in models.items():
            actual = getattr(test, name)
            predictions = estimator.predict(test.obs)
            values[name + "_mc"] = actual
            values[name + "_prediction"] = predictions
            record[name + "_rmse"], record[name + "_mae"] = _errors(predictions, actual)
        rows.append(pd.DataFrame(values))
        metrics.append(record)
    pd.concat(rows, ignore_index=True).to_csv(output / "critic_predictions.csv", index=False)
    scores = pd.DataFrame(metrics)
    scores.to_csv(output / "critic_metrics.csv", index=False)
    summary = scores.drop(columns="seed").mean().to_dict()
    for name in ("actor", "reward_critic", "safety_critic"):
        summary[name + "_parameters"] = sum(p.numel() for p in getattr(trainer, name).parameters()
                                             if p.requires_grad)
    summary["combined_critic_parameters"] = summary["reward_critic_parameters"] + summary["safety_critic_parameters"]
    summary["total_parameters"] = summary["actor_parameters"] + summary["combined_critic_parameters"]
    summary["fit_count"] = len(seeds)
    pd.DataFrame([summary]).to_csv(output / "table2_fit.csv", index=False)
    return summary
