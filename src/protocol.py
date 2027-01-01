"""Local updates, model exchange and daily validation."""
import csv
import time
from dataclasses import asdict
from copy import deepcopy

import numpy as np
import torch

from .joint import joint_dispatch
from .metrics import check_storage, summarize, save_dispatch
from .ring import ring_mean
from .team import collect_team


def weights(trainer):
    return {k: v for k, v in trainer.state_dict_bundle().items() if k != "config"}


def receive(trainer, bundle):
    trainer.load_state_dict_bundle(bundle)
    for opt in (trainer.actor_opt, trainer.reward_critic_opt, trainer.safety_critic_opt):
        opt.state.clear()


def append(path, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def checkpoint(out, bundle, name="model.pt"):
    tmp = out / (name + ".new")
    torch.save(bundle, tmp)
    tmp.replace(out / name)


def active_clients(index, outage):
    if outage and 21 <= index <= 40:
        return (1, 2, 4, 5)
    return (1, 2, 3, 4, 5)


def training_clients(index, fed):
    """Without bypass, an interrupted ring cannot complete an update."""
    active = active_clients(index, fed["outage"])
    if len(active) < 5 and fed.get("topology_reconfiguration") is False:
        return ()
    return active


def synchronize(workers, active, shared):
    for i in active:
        receive(workers[i - 1], shared)


@torch.no_grad()
def sequential_mix(incoming, local, alpha, name=""):
    if isinstance(incoming, dict):
        if incoming.keys() != local.keys():
            raise ValueError("Incompatible client models")
        return {k: sequential_mix(v, local[k], alpha, name+"."+k) for k,v in incoming.items()}
    if "q_weights" in name:
        return torch.atan2(alpha*incoming.sin() + (1-alpha)*local.sin(),
                           alpha*incoming.cos() + (1-alpha)*local.cos())
    return alpha*incoming + (1-alpha)*local


def dual_record(previous, stats, cfg):
    error = stats.horizon_cost - cfg.cost_limit
    expected = max(0., previous + cfg.lambda_lr * error)
    if not np.isclose(expected, stats.lambda_value, rtol=1e-10, atol=1e-10):
        raise ValueError("Multiplier update disagrees with the unscaled daily cost")
    return dict(lambda_before=previous, budget_error=error, lambda_change=stats.lambda_value-previous)


def update(trainer, batch, index, step, out):
    rollout, reward, cost = batch
    previous = trainer.lagrange_multiplier
    stats = trainer.update(rollout)
    row = dict(round=index, mg=trainer.env.mg_id, update=step, episode_return=reward,
               episode_constraint_cost=cost, **asdict(stats), **dual_record(previous, stats, trainer.config))
    if not np.isfinite(list(row.values())).all():
        raise FloatingPointError("Nonfinite training metric")
    append(out / "training.csv", row)
    return row


@torch.no_grad()
def evaluate(trainer, envs, export=None):
    if len(envs) == 1:
        env = envs[0]
        obs = env.reset()
        for _ in range(env.episode_horizon):
            x = torch.as_tensor(obs, device=trainer.device, dtype=torch.float32)[None]
            action, _ = trainer.actor.act(x, deterministic=True)
            obs, _, done, _ = env.step(action[0].cpu().numpy())
            if done:
                break
        histories = [env.operation_history]
    else:
        histories = joint_dispatch(trainer, envs)
    result = summarize(histories, envs[0].time_step, trainer.config.cost_limit,
                       envs[0].capacity_violation_weight,
                       (envs[0].voltage_min_pu, envs[0].voltage_max_pu))
    for env, history in zip(envs, histories):
        lo, hi, fuel = check_storage(history, env.battery_soc_min, env.battery_soc_max)
        result[env.zone_name+"_soc_min"] = lo
        result[env.zone_name+"_soc_max"] = hi
        result[env.zone_name+"_fuel_end"] = fuel
    if export:
        save_dispatch(histories, export)
    return result


def single(trainer, out):
    history = []
    for index in range(1, trainer.config.updates+1):
        row = update(trainer, trainer.collect_rollout(), 0, index, out)
        history.append(row["episode_return"])
        if index % trainer.config.log_interval == 0 or index == 1:
            print("update", index, row, flush=True)
            checkpoint(out, weights(trainer))
    checkpoint(out, weights(trainer))
    return dict(updates=len(history), last100=float(np.mean(history[-100:])))


def check_aggregation(shared, expected):
    if not np.isclose(shared["lagrange_multiplier"], expected, rtol=1e-9, atol=1e-10):
        raise ValueError("Unexpected shared multiplier")
    for name in ("reward_critic", "safety_critic"):
        if not torch.isfinite(shared[name]["q_weights"]).all():
            raise ValueError("Nonfinite shared circuit angles")


def federate(workers, evaluator, validation, cfg, out):
    fed = cfg["federated"]
    shared = deepcopy(weights(workers[0]))
    interactions = 0
    x, y = [], []
    for index in range(1, fed["rounds"]+1):
        active = training_clients(index, fed)
        expected = shared["lagrange_multiplier"]
        start = time.perf_counter()
        if not active:
            elapsed = 0.0
        elif cfg["system"] == 123:
            for worker in workers:
                receive(worker, shared)
                for u in range(1, fed["local_updates"]+1):
                    update(worker, worker.collect_rollout(), index, u, out)
                shared = sequential_mix(shared, weights(worker), fed["mix_alpha"])
                expected += (1-fed["mix_alpha"]) * (worker.lagrange_multiplier - expected)
                check_aggregation(shared, expected)
            elapsed = time.perf_counter()-start
        else:
            if index == 1:
                synchronize(workers, active, shared)
            elif fed["outage"] and index == 41:
                synchronize(workers, (3,), shared)
            for u in range(1, fed["local_updates"]+1):
                batches = collect_team(workers)
                for i in active:
                    update(workers[i-1], batches[i-1], index, u, out)
            elapsed = time.perf_counter()-start
            shared = ring_mean([weights(workers[i-1]) for i in active],
                               shared, fed["inter_round_momentum"])
            mean = np.mean([workers[i-1].lagrange_multiplier for i in active])
            expected += (1-fed["inter_round_momentum"]) * (mean - expected)
            check_aggregation(shared, expected)
            synchronize(workers, active, shared)
        interactions += len(active) * fed["local_updates"] * workers[0].config.horizon
        evaluator.load_state_dict_bundle(shared)
        metrics = evaluate(evaluator, validation)
        row = dict(round=index, active_clients=len(active_clients(index, fed["outage"])),
                   training_clients=len(active), interactions=interactions,
                   local_seconds=elapsed, validation_day=cfg["validation_day"],
                   lambda_value=shared["lagrange_multiplier"], **metrics)
        append(out / "rounds.csv", row)
        checkpoint(out, shared)
        if index in (1, 20, 40, 41) or index % 10 == 0:
            checkpoint(out, shared, f"round{index:02d}.pt")
        print("round", index, "local_s", round(elapsed, 3), "return", metrics["return_mean"],
              "voltage_pct", metrics["voltage_pct"], "overload_pct", metrics["overload_pct"], flush=True)
        x.append(interactions)
        y.append(metrics["return_mean"])
    auc = (float(np.dot(np.diff(x), (np.asarray(y[:-1])+y[1:])*0.5)/(x[-1]-x[0]))
           if len(x)>1 else None)
    return dict(rounds=len(x), interactions=interactions, normalized_auc=auc,
                last10=float(np.mean(y[-10:])), last=y[-1])
