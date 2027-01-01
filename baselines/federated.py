"""Ring training with shared-feeder collection or sequential model exchange."""
from copy import deepcopy
from time import perf_counter

import numpy as np
from src.protocol import (
    active_clients, append, checkpoint, evaluate, sequential_mix, training_clients, weights,
)
from src.ring import ring_mean
from .common import synchronize, train_step


def federate(workers, validation, cfg, out):
    fed = cfg["federated"]
    shared = deepcopy(weights(workers[0]))
    interactions = 0
    returns = []
    steps = []
    for index in range(1, fed["rounds"] + 1):
        active = training_clients(index, fed)
        start = perf_counter()
        if cfg["system"] == 123:
            for worker in workers:
                synchronize(worker, shared)
                for step in range(1, fed["local_updates"] + 1):
                    train_step([worker], active, index, step, out)
                shared = sequential_mix(shared, weights(worker), fed["mix_alpha"])
        elif active:
            for mg in active:
                synchronize(workers[mg - 1], shared)
            for step in range(1, fed["local_updates"] + 1):
                train_step(workers, active, index, step, out)
            shared = ring_mean(
                [weights(workers[i - 1]) for i in active], shared, fed["inter_round_momentum"]
            )
            # A client that goes offline in the next round retains this shared policy.
            for mg in active:
                workers[mg - 1].load_state_dict_bundle(shared)
        elapsed = perf_counter() - start
        interactions += len(active) * fed["local_updates"] * workers[0].config.horizon
        workers[0].load_state_dict_bundle(shared)
        metrics = evaluate(workers[0], validation)
        row = dict(round=index, active_clients=len(active_clients(index, fed["outage"])),
                   training_clients=len(active), interactions=interactions,
                   local_seconds=elapsed, validation_day=cfg["validation_day"], **metrics)
        append(out / "rounds.csv", row)
        checkpoint(out, shared)
        if index in (1, 20, 40, 41) or index % 10 == 0:
            checkpoint(out, shared, f"round{index:02d}.pt")
        returns.append(metrics["return_mean"])
        steps.append(interactions)
        print("round", index, "return", returns[-1], flush=True)
    span = steps[-1] - steps[0]
    area = np.dot(np.diff(steps), (np.asarray(returns[:-1]) + returns[1:]) * 0.5)
    return dict(rounds=len(returns), interactions=interactions,
                normalized_auc=float(area / span) if span else None,
                last10=float(np.mean(returns[-10:])), last=returns[-1])


if __name__ == "__main__":
    from .runner import main
    main(ring_only=True)
