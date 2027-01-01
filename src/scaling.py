"""Measure single-host ring aggregation and estimate link costs.

Messages contain dense tensor values in their saved dtypes and one binary64
multiplier. The fixed key order and tensor shapes are known at both ends.
The calculation excludes PyTorch file metadata and transport headers.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import pandas as pd
import torch

from .ring import ring_mean


CLIENTS = (5, 10, 20, 50, 100)
HOP_SECONDS = 0.001
MOMENTUM = 0.2


def message_bytes(weights):
    """Return the aggregation and synchronization byte counts for one hop."""
    blocks = ("actor", "reward_critic", "safety_critic")
    if set(weights) != {*blocks, "lagrange_multiplier"}:
        raise ValueError("Expected the Q-CMDP actor, both critics and a multiplier")
    multiplier = weights["lagrange_multiplier"]
    if not isinstance(multiplier, (float, int)) or not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError("Expected a nonnegative scalar multiplier")
    aggregate = sync = 8
    for name in blocks:
        block = weights[name]
        if not isinstance(block, Mapping) or not block:
            raise ValueError(f"Missing weights for {name}")
        if name != "actor" and "q_weights" not in block:
            raise ValueError(f"Missing quantum angles for {name}")
        for key, value in block.items():
            if not torch.is_tensor(value) or not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"Invalid model parameter {name}.{key}")
            size = value.numel() * value.element_size()
            sync += size
            aggregate += size * (2 if "q_weights" in key else 1)
    return aggregate, sync


def local_seconds(rounds):
    """Use the median serial time of rounds with all five clients active."""
    if rounds["round"].isna().any() or rounds["round"].duplicated().any():
        raise ValueError("Expected one timing record per round")
    measured = rounds.loc[rounds["active_clients"] == 5, "local_seconds"]
    if measured.empty or any(not math.isfinite(t) or t <= 0 for t in measured):
        raise ValueError("Need positive finite local_seconds for five-client rounds")
    return float(median(measured) / 5)


def estimate(n, aggregate_bytes, sync_bytes, local_s, aggregation_s):
    hops = 2 * (n - 1)
    volume = (n - 1) * (aggregate_bytes + sync_bytes)
    slow = 8 * volume / 100_000_000 + hops * HOP_SECONDS
    fast = 8 * volume / 1_000_000_000 + hops * HOP_SECONDS
    return dict(clients=n, aggregation_ms=aggregation_s * 1000,
                volume_MB=volume / 1_000_000, communication_100Mbps_s=slow,
                communication_1Gbps_s=fast, round_100Mbps_s=local_s + aggregation_s + slow,
                aggregation_bytes=aggregate_bytes, synchronization_bytes=sync_bytes,
                volume_bytes=volume, transmissions=hops, local_training_s=local_s)


def benchmark(run: Path, output: Path, repeats: int = 21):
    """Clone trained weights before timing. Time only the sequential aggregation."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    weights = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    weights.pop("config", None)
    pa, ps = message_bytes(weights)
    rounds = pd.read_csv(run / "rounds.csv")
    local_s = local_seconds(rounds)
    rows, timings, replicas = [], [], []
    for n in CLIENTS:
        replicas.extend(deepcopy(weights) for _ in range(n - len(replicas)))
        ring_mean(replicas, weights, MOMENTUM)
        samples = []
        for trial in range(1, repeats + 1):
            start = perf_counter_ns()
            ring_mean(replicas, weights, MOMENTUM)
            elapsed_ns = perf_counter_ns() - start
            samples.append(elapsed_ns)
            timings.append(dict(clients=n, repetition=trial, aggregation_ns=elapsed_ns))
        rows.append(estimate(n, pa, ps, local_s, median(samples) / 1e9))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "table3.csv", index=False)
    pd.DataFrame(timings).to_csv(output / "aggregation_samples.csv", index=False)
    assumptions = dict(
        device="cpu", torch_threads=torch.get_num_threads(), repeats=repeats,
        untimed_warmups_per_scale=1, momentum=MOMENTUM,
        five_client_rounds=rounds.loc[rounds["active_clients"] == 5, "round"].tolist(),
        local_time="Median five-client serial local_seconds divided by five",
        message="Dense tensors at saved precision and binary64 multiplier, no headers",
        angles="Sine and cosine sums during aggregation, angles during synchronization",
        bytes_per_MB=1_000_000, hop_seconds=HOP_SECONDS,
        round_time="Equal parallel local training time plus aggregation and 100 Mb/s communication",
    )
    (output / "timing_protocol.json").write_text(json.dumps(assumptions, indent=2), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()
    torch.set_num_threads(1)
    benchmark(args.run, args.output, args.repeats)


if __name__ == "__main__":
    main()
