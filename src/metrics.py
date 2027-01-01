"""Daily dispatch metrics and lossless export for the common feeder rollout."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _check_day(histories, dt):
    if len(histories) not in (1, 5) or not all(histories):
        raise ValueError("Provide one microgrid history or all five joint histories")
    first = histories[0]
    if not np.isfinite(dt) or dt <= 0 or not np.isclose(len(first) * dt, 24):
        raise ValueError("A daily summary requires one full 24-hour dispatch")
    start = pd.Timestamp(first[0]["timestamp"])
    expected = pd.date_range(start.normalize(), periods=len(first), freq=pd.Timedelta(hours=dt))
    groups = set()
    for history in histories:
        group = history[0]["mg"]
        if group in groups or any(row["mg"] != group for row in history):
            raise ValueError("Duplicate or mixed microgrid identifiers")
        groups.add(group)
        if not pd.DatetimeIndex([r["timestamp"] for r in history]).equals(expected):
            raise ValueError("Missing, out-of-order or asynchronous time steps")
        if history is first:
            continue
        for r, common in zip(history, first):
            if (r["network_total_loss_kw"] != common["network_total_loss_kw"]
                    or r["bus_voltage_pu"] != common["bus_voltage_pu"]
                    or r["line_loading_pu"] != common["line_loading_pu"]
                    or r.get("phase_voltage_rows") != common.get("phase_voltage_rows")):
                raise ValueError("Joint histories must share one feeder solution")


def summarize(histories, dt, cost_limit=None, capacity_weight=None, voltage_limits=None):
    """Report per-client daily means and totals. Count shared network samples once."""
    _check_day(histories, dt)
    network = histories[0]
    voltage = np.asarray([
        [v for _, _, v in row["phase_voltage_rows"]]
        if "phase_voltage_rows" in row else row["bus_voltage_pu"] for row in network
    ], dtype=float)
    loading = np.asarray([list(r["line_loading_pu"].values()) for r in network], dtype=float)
    if not voltage.size or not loading.size or not np.isfinite(voltage).all() or not np.isfinite(loading).all():
        raise ValueError("Missing or nonfinite voltage or loading data")
    # Voltage counts use the limits selected when constructing the environment.
    n_bad = sum(r["voltage_violations"] for r in network)
    n_samples = sum(r["voltage_samples"] for r in network)
    if n_samples != voltage.size or not 0 <= n_bad <= n_samples:
        raise ValueError("Inconsistent voltage sample counts")
    errors = np.array([r["power_balance_error"] for hist in histories for r in hist])
    result = dict(
        voltage_pct=100.0 * n_bad / n_samples,
        overload_pct=float(100.0 * np.mean(loading > 1.0)),
        loss_kwh=float(sum(r["network_total_loss_kw"] for r in network) * dt),
        vmin=float(voltage.min()), vmax=float(voltage.max()),
        balance_error_kw=float(np.max(np.abs(errors))),
    )
    if voltage_limits is not None:
        lo, hi = voltage_limits
        under = int((voltage < lo).sum())
        over = int((voltage > hi).sum())
        if not 0 < lo < hi or n_bad != under + over:
            raise ValueError("Voltage samples and violation counts disagree")
        result.update(undervoltage_count=under, overvoltage_count=over,
                      voltage_samples=int(voltage.size), overloaded_count=int((loading > 1.).sum()),
                      branch_samples=int(loading.size))
    # Rewards, dual costs and currency values already include their time scaling.
    for name, key, factor in (
        ("return", "reward", 1.0),
        ("direct_cost", "operating_cost", 1.0),
        ("constraint", "constraint_cost", 1.0),
        ("shed_kwh", "load_shedding", dt),
        ("curtail_kwh", "curtailment", dt),
        ("background_shed_kwh", "background_load_shedding_kw", dt),
    ):
        total = float(sum(r[key] for hist in histories for r in hist) * factor)
        result[name + "_total"] = total
        result[name + "_mean"] = total / len(histories)
        if name not in ("return", "constraint"):
            result[name] = result[name + "_mean"]
    if "load_demand" in network[0]:
        for field in ("load_demand","served_load_demand","pv_power","wind_power"):
            result[field+"_kwh"] = float(sum(r[field] for h in histories for r in h)*dt / len(histories))
        if not np.isclose(result["served_load_demand_kwh"]+result["shed_kwh"],result["load_demand_kwh"]):
            raise ValueError("Load service and shedding do not reconcile")
    if "boundary_import_kw" in network[0]:
        gaps = np.array([r["boundary_import_kw"] - r["grid_power"] for h in histories for r in h])
        recorded = np.array([r["boundary_minus_schedule_kw"] for h in histories for r in h])
        if not np.allclose(gaps, recorded, rtol=1e-9, atol=1e-8):
            raise ValueError("Boundary flow and scheduled exchange disagree with the recorded difference")
        result["boundary_gap_max_kw"] = float(np.max(np.abs(gaps)))
        result["boundary_gap_mean_kw"] = float(np.mean(np.abs(gaps)))
        if "load_response_kw" in network[0]:
            response = np.array([r["load_response_kw"] for h in histories for r in h])
            result["boundary_residual_max_kw"] = float(np.max(np.abs(gaps-response)))
            result["load_response_mean_kw"] = float(np.mean(np.abs(response)))
    if "recourse_cost" in network[0]:
        for field in ("economic_cost", "recourse_cost", "shaping_cost"):
            result[field] = float(sum(r[field] for h in histories for r in h) / len(histories))
        subtotal = result["direct_cost"] + result["recourse_cost"] + result["shaping_cost"]
        if not np.isclose(subtotal, result["economic_cost"], rtol=1e-9, atol=1e-8):
            raise ValueError("Economic cost components do not reconcile")
    if capacity_weight is not None:
        for field, label, factor in [
            ("voltage_penalty", "voltage_cost", 1.),
            ("branch_capacity_excess_kw", "branch_cost", capacity_weight),
            ("dispatch_capacity_excess_kw", "channel_cost", capacity_weight),
        ]:
            result[label] = float(sum(r[field] for h in histories for r in h) * factor / len(histories))
        total = result["voltage_cost"] + result["branch_cost"] + result["channel_cost"]
        if not np.isclose(total, result["constraint_mean"], rtol=1e-9, atol=1e-8):
            raise ValueError("Safety cost components do not reconcile")
    if cost_limit is not None:
        if not np.isfinite(cost_limit) or cost_limit < 0:
            raise ValueError("Invalid per-client cost budget")
        for history in histories:
            mg = history[0]["mg"]
            cost = float(sum(r["constraint_cost"] for r in history))
            result[f"{mg}_cost"] = cost
            result[f"{mg}_excess"] = max(0., cost - cost_limit)
            result[f"{mg}_over_budget"] = int(cost > cost_limit)
            result[f"{mg}_return"] = float(sum(r["reward"] for r in history))
        excess = [result[h[0]["mg"]+"_excess"] for h in histories]
        result["any_over_budget"] = int(max(excess) > 0.)
        result["peak_client_excess"] = max(excess)
    if not all(np.isfinite(x) for x in result.values()):
        raise ValueError("Nonfinite dispatch metric")
    return result


def check_storage(history, minimum, maximum):
    soc = np.asarray([r["battery_soc"] for r in history])
    fuel = np.asarray([r["fuel_level"] for r in history])
    if not np.all((soc >= minimum) & (soc <= maximum)):
        raise ValueError("Battery state outside the configured range")
    if not np.all((fuel >= 0) & (fuel <= 100+1e-8)) or np.any(np.diff(fuel) > 1e-8):
        raise ValueError("Diesel fuel outside the daily operating range")
    return float(soc.min()), float(soc.max()), float(fuel[-1])


def summarize_days(rows):
    """Combine complete daily records with explicit event denominators."""
    if not rows or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError("Expected days with consistent measurements")
    summary = pd.DataFrame(rows).mean().to_dict()
    summary.update(days=len(rows), vmin=min(r["vmin"] for r in rows),
                   vmax=max(r["vmax"] for r in rows),
                   balance_error_kw=max(r["balance_error_kw"] for r in rows))
    for k in rows[0]:
        if k.endswith("_soc_min"):
            summary[k] = min(r[k] for r in rows)
        if k.endswith(("_soc_max", "_max_kw")) or k == "peak_client_excess":
            summary[k] = max(r[k] for r in rows)
        if k.endswith(("_count", "_samples")):
            summary[k] = sum(int(r[k]) for r in rows)
        if k.endswith("_over_budget"):
            summary[k+"_days"] = sum(int(r[k]) for r in rows)
    if "branch_samples" in summary:
        summary["overload_pct"] = 100. * summary["overloaded_count"] / summary["branch_samples"]
        summary["voltage_pct"] = 100. * (summary["undervoltage_count"] +
                                         summary["overvoltage_count"]) / summary["voltage_samples"]
    return summary


def _encode(value):
    if isinstance(value, (list, dict, tuple, np.ndarray)):
        return json.dumps(value, allow_nan=False, default=lambda v: v.tolist(), separators=(",", ":"))
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def save_dispatch(histories, path):
    """Stream one gzip CSV. Arrays, dictionaries and phase rows use JSON."""
    path = Path(path)
    if path.suffix != ".gz":
        path = path.with_suffix(".csv.gz")
    if not histories or not all(histories):
        raise ValueError("No dispatch history to save")
    fields = ["MG", "timestamp"] + [
        name for name in histories[0][0] if name not in ("mg", "timestamp")
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for hist in histories:
            for row in hist:
                writer.writerow({("MG" if k == "mg" else k): _encode(v) for k, v in row.items()})
    return path
