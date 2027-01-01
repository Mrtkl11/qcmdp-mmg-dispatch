"""Compare repeated Pauli-Z measurements with local reward and safety values."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config


def apply_value_head(expectations, state):
    weight = np.asarray(state["weight"], dtype=float)
    bias = np.asarray(state["bias"], dtype=float)
    return (expectations @ weight.T + bias).reshape(-1)


def summarize(config_path):
    cfg = load_config(config_path)
    payload = json.loads(cfg["payload_path"].read_text(encoding="utf-8"))
    if (payload["origin"]["mg_id"] != cfg["mg_id"] or payload["shots"] != cfg["shots"]
            or payload["repetitions"] != cfg["repetitions"]):
        raise ValueError("Hardware configuration differs from the exported payload")
    data = pd.read_csv(cfg["measurement_path"])
    z_columns = [f"z{i}" for i in range(payload["n_qubits"])]
    keys = ["critic", "state_label", "repetition"]
    missing = set(keys + z_columns) - set(data.columns)
    if missing:
        raise ValueError(f"Missing measurement columns: {sorted(missing)}")
    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("Missing or duplicate critic, state label or repetition identifier")
    if (not data["critic"].isin(payload["critics"]).all()
            or not data["state_label"].isin(payload["state_labels"]).all()):
        raise ValueError("Unknown critic or state label")
    z = data[z_columns].to_numpy(dtype=float)
    if not np.isfinite(z).all() or (np.abs(z) > 1).any():
        raise ValueError("Pauli-Z expectations must be finite and in [-1, 1]")
    rows = []
    for name, critic in payload["critics"].items():
        for i, label in enumerate(payload["state_labels"]):
            mask = (data["critic"] == name) & (data["state_label"] == label)
            values = apply_value_head(z[mask.to_numpy()], critic["value_head"])
            if values.size != cfg["repetitions"]:
                raise ValueError(f"Unexpected repetition count for {name} / {label}")
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if values.size > 1 else np.nan
            local = float(critic["local_values"][i])
            rows.append(dict(
                critic=name, state_label=label, repetitions=values.size,
                shots=payload["shots"], local_value=local, hardware_mean=mean,
                hardware_standard_deviation=std,
                confidence_95_half_width=1.96 * std / np.sqrt(values.size),
                relative_error_percent=100 * abs(mean - local) / abs(local) if local else np.nan,
            ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = load_config(args.config)["summary_path"]
        summary = summarize(args.config)
        output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output, index=False, mode="x")
        print(output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
