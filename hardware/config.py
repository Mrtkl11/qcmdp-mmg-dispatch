"""Read local settings for circuit export and measurement analysis."""
import json
from pathlib import Path


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError("Expected a hardware configuration object")
    for key in ("experiment_config", "data_path", "checkpoint_dir", "payload_path",
                "measurement_path", "summary_path"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f"Provide a path for {key}")
        cfg[key] = (path.parent / cfg[key]).resolve()
    for key in ("shots", "repetitions", "mg_id"):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["mg_id"] > 5:
        raise ValueError("mg_id must identify one of the five microgrids")
    if len({cfg[k] for k in ("payload_path", "measurement_path", "summary_path")}) != 3:
        raise ValueError("Use distinct files for the payload, measurements and summary")
    return cfg
