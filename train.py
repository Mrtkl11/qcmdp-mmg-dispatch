"""Q-CMDP training with external configuration."""
import argparse
import json
import random
import hashlib
from pathlib import Path

import numpy as np
from src.metrics import summarize_days
import torch

from src.series import Series, SCENARIOS, calendar
from src.protocol import evaluate, single, federate, append
from src.qcmdp_single_mg_training import QCMDPConfig, QCMDPSingleMGTrainer


ROOT = Path(__file__).resolve().parent


def load_settings(path):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    schema = json.loads((ROOT / "configs/config.template.json").read_text(encoding="utf-8"))
    single = cfg.get("mode") == "single"
    skip = {"training.shots", "federated.topology_reconfiguration",
            "federated.mix_alpha" if cfg.get("system") == 33 else "federated.inter_round_momentum"}
    if not single:
        skip.update({"mg_id", "training.updates"})
    if cfg.get("system") != 123:
        skip.add("environment.max_control_iterations")
    else:
        skip.update({"environment.base_kv", "environment.zone_load_weights"})
    missing = []
    for key, fields in schema.items():
        if key == "federated" and single:
            continue
        if isinstance(fields, dict):
            section = cfg.get(key) or {}
            missing.extend(f"{key}.{k}" for k in fields
                           if section.get(k) is None and f"{key}.{k}" not in skip)
        elif cfg.get(key) is None and key not in skip:
            missing.append(key)
    if missing:
        raise ValueError("Missing configuration values: " + ", ".join(missing))
    if cfg["mode"] not in ("single", "ring") or cfg["system"] not in (33, 123):
        raise ValueError("Expected mode single or ring and system 33 or 123")
    cfg["training"].setdefault("shots", None)
    if not single:
        cfg["training"]["updates"] = cfg["federated"]["local_updates"]
        if cfg["federated"]["rounds"] <= 0:
            raise ValueError("rounds must be positive")
    if cfg["training"]["device"] == "auto":
        cfg["training"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ("updates", "epochs", "horizon", "batch_size", "log_interval", "n_layers", "n_qubits"):
        if not isinstance(cfg["training"][name], int) or cfg["training"][name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not 0 <= cfg["environment"]["initial_fuel_pct"] <= 100:
        raise ValueError("initial_fuel_pct must be a percentage")
    if cfg["validation_day"] not in calendar()["validation"]:
        raise ValueError("validation_day must be in October 2018")
    if cfg["environment"]["time_step"] != 0.25 or cfg["environment"]["episode_horizon"] != 96:
        raise ValueError("Daily runs require 96 quarter hours")
    if single:
        if cfg["mg_id"] not in range(1,6):
            raise ValueError("Invalid client")
    else:
        fed = cfg["federated"]
        if not isinstance(fed["outage"], bool) or (fed["outage"] and cfg["system"] != 33):
            raise ValueError("Outage requires the 33-bus ring")
        bypass = fed.get("topology_reconfiguration")
        if bypass is not None and not isinstance(bypass, bool):
            raise ValueError("topology_reconfiguration must be a boolean or null")
        key = "inter_round_momentum" if cfg["system"] == 33 else "mix_alpha"
        if not 0 <= fed[key] < 1:
            raise ValueError(f"Invalid {key}")
    return cfg


def settings_digest(cfg):
    active = {k:cfg[k] for k in ("mode","system","environment","training","validation_day")}
    if cfg["mode"] == "single":
        active["mg_id"] = cfg["mg_id"]
    else:
        mixer = "mix_alpha" if cfg["system"] == 123 else "inter_round_momentum"
        active["federated"] = {k:cfg["federated"][k] for k in ("rounds","local_updates","outage",mixer)}
        if cfg["federated"]["outage"] and cfg["federated"].get("topology_reconfiguration") is False:
            active["federated"]["topology_reconfiguration"] = False
    payload = json.dumps(active, sort_keys=True, allow_nan=False, separators=(",",":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def check_origin(model, manifest):
    path = model.parent / "manifest.json"
    if not path.exists():
        return "untracked"
    origin = json.loads(path.read_text(encoding="utf8"))
    checksum = origin.get("final_model_sha256")
    if model.name == "model.pt" and checksum and manifest.get("model_sha256") != checksum:
        raise ValueError("Model file checksum does not match the completed run")
    if (origin["action"] != "train" or origin["data_sha256"] != manifest["data_sha256"]
            or settings_digest(origin["config"]) != manifest["settings_sha256"]):
        raise ValueError("Checkpoint configuration or data does not match its training manifest")
    return "verified" if checksum and model.name == "model.pt" else "unverified_weights"


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run(cfg, csv, out, action="train", model=None, fit_seeds=None, export=False):
    params = QCMDPConfig.from_mapping(cfg["training"])
    seed = params.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = Series(csv, cfg["system"], cfg["environment"])
    solo = cfg["mode"] == "single"
    ids = [cfg["mg_id"]] if solo else list(range(1, 6))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty output directory: {out}")
    source = [Path(__file__), *sorted((ROOT / "src").glob("*.py")),
              *sorted((ROOT / "configs").glob("*.json")), *sorted((ROOT / "data/ieee123").glob("*"))]
    manifest = dict(action=action, data_sha256=data.sha, dates=data.days, config=cfg,
                    settings_sha256=settings_digest(cfg),
                    sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in source if p.is_file()})
    if action != "train":
        if model is None:
            raise ValueError("A frozen checkpoint is required")
        manifest["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
        manifest["model_origin"] = check_origin(model, manifest)
    save(out / "manifest.json", manifest)
    workers = [QCMDPSingleMGTrainer(data.env(i), params) for i in ids]
    if action == "train":
        if solo:
            result = single(workers[0], out)
        else:
            val = [data.env(i, cfg["validation_day"]) for i in ids]
            evaluator = QCMDPSingleMGTrainer(val[0], params)
            result = federate(workers, evaluator, val, cfg, out)
        manifest["final_model_sha256"] = hashlib.sha256((out / "model.pt").read_bytes()).hexdigest()
        save(out / "manifest.json", manifest)
    else:
        trainer = workers[0]
        trainer.load_state_dict_bundle(torch.load(model, map_location=params.device, weights_only=True))
        if action == "fit":
            if solo or cfg["system"] != 33 or not fit_seeds:
                raise ValueError("Use an IEEE 33 ring and five fit seeds")
            from src.critic_fit import fit
            test_days = data.days["test"]
            dates = [test_days[i] for i in np.linspace(0, len(test_days) - 1, 8).round().astype(int)]
            result = fit(data.env, trainer, data.days["train"], dates, fit_seeds, out)
        else:
            scenarios = SCENARIOS if (action == "test" or cfg.get("validation_scenarios", False)) and cfg["system"] == 33 and not solo else ["nominal"]
            result = {}
            for scenario in scenarios:
                rows = []
                for day in data.days[action]:
                    dest = out / f"{scenario}-{day}.csv.gz" if export and day == data.days[action][0] else None
                    metrics = evaluate(trainer, [data.env(i,day,scenario) for i in ids], dest)
                    rows.append(metrics)
                    append(out / "daily.csv", dict(date=day, scenario=scenario, **metrics))
                    print(day, scenario, metrics["return_mean"], flush=True)
                result[scenario] = summarize_days(rows)
    save(out / "result.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/Environment_data_2018.csv")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--action", choices=["train","validation","test","fit"], default="train")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--fit-seeds", type=int, nargs=5)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    try:
        cfg = load_settings(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    run(cfg, args.data, args.output, args.action, args.model, args.fit_seeds, args.export)


if __name__ == "__main__":
    main()
