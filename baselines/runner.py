"""Train and evaluate comparison algorithms with the common dispatch protocol."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.protocol import checkpoint, weights
from src.series import Series
from train import ROOT, check_origin, load_settings, save, settings_digest
from . import A2CTrainer, ConstrainedPPOTrainer, PPOTrainer, QPPOTrainer, SACTrainer
from .common import train_step
from .config import load_options
from .evaluation import evaluate_days
from .federated import federate


TRAINERS = {
    "a2c": A2CTrainer,
    "ppo": PPOTrainer,
    "qppo": QPPOTrainer,
    "constrained_ppo": ConstrainedPPOTrainer,
    "sac": SACTrainer,
}


def single(worker, out):
    returns = []
    for index in range(1, worker.config.updates + 1):
        rows = train_step([worker], (worker.env.mg_id,), 0, index, out)
        returns.append(rows[0]["episode_return"])
        if index == 1 or index % worker.config.log_interval == 0:
            checkpoint(out, weights(worker))
            print("update", index, "return", returns[-1], flush=True)
    checkpoint(out, weights(worker))
    return dict(updates=len(returns), last100=float(np.mean(returns[-100:])))


def run(algorithm, cfg, options, csv, out, action="train", model=None, export=False):
    seed = cfg["training"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    solo = cfg["mode"] == "single"
    ids = [cfg["mg_id"]] if solo else list(range(1, 6))
    data = Series(csv, cfg["system"], cfg["environment"])
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty output directory: {out}")
    source = [ROOT / "train.py"]
    for folder, pattern in (("src", "*.py"), ("baselines", "*.py"),
                            ("configs", "*.json"), ("data/ieee123", "*")):
        source.extend(sorted((ROOT / folder).glob(pattern)))
    manifest = dict(
        action=action, algorithm=algorithm, baseline_options=options, config=cfg,
        data_sha256=data.sha, dates=data.days, settings_sha256=settings_digest(cfg),
        sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source if p.is_file()},
    )
    if action != "train":
        if model is None:
            raise ValueError("Supply --model for evaluation")
        manifest["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
        manifest["model_origin"] = check_origin(model, manifest)
        if manifest["model_origin"] != "untracked":
            origin = json.loads((model.parent / "manifest.json").read_text(encoding="utf-8"))
            if origin.get("algorithm") != algorithm or origin.get("baseline_options") != options:
                raise ValueError("Baseline or algorithm settings differ from the training manifest")
    save(out / "manifest.json", manifest)
    create = TRAINERS[algorithm]
    if action == "train":
        workers = [create(data.env(i), cfg["training"], options) for i in ids]
        if solo:
            result = single(workers[0], out)
        else:
            validation = [data.env(i, cfg["validation_day"]) for i in ids]
            result = federate(workers, validation, cfg, out)
        manifest["final_model_sha256"] = hashlib.sha256((out / "model.pt").read_bytes()).hexdigest()
        save(out / "manifest.json", manifest)
    else:
        worker = create(data.env(ids[0]), cfg["training"], options)
        worker.load_state_dict_bundle(torch.load(model, map_location=worker.device, weights_only=True))
        result = evaluate_days(worker, data, ids, cfg, action, out, export)
    save(out / "result.json", result)
    return result


def main(default_algorithm=None, ring_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    if default_algorithm is None:
        parser.add_argument("--algorithm", choices=sorted(TRAINERS), required=True)
    else:
        parser.set_defaults(algorithm=default_algorithm)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--baselines", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/Environment_data_2018.csv")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--action", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if (args.action == "train") != (args.model is None):
        parser.error("Supply --model only for validation and test")
    try:
        cfg = load_settings(args.config)
        options = load_options(args.baselines, args.algorithm, cfg["training"])
        if ring_only and cfg["mode"] != "ring":
            raise ValueError("baselines.federated expects a ring configuration")
        torch.set_num_threads(1)
        run(args.algorithm, cfg, options, args.data, args.output, args.action, args.model, args.export)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
