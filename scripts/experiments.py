"""Run comparison, outage and sensitivity experiments with local inputs."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("a2c", "ppo", "qppo", "sac", "constrained_ppo")


def validate_pair(bypass, pause):
    for cfg, expected in ((bypass, True), (pause, False)):
        fed = cfg.get("federated", {})
        if (cfg["system"] != 33 or cfg["mode"] != "ring"
                or fed.get("outage") is not True
                or fed.get("topology_reconfiguration") is not expected):
            raise ValueError("Use IEEE 33 ring outage configurations with explicit "
                             "topology_reconfiguration true, then false")
    if dict(bypass, federated=dict(bypass["federated"], topology_reconfiguration=False)) != pause:
        raise ValueError("Only topology_reconfiguration may differ in this comparison")
    if bypass["federated"]["rounds"] < 21:
        raise ValueError("The configured run ends before the outage starts")


def plan(args):
    if args.task == "ablation":
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from train import load_settings

        validate_pair(load_settings(args.bypass), load_settings(args.pause))
        return [("bypass", args.bypass, None), ("pause", args.pause, None)]
    if args.task == "sensitivity":
        return [(f"run_{i:03d}", path, None) for i, path in enumerate(args.configs, 1)]
    jobs = [("qcmdp", args.config, None)]
    jobs.extend((method, args.config, method) for method in METHODS)
    return jobs


def file_arg(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"File not found: {path}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=file_arg, required=True)
    common.add_argument("--output", type=Path, required=True)
    main_run = sub.add_parser("main", parents=[common])
    main_run.add_argument("--config", type=file_arg, required=True)
    main_run.add_argument("--baselines", type=file_arg, required=True)
    ablation = sub.add_parser("ablation", parents=[common])
    ablation.add_argument("--bypass", type=file_arg, required=True)
    ablation.add_argument("--pause", type=file_arg, required=True)
    sensitivity = sub.add_parser("sensitivity", parents=[common])
    sensitivity.add_argument("--configs", type=file_arg, required=True, nargs="+")
    args = parser.parse_args(argv)
    out = args.output.expanduser().resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Expected an empty output directory: {out}")
    try:
        jobs = plan(args)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    for name, config, algorithm in jobs:
        entry = ["train.py"] if algorithm is None else [
            "-m", "baselines.runner", "--algorithm", algorithm, "--baselines", args.baselines
        ]
        print(f"Starting {name} with {config.name}", flush=True)
        subprocess.run([sys.executable, *entry, "--config", config, "--data", args.data,
                        "--output", out / name], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
