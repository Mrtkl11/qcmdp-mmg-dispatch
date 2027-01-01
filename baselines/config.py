"""Load algorithm-specific fields alongside the shared experiment."""
import json
import math
from pathlib import Path


def load_options(path: Path, algorithm: str, training: dict) -> dict:
    schema = Path(__file__).resolve().parents[1] / "configs/baselines.template.json"
    fields = json.loads(schema.read_text(encoding="utf-8"))[algorithm]
    source = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(source, dict) or not isinstance(source.get(algorithm), dict):
        raise ValueError(f"Provide a JSON object for {algorithm} in --baselines")
    options = source[algorithm]
    missing = [key for key in fields if options.get(key) is None]
    extra = options.keys() - fields.keys()
    if missing or extra:
        raise ValueError(f"Invalid {algorithm} settings. Missing {missing}, unknown {sorted(extra)}")
    if "critic_hidden" in options:
        widths = options["critic_hidden"]
        if not isinstance(widths, list) or not widths or any(
            type(width) is not int or width <= 0 for width in widths
        ):
            raise ValueError("critic_hidden must be a list of positive integers")
    if algorithm == "sac":
        for key in ("buffer_size", "start_steps", "update_after", "update_epochs"):
            if type(options[key]) is not int or options[key] < 0:
                raise ValueError(f"Expected a non-negative integer for {key}")
        if options["buffer_size"] < max(training["batch_size"], options["update_after"]):
            raise ValueError("buffer_size must cover batch_size and update_after")
        if not options["update_epochs"]:
            raise ValueError("update_epochs must be positive")
        for key in ("tau", "log_alpha_init", "alpha_lr", "target_entropy"):
            if type(options[key]) not in (int, float) or not math.isfinite(options[key]):
                raise ValueError(f"Expected finite {key}")
        if not 0 < options["tau"] <= 1 or options["alpha_lr"] <= 0:
            raise ValueError("Expected tau in (0, 1] and a positive alpha_lr")
    return options
