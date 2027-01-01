"""Evaluate baseline policies on the common dates and dispatch scenarios."""
from src.metrics import summarize_days
from src.protocol import append, evaluate
from src.series import SCENARIOS


def evaluate_days(worker, data, ids, cfg, action, out, export):
    stress = (
        cfg["system"] == 33 and cfg["mode"] == "ring"
        and (action == "test" or cfg.get("validation_scenarios", False))
    )
    results = {}
    for scenario in SCENARIOS if stress else ["nominal"]:
        rows = []
        for index, day in enumerate(data.days[action]):
            path = out / f"{scenario}-{day}.csv.gz" if export and index == 0 else None
            envs = [data.env(mg, day, scenario) for mg in ids]
            metrics = evaluate(worker, envs, path)
            append(out / "daily.csv", dict(date=day, scenario=scenario, **metrics))
            rows.append(metrics)
        results[scenario] = summarize_days(rows)
    return results
