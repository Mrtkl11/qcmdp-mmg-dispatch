# Contributing

Use the shared environments and evaluation routines in `src/` for all methods. Document changes to the dispatch interface, power flow, cost definitions and aggregation rules.

Run `python -m pytest -q -rs` and review any skipped checks. See [external inputs](experiments/README.md). When reporting an issue, include dependency versions, a command with path placeholders and a minimal error trace.

Keep published experiment templates blank. Exclude private configurations, sample and source time series, replay records, credentials, generated models, logs, measurements and results from commits.
