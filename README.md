# Q-CMDP for Safe Multi-Microgrid Dispatch

[中文说明](README.zh-CN.md)

This anonymous code supplement implements constrained reinforcement learning for multi-microgrid dispatch on the IEEE 33-bus and IEEE 123-bus distribution systems. The main entry point is [train.py](train.py).

## Method

A classical Gaussian policy requests diesel generation, battery power and grid exchange. Two variational quantum circuits estimate the reward and safety cost separately. The policy uses both estimates in a primal-dual update. The environment applies device and energy constraints, settles the power balance and computes network violations from the resulting power flow.

| System | Network model | Ring training |
| --- | --- | --- |
| IEEE 33 | Radial power flow with optional inverter Volt-VAR control | Microgrids collect joint trajectories. Active clients aggregate ordinary weights by arithmetic mean and circuit angles by circular mean, then apply inter-round momentum. |
| IEEE 123 | Unbalanced OpenDSS feeder with phase-voltage measurements | Each client updates the incoming model locally and mixes the two models before passing the result to the next client. |

Both systems support single-microgrid training and joint evaluation of a ring policy. A client outage in the IEEE 33 ring pauses that client's local updates and model exchange while keeping the microgrid in dispatch.

## Installation

Use Python 3.10 or later. Run commands from the repository root in an isolated environment.

```bash
python -m pip install -r requirements.txt
python train.py --help
```

Alternatively, create the environment with `conda env create -f environment.yml` and activate it with `conda activate qcmdp-mmg`. The IEEE 123 environment uses OpenDSSDirect.py.

## Inputs

1. Copy [configs/config.template.json](configs/config.template.json) outside the repository or into the ignored `local/` directory. Keep the original template in place because the loader reads its field names.
2. Complete the sections needed by your system and training mode. A blank template cannot start training. See the [configuration guide](experiments/README.md) for required fields.
3. Prepare a CSV with `time`, `household_power`, `solar_power`, `wind_power` and `EUR/kWh`. The [data guide](data/README.md) describes the calendar and units. The IEEE network files specify the physical model. Supply the time series separately.

## Training and evaluation

Replace the uppercase path placeholders. Give each command a separate empty or new output directory. Use the same input CSV and configuration throughout.

```bash
python train.py --config CONFIG_JSON --data INPUT_CSV --output TRAIN_DIR
python train.py --action validation --config CONFIG_JSON --data INPUT_CSV --model TRAIN_DIR/model.pt --output VALIDATION_DIR
python train.py --action test --config CONFIG_JSON --data INPUT_CSV --model TRAIN_DIR/model.pt --output TEST_DIR
```

Keep the training manifest beside the checkpoint so the evaluator can check its origin. Add `--export` to validation or testing to save the first evaluation day of each scenario locally. IEEE 33 ring testing evaluates the nominal, increased-demand and increased-renewables scenarios.

The IEEE 33 ring also supports fixed-policy critic fitting through `--action fit`. The [timing module](src/scaling.py) estimates communication time. The [replay module](src/replay.py) measures communication over TLS using a compatible checkpoint. Use each module's `--help` for its inputs.

## Repository layout

| Path | Purpose |
| --- | --- |
| [src/](src/) | Network environments, actor, quantum critics, dispatch, federation and evaluation |
| [configs/](configs/) | Blank experiment templates and fixed IEEE network mappings |
| [data/](data/) | Input specification and IEEE 123 feeder definition |
| [experiments/](experiments/) | Configuration and command reference |
| [tests/](tests/) | Unit tests and checks that use external inputs |
| [results/](results/) | Empty directory reserved for local output |
| [baselines/](baselines/) | A2C, PPO, QPPO, SAC and constrained PPO training and evaluation |
| [scripts/](scripts/) | Method comparisons, outage ablations and sensitivity studies |
| [hardware/](hardware/) | Circuit export and hardware measurement summaries |

## Baselines and hardware evaluation

Q-CMDP and the comparison methods share the main configuration, time series and network environment. Supply the [baseline configuration](configs/baselines.template.json) for algorithm-specific settings. Replace `ALGORITHM` with `a2c`, `ppo`, `qppo`, `sac` or `constrained_ppo`.

```bash
python -m baselines.runner --algorithm ALGORITHM --config CONFIG_JSON --baselines BASELINES_JSON --data INPUT_CSV --output BASELINE_DIR
```

Use the [experiment scripts](experiments/README.md) to run several methods together. The [hardware tools](hardware/README.md) read both quantum critics from the Q-CMDP checkpoint `model.pt` and check the accompanying `manifest.json`. Circuit export and measurement summaries run locally.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs
```

Tests that require external files report a skip when those inputs are missing. See the [test input guide](experiments/README.md) to enable them.

## Review and license

Author information is withheld for double-blind review. The code is distributed under the [MIT License](LICENSE). Third-party models and time series remain subject to their respective terms.
