"""Comparison algorithms and the common dispatch protocol."""
import json
import os
from pathlib import Path

import pytest
import torch

from baselines.config import load_options
from baselines.runner import ROOT, TRAINERS
from src.protocol import weights
from src.ring import ring_mean
from src.series import Series


def test_baseline_fields_are_external():
    path = ROOT / "configs/baselines.template.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert set(schema) == set(TRAINERS)
    assert all(value is None for options in schema.values() for value in options.values())
    assert load_options(path, "qppo", {}) == {}
    with pytest.raises(ValueError, match="critic_hidden"):
        load_options(path, "ppo", {})


@pytest.mark.parametrize("algorithm", sorted(TRAINERS))
def test_baseline_exchange(algorithm, qcmdp_training, qcmdp_config, qcmdp_data):
    file = os.getenv("QCMDP_TEST_BASELINES")
    if not file or not Path(file).is_file():
        pytest.skip("Set QCMDP_TEST_BASELINES to the comparison configuration")
    options = load_options(Path(file), algorithm, qcmdp_training)
    data = Series(qcmdp_data, qcmdp_config["system"], qcmdp_config["environment"])
    env = data.env(1, qcmdp_config["validation_day"])
    trainer = TRAINERS[algorithm](env, qcmdp_training, options)
    obs = torch.as_tensor(env.reset(), dtype=torch.float32)[None]
    policy, _ = trainer.actor.act(obs, deterministic=True)
    bundle = weights(trainer)
    updated = ring_mean([bundle, bundle], bundle, 0.0)
    trainer.load_state_dict_bundle(updated)
    restored, _ = trainer.actor.act(obs, deterministic=True)
    torch.testing.assert_close(restored, policy)
    assert torch.isfinite(restored).all()
    if algorithm != "sac":
        assert bool(updated["safety_critic"]) == (algorithm == "constrained_ppo")
        assert ("q_weights" in updated["reward_critic"]) == (algorithm == "qppo")
