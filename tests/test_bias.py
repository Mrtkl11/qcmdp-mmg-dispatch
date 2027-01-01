from types import SimpleNamespace

import pytest
import torch

from src.qcmdp_single_mg_training import QCMDPSingleMGTrainer


def test_diesel_initialization_and_restore(qcmdp_training):
    env = SimpleNamespace(observation_space=SimpleNamespace(shape=(75,)),
                          action_space=SimpleNamespace(shape=(3,)))

    def build(bias):
        torch.manual_seed(0)
        return QCMDPSingleMGTrainer(env, dict(qcmdp_training, diesel_mu_bias=bias))

    a, b = build(None), build(-1.0)
    for k, original in a.actor.state_dict().items():
        expected = original.clone()
        if k == "mu_layer.bias":
            expected[0] = -1.0
        assert torch.equal(b.actor.state_dict()[k], expected)
    b.load_state_dict_bundle(a.state_dict_bundle())
    assert torch.equal(a.actor.mu_layer.bias, b.actor.mu_layer.bias)
    with pytest.raises(ValueError):
        build(float("nan"))
