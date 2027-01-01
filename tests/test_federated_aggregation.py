import pytest
import torch

from src.ring import ring_mean


@pytest.fixture(scope="module")
def momentum(qcmdp_config):
    fed = qcmdp_config.get("federated") or {}
    if fed.get("inter_round_momentum") is None:
        pytest.skip("Set federated.inter_round_momentum in QCMDP_TEST_CONFIG")
    return float(fed["inter_round_momentum"])


def test_qcmdp_aggregation_is_order_invariant(momentum):
    previous = {"q_weights": torch.zeros(2), "weight": torch.zeros(2)}
    first = {
        "q_weights": torch.tensor([3.0, -2.0]),
        "weight": torch.tensor([1.0, 3.0]),
    }
    second = {
        "q_weights": torch.tensor([-3.0, 2.0]),
        "weight": torch.tensor([3.0, 1.0]),
    }
    forward = ring_mean([first, second], previous, momentum)
    reverse = ring_mean([second, first], previous, momentum)
    for key in forward:
        assert torch.allclose(forward[key], reverse[key])


def test_actor_aggregation_is_equal_weight_and_order_invariant(momentum):
    previous = {"actor": {"weight": torch.zeros(1)}}
    first = {"actor": {"weight": torch.tensor([1.0])}}
    second = {"actor": {"weight": torch.tensor([3.0])}}
    forward = ring_mean([first, second], previous, momentum)
    reverse = ring_mean([second, first], previous, momentum)
    mean = torch.stack([first["actor"]["weight"], second["actor"]["weight"]]).mean(0)
    expected = momentum * previous["actor"]["weight"] + (1 - momentum) * mean
    assert torch.allclose(forward["actor"]["weight"], expected)
    assert torch.allclose(forward["actor"]["weight"], reverse["actor"]["weight"])


def test_ring_rejects_incompatible_tensors():
    first = {"actor": {"weight": torch.zeros(1)}}
    second = {"actor": {"weight": torch.zeros(2)}}
    with pytest.raises(ValueError, match="shapes differ"):
        ring_mean([first, second], previous=None, momentum=0)
