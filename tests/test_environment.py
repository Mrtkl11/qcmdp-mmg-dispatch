import numpy as np
import pytest

from src.series import Series


@pytest.fixture(scope="module")
def series(qcmdp_config, qcmdp_data):
    return Series(qcmdp_data, 33, qcmdp_config["environment"])


@pytest.mark.parametrize("mg_id", range(1, 6))
def test_microgrid_spaces_and_cost_interface(series, qcmdp_config, mg_id):
    environment = series.env(mg_id, qcmdp_config["validation_day"])
    observation = environment.reset()
    next_observation, reward, done, info = environment.step(
        np.zeros(3, dtype=np.float32)
    )
    assert observation.shape == next_observation.shape == (75,)
    assert environment.action_space.shape == (3,)
    assert np.isfinite(observation).all()
    assert np.isfinite(next_observation).all()
    assert np.isfinite(reward)
    assert isinstance(done, bool)
    assert info["mg"] == f"MG{mg_id}"
    assert np.isfinite(info["constraint_cost"]) and info["constraint_cost"] >= 0
    assert np.isfinite(info["economic_cost"])
    row = environment.operation_history[-1]
    assert info["constraint_cost"] == row["constraint_cost"]
    assert info["economic_cost"] == row["economic_cost"]


def test_action_order_is_diesel_battery_grid(series, qcmdp_config):
    environment = series.env(1, qcmdp_config["validation_day"])
    bounds = environment._build_action_bounds()
    action = np.array([1.0, -1.0, 0.0], dtype=np.float32)
    target = environment._raw_action_to_target_physical(action, bounds)
    assert target[0] == bounds["diesel_max"]
    # Requests use a symmetric scale before the SOC-dependent limits apply.
    assert target[1] == -max(abs(bounds["battery_min"]), abs(bounds["battery_max"]))
    assert target[2] == 0.0
    proposal = environment.propose(action)
    assert proposal["battery_power"] == bounds["battery_min"]
