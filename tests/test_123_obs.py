"""Section 5.4 observation contract, independent of the optional solver."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.ieee123_mmg_env import IEEE123SingleMGEnv, OBS_HIGH, OBS_LOW


def make_obs(env):
    pf = dict(v_min_pu=0.93, v_max_pu=1.04, avg_voltage_dev_pu=0.02, total_loss_kw=30)
    return IEEE123SingleMGEnv._obs(env, 10, 12, 80, 0, 0, 0.05, 0, pf)


@pytest.fixture
def env():
    return SimpleNamespace(
        current_step=0, end_step=2, data=pd.DataFrame(index=pd.date_range(
            "2018-03-01 06:15", periods=2, freq="15min")),
        time_step=0.25, _zone_inputs=lambda: (20, 9, 30, -0.1),
        pv_capacity=40, wind_capacity=30, diesel_capacity=20, line_capacity_grid=10,
        battery_capacity=50, battery_max_power_ratio=0.4, battery_soc=0.6,
        bus_p_base=np.array([600]), load_demand_scale=1, price_normalization_reference=0.2,
        prev_action=np.array([0.9, -0.4, -0.1]), operation_history=[
            dict(pv_power=10, wind_power=12, curtailment=1, diesel_power=20,
                 battery_power=-8, grid_power=10, served_load_demand=40)])


def test_all_features_in_archived_order(env):
    obs = make_obs(env)
    assert obs.shape == OBS_HIGH.shape == OBS_LOW.shape == (20,)
    assert obs.dtype == np.float32
    np.testing.assert_allclose(obs, [
        .25, .4, .8, .6, -.4, .25, .25, .25, .03,
        .93, 1.04, .2, .05, .5, .3, .3, -.5, -.4, .9, -.1,
    ], rtol=1e-6)
    assert env.current_step == 0


@pytest.mark.parametrize("boundary", ["day", "gap", "episode", "terminal"])
def test_forecast_stays_inside_episode_and_day(env, boundary):
    if boundary == "day":
        env.data.index = pd.date_range("2018-10-31 23:45", periods=2, freq="15min")
    elif boundary == "gap":
        env.data.index = pd.date_range("2018-10-31 10:00", periods=2, freq="30min")
    else:
        env.end_step = 1
        env.current_step = int(boundary == "terminal")
    env._zone_inputs = lambda: pytest.fail("Forecast crossed an episode or day boundary")
    env.operation_history = []
    env.prev_action[:] = 0
    obs = make_obs(env)
    np.testing.assert_array_equal(obs[13:17], obs[[0, 1, 2, 5]])
    assert not obs[[4, 8, 17, 18, 19]].any()
