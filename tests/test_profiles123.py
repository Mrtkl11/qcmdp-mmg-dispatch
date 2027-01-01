"""IEEE 123-bus allocation checks with independent scalar reference values."""

import math

import numpy as np
import pandas as pd
import pytest

from src.ieee123_mmg_env import IEEE123SingleMGEnv
from src.series import Series


def profile_env():
    env = object.__new__(IEEE123SingleMGEnv)
    env.profile_mode = "daily"
    env.current_step = 0
    env.zone_load_weights = np.array([.15, .13, .2, .22, .3])
    env.zone_pv_weights = np.array([.18, .2, .24, .16, .22])
    env.zone_wind_weights = np.array([.1, .15, .3, .2, .25])
    env.load_demand_scale = 1.2
    env.config = dict(pv_capacity=[500.] * 5, wind_capacity=[400.] * 5)
    env.data = pd.DataFrame(
        {"household_power": 2., "solar_power": 1.1, "wind_power": .9, "EUR/kWh": -.03},
        index=pd.date_range("2018-10-16 11:15", periods=97, freq="15min"),
    )
    return env


def test_daily_reference_and_midnight_wrap():
    env = profile_env()
    phases = (0., .2, .45, .65, .85)
    for step in range(97):
        env.current_step = step
        pv, wind, load, price = env._all_zone_inputs()
        angles = [math.tau * ((45 + step) % 96 / 96. + p) for p in phases]
        for observed, base, total, factor in (
            (pv, env.zone_pv_weights, 1100., lambda a: 1 + .12 * math.cos(a)),
            (wind, env.zone_wind_weights, 900., lambda a: 1 + .15 * math.sin(a + math.tau * .1)),
            (load, env.zone_load_weights, 2400., lambda a: 1 + .08 * math.sin(a)),
        ):
            weights = [w * factor(a) for w, a in zip(base, angles)]
            np.testing.assert_allclose(observed, [total*w / sum(weights) for w in weights])
            assert sum(observed) == pytest.approx(total)
        assert price == -.03


def test_daily_caps_after_allocation():
    env = profile_env()
    pv, wind, load, price = env._all_zone_inputs()
    env.config["pv_capacity"][0] = 12.
    env.config["wind_capacity"][3] = 4.
    pv[0], wind[3] = 12., 4.
    observed = env._all_zone_inputs()
    np.testing.assert_allclose(observed[:3], (pv, wind, load))
    assert observed[3] == price


def test_invalid_mode():
    with pytest.raises(ValueError, match="profile_mode"):
        IEEE123SingleMGEnv(None, {"profile_mode": "unsupported"}, 1)


def test_default_static_and_daily_forecast(qcmdp_config, qcmdp_data):
    pytest.importorskip("opendssdirect")
    cfg = qcmdp_config["environment"].copy()
    cfg.pop("profile_mode", None)
    series = Series(qcmdp_data, 123, cfg)
    default = series.env(1, "2018-10-16")
    assert default.profile_mode == "static"
    cfg["profile_mode"] = "static"
    static = series.env(1, "2018-10-16")
    cfg["profile_mode"] = "daily"
    daily = series.env(1, "2018-10-16")
    np.testing.assert_array_equal(default._all_zone_inputs()[:3], static._all_zone_inputs()[:3])
    assert not np.allclose(default._all_zone_inputs()[2], daily._all_zone_inputs()[2])
    obs = daily.reset()
    assert daily.current_step == 0
    daily.current_step = 1
    pv, wind, load, price = daily._zone_inputs()
    scale = daily.pv_capacity + daily.wind_capacity + daily.diesel_capacity + daily.line_capacity_grid
    expected = [pv / daily.pv_capacity, wind / daily.wind_capacity, load / scale,
                price / daily.price_normalization_reference]
    np.testing.assert_allclose(obs[13:17], np.clip(expected, [0, 0, 0, -1], [1, 1, 2, 1]))
