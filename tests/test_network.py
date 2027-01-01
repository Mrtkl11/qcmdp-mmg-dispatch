"""Physical regression checks with externally supplied inputs."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from src.ieee33_mmg_env import DEFAULT_DEVICE_MAP, DEFAULT_PARTITIONS, IEEE33SingleMGEnv, validate_mapping
from src.ieee123_mmg_env import GROUPS, IEEE123SingleMGEnv, ROOT
from src.joint import joint_reset, joint_step


@pytest.fixture
def config(qcmdp_config):
    values = qcmdp_config["environment"]
    return dict(values, nrows=192, whole_days_only=True, random_episode_start=True)


def test_ieee33_sites_and_partitions():
    validate_mapping(DEFAULT_PARTITIONS, DEFAULT_DEVICE_MAP)
    assert DEFAULT_PARTITIONS == {
        "MG1": [1, 2, 3, 4, 5, 6, 23, 24, 25],
        "MG2": list(range(7, 13)), "MG3": list(range(13, 19)),
        "MG4": list(range(19, 23)), "MG5": list(range(26, 34)),
    }
    assert DEFAULT_DEVICE_MAP["MG1"]["wind_bus"] == [6, 24]
    assert DEFAULT_DEVICE_MAP["MG1"]["bess_bus"] == [3, 25]
    assert DEFAULT_DEVICE_MAP["MG2"]["wind_bus"] == [8, 11]
    assert DEFAULT_DEVICE_MAP["MG4"]["wind_bus"] == [20]
    assert DEFAULT_DEVICE_MAP["MG4"]["bess_bus"] == [21]


def test_unbalanced_groups():
    groups = json.loads(GROUPS.read_text(encoding="utf-8"))
    parts = groups["partitions"]
    assert sorted(sum(parts.values(), [])) == list(range(1, 133))
    assert [len(parts[f"MG{i}"]) for i in range(1, 6)] == [27, 27, 26, 26, 26]
    for zone, devices in groups["device_map"].items():
        assert set(devices.values()) <= set(parts[zone])
    feeder = (ROOT / "data/ieee123/IEEE123Loads.DSS").read_text(encoding="utf-8-sig")
    loads = re.findall(r"(?im)^new\s+load\.[^\n]*?\bkw=([\d.]+)\s+kvar=([\d.]+)", feeder)
    assert len(loads) == 91
    assert np.allclose(np.asarray(loads, dtype=float).sum(axis=0), [3490, 1920])


@pytest.fixture
def series(qcmdp_data):
    return pd.read_csv(qcmdp_data, nrows=192)


def test_ieee33_benchmark(config, series):
    env = IEEE33SingleMGEnv(series, config, 1)
    assert env.bus_p_base.sum() == 3715
    assert env.bus_q_base.sum() == 2300
    pf = env._run_power_flow(env.bus_p_base / 1000, env.bus_q_base / 1000)
    assert np.argmin(pf["bus_voltage_pu"]) + 1 == 18
    assert pf["v_min_pu"] == pytest.approx(0.91309, abs=1e-5)
    assert pf["total_loss_kw"] == pytest.approx(202.677, abs=0.01)
    assert env.observation_space.shape == (75,)
    assert len(env.branch_order) == 32


@pytest.mark.parametrize("cls", [IEEE33SingleMGEnv, IEEE123SingleMGEnv])
def test_common_dispatch_and_cost_accounting(cls, config, series):
    if cls is IEEE123SingleMGEnv:
        pytest.importorskip("opendssdirect")
    envs = [cls(series, config, i) for i in range(1, 6)]
    joint_reset(envs)
    assert len({e.current_step for e in envs}) == 1
    records = joint_step(envs, np.zeros((5, 3)))
    for env, (obs, reward, _, info) in zip(envs, records):
        assert env.last_pf is envs[0].last_pf
        assert np.isfinite(obs).all()
        r = env.operation_history[-1]
        assert abs(r["power_balance_error"]) < 1.01e-6
        assert r["background_load_shedding_kw"] == 0
        assert r["economic_cost"] == pytest.approx(
            r["operating_cost"] + r["recourse_cost"] + r["shaping_cost"]
        )
        assert reward == pytest.approx(np.clip(
            env.reward_offset - env.reward_scale * r["economic_cost"], env.reward_min, env.reward_max
        ))
        assert info["constraint_cost"] == pytest.approx(r["voltage_penalty"] + r["line_penalty"])
        assert r["line_overloads"] == sum(x > 1.0 for x in r["line_loading_pu"].values())
        assert r["branch_capacity_excess_kw"] == pytest.approx(
            sum(max(0, x - env.line_safety_margin) for x in r["line_loading_pu"].values())
            * 1000 * env.branch_capacity_mva
        )
        if cls is IEEE33SingleMGEnv:
            assert abs(r["boundary_minus_schedule_kw"]) < 0.001
            assert r["voltage_samples"] == 33
        else:
            assert obs.shape == env.observation_space.shape == (20,)
            assert env.observation_space.contains(obs)
            np.testing.assert_allclose(obs[17:], env.prev_action[[1, 0, 2]])
            assert r["voltage_samples"] == 278
            assert r["line_samples"] == 126
            assert env.bus_names[env.slack_bus - 1] == "150"
            assert np.isclose(env.bus_p_base.sum(), 3490)
            assert np.isclose(env.bus_q_base.sum(), 1920)
            assert env.dss.Solution.Converged()


def test_mixed_scenarios_are_rejected(config, series):
    envs = [IEEE33SingleMGEnv(series, config, i) for i in range(1, 6)]
    joint_reset(envs)
    envs[-1].data["household_power"] *= 1.2
    with pytest.raises(ValueError, match="scenario"):
        joint_step(envs, np.zeros((5, 3)))


def test_daily_dispatch_boundaries(config, series):
    envs = [IEEE33SingleMGEnv(series, dict(config, random_episode_start=False), i)
            for i in range(1, 6)]
    joint_reset(envs)
    for t in range(96):
        requests = np.full((5, 3), (-1.0) ** t)
        result = joint_step(envs, requests)
        for env, (_, _, done, _) in zip(envs, result):
            assert bool(done) == (t == 95)
            row = env.operation_history[-1]
            assert env.battery_soc_min <= row["battery_soc"] <= env.battery_soc_max
            assert abs(row["grid_power"]) <= env.line_capacity_grid
            assert abs(row["boundary_minus_schedule_kw"]) < 0.001
            assert abs(row["power_balance_error"]) <= 1.01e-6
            assert row["load_shedding"] * row["curtailment"] == 0
