"""IEEE 33 optional inverter sensitivity checks."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.series import Series
from src.joint import joint_step


@pytest.fixture
def make(qcmdp_config, qcmdp_data):
    cfg = qcmdp_config["environment"].copy()
    cfg.pop("volt_var", None)
    data = Series(qcmdp_data, 33, cfg)

    def factory(mg=1, day="2018-10-16", **kv):
        data.cfg = dict(cfg, **kv)
        return data.env(mg, day)
    return factory


def test_rating_margin_does_not_change_active_power(make):
    base = make(volt_var=dict(enabled=True))
    env = make(volt_var=dict(enabled=True, kva_per_kw=1.1, q_max_pu=1.0))
    a = np.zeros((33, 2))
    vv = env._vv
    rated = base._vv["kva"]
    a[vv["index"], vv["kind"]] = rated
    p, q = env._inverter_limits(a)
    np.testing.assert_allclose(p, rated)
    np.testing.assert_allclose(p*p+q*q, (rated*1.1)**2)
    np.testing.assert_allclose(base._inverter_limits(a)[1], 0.)


def test_reject_underrated_inverter(make):
    with pytest.raises(ValueError, match="kva_per_kw"):
        make(volt_var=dict(enabled=True, kva_per_kw=0.99))


def test_disabled_is_identical(make):
    env = make()
    off = make(volt_var=dict(enabled=False, pv_at_night=True))
    for action in ([0., 0., 0.], [1., 1., 1.], [-1., -1., -1.]):
        obs, *rest = env.step(action)
        other, *other_rest = off.step(action)
        np.testing.assert_array_equal(obs, other)
        assert rest == other_rest
        assert env.operation_history == off.operation_history
        assert "inverters" not in off.last_pf


def test_night_and_curtailed_headroom(make):
    env = make(volt_var=dict(enabled=True, pv_at_night=True))
    zero = np.zeros((33, 2))
    p, q = env.bus_p_base / 1000, env.bus_q_base / 1000
    pf = env._run_power_flow(p, q, inverter_kw=zero)
    off = make(volt_var=dict(enabled=True))._run_power_flow(p, q, inverter_kw=zero)
    assert off["v_min_pu"] == pytest.approx(.91309, abs=.00001)
    assert np.all(off["bus_q_gen_kvar"] == 0)
    assert pf["v_min_pu"] > off["v_min_pu"]
    assert pf["bus_voltage_pu"][0] == 1.
    assert pf["bus_q_gen_kvar"].sum() > 0
    assert all(r["q_kvar"] == 0 for r in pf["inverters"] if r["kind"] == "wind")
    # Full real output consumes all apparent-power capacity.
    rated = zero.copy()
    rated[13, 0] = env.config["pv_capacity"][2]
    at_max = env._run_power_flow(p, q, inverter_kw=rated)
    assert at_max["bus_q_gen_kvar"][13] == 0.
    rated[13, 0] *= .99
    limited = env._run_power_flow(p, q, inverter_kw=rated)
    assert limited["bus_q_gen_kvar"][13] == pytest.approx(
        env.config["pv_capacity"][2] * np.sqrt(1-.99**2))
    high = env._run_power_flow(-p, -q, inverter_kw=zero)
    assert high["bus_q_gen_kvar"].sum() < 0.


def check_equations(env):
    row = env.operation_history[-1]
    base = env.base_mva
    pf = env.last_pf
    p = np.subtract(row["bus_p_load_kw"], row["bus_p_gen_kw"]) / (1000 * base)
    q = np.subtract(row["bus_q_load_kvar"], row["bus_q_gen_kvar"]) / (1000 * base)
    v = np.square(row["bus_voltage_pu"])
    assert v[0] == 1.0
    np.testing.assert_allclose(q * 1000 * base, row["bus_q_net_kvar"], atol=1e-10)
    flows = {k: complex(pf["line_p_flow_mw"][k], pf["line_q_flow_mvar"][k]) / base
             for k in env.branch_order}
    for (i, j), s in flows.items():
        z = complex(env.branch_map[i, j]["r_pu"], env.branch_map[i, j]["x_pu"])
        current2 = abs(s)**2 / v[i-1]
        downstream = sum(flows[j, k] for k in env.children[j])
        assert abs(s - downstream - complex(p[j-1], q[j-1]) - z * current2) < 2e-8
        expected = v[i-1] - 2 * (z.conjugate() * s).real + abs(z)**2 * current2
        assert abs(expected - v[j-1]) < 6 * env.power_flow_tolerance
        assert pf["line_loss_kw"][i, j] == pytest.approx(z.real * current2 * base * 1000)
    assert row["volt_var_residual_pu"] <= env.power_flow_tolerance


@pytest.mark.parametrize("rule", ["requested", "balance", "shortage", "archived"])
def test_joint_day_and_droop(make, rule):
    options = dict(enabled=True, pv_at_night=True, wind_at_zero=True)
    envs = [make(i, volt_var=options, exchange_rule=rule) for i in range(1, 6)]
    for step in range(96):
        actions = np.tile([0., step % 3 - 1., (step + 1) % 3 - 1.], (5, 1))
        proposals = [e.propose(a) for e, a in zip(envs, actions)]
        joint_step(envs, actions)
        check_equations(envs[0])
        for env, proposal in zip(envs, proposals):
            r = env.operation_history[-1]
            assert r["battery_power"] == proposal["battery_power"]
            assert r["diesel_power"] == proposal["diesel_power"]
            assert abs(r["power_balance_error"]) < 1.01e-6
            devices = [d for d in r["inverters"] if d["bus"] in env.buses]
            assert sum(d["p_kw"] for d in devices) == pytest.approx(
                r["pv_power"] + r["wind_power"] - r["curtailment"], abs=1e-8)
            assert r["inverter_q_kvar"] == pytest.approx(sum(d["q_kvar"] for d in devices))
            for d in devices:
                p, q, s = d["p_kw"], d["q_kvar"], d["s_kva"]
                assert np.hypot(p, q) <= s + 1e-8
                v = r["bus_voltage_pu"][d["bus"]-1]
                requested = .44 * s * np.interp(v, [.92, .98, 1.02, 1.08], [1., 0., 0., -1.])
                cap = np.sqrt(max(0, s*s - p*p))
                assert q == pytest.approx(np.clip(requested, -cap, cap))


@pytest.fixture(scope="module")
def transitions():
    path = os.getenv("QCMDP_TEST_TRANSITIONS")
    if not path or not Path(path).is_file():
        pytest.skip("Set QCMDP_TEST_TRANSITIONS to the matching inverter replay JSON file")
    records = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        pytest.fail("Expected an array of inverter transitions with step, soc, actions and environment")
    return records


@pytest.mark.parametrize("local", [True, False])
def test_inverter_limit_pcc_oscillations(make, local, transitions):
    for record in transitions:
        check_transition(make, local, **record)


def check_transition(make, local, step, soc, actions, environment):
    """Each record supplies the environment overrides used to capture that step."""
    envs = [make(i, day=None, **environment) for i in range(1, 6)]
    assert len(soc) == len(actions) == len(envs)
    for env, charge in zip(envs, soc):
        env.reset(start_step=(step // 96) * 96)
        env.current_step = step
        env.battery_soc = charge
    solver = envs[-1] if local else envs[0]
    with patch.object(solver, "_settlement_flow", wraps=solver._settlement_flow) as flow:
        if local:
            solver.step(actions[-1])
        else:
            joint_step(envs, actions)
        limit = solver.power_flow_max_iterations
        assert limit < flow.call_count <= 2 * limit
    check_equations(solver)
    for env in ([solver] if local else envs):
        row = env.operation_history[-1]
        assert abs(row["power_balance_error"]) <= 1e-6
        assert row["load_shedding"] * row["curtailment"] == 0.
    assert 0 < envs[-1].operation_history[-1]["curtailment"] < .1
