import numpy as np
import pytest
from src.series import Series
from src.ieee33_mmg_env import IEEE33SingleMGEnv
from src.joint import joint_reset, joint_step


@pytest.fixture(scope="module")
def series(qcmdp_config, qcmdp_data):
    return Series(qcmdp_data, 33, qcmdp_config["environment"].copy())


@pytest.mark.parametrize("rule", ["requested","shortage","balance","archived"])
def test_settlement(rule, series):
    envs = [series.env(i,"2018-10-16") for i in range(1,6)]
    for env in envs:
        env.config["exchange_rule"] = rule
    joint_reset(envs)
    for i in range(96):
        actions=np.tile([0.,0.,-1.+i%3],(5,1))
        if rule == "archived":
            plans = [e.propose(a) for e, a in zip(envs, actions)]
        joint_step(envs,actions)
        for j, e in enumerate(envs):
            r=e.operation_history[-1]
            assert abs(r["power_balance_error"]) < 1.0001e-6
            assert r["served_load_demand"]>=0 and r["curtailment"]>=0
            if rule == "archived":
                check_archive_settlement(r, plans[j])
            if rule=="requested":
                required = r["load_demand"]-r["pv_power"]-r["wind_power"]-r["diesel_power"]+r["internal_network_loss_kw"]
                assert r["diesel_power"] == pytest.approx(.5*e.diesel_capacity)
                assert r["grid_power"] == pytest.approx(np.clip(actions[0,2]*e.line_capacity_grid,
                    required-r["load_demand"],required+r["pv_power"]+r["wind_power"]),abs=1.1e-6)


def check_archive_settlement(row, plan):
    bounds = plan["bounds"]
    loss = row["internal_network_loss_kw"]
    grid = np.clip(plan["pre_loss_grid"] + loss, bounds["grid_min"], bounds["grid_max"])
    renew = row["pv_power"] + row["wind_power"]
    net = row["load_demand"] - renew - plan["battery_power"] - plan["diesel_power"] + loss
    shed = np.clip(net - grid, 0., row["load_demand"])
    curtail = np.clip(grid - net, 0., renew)
    assert row["diesel_power"] == pytest.approx(plan["diesel_power"])
    assert row["load_shedding"] == pytest.approx(shed, abs=1.1e-6)
    assert row["curtailment"] == pytest.approx(curtail, abs=1.1e-6)
    assert row["grid_power"] == pytest.approx(net - shed + curtail, abs=1.1e-6)
    assert abs(row["power_balance_error"]) <= 1.0001e-6
    assert abs(row["boundary_minus_schedule_kw"]) < 0.001


def test_archived_local_day(series):
    env = series.env(3, "2018-10-16")
    env.config["exchange_rule"] = "archived"
    env.reset()
    for i in range(96):
        action = [0., i % 3 - 1., (i + 1) % 3 - 1.]
        plan = env.propose(action)
        env.step(action)
        check_archive_settlement(env.operation_history[-1], plan)


@pytest.mark.parametrize("net,battery_cmd,diesel,grid", [
    (300., 0., 110., 190.),    # feasible, use diesel request and residual PCC
    (700., 0., 200., 500.),    # feasible only after raising diesel
    (1050., 0., 110., -250.),  # fixed battery makes request infeasible
    (1050., 1., 220., 500.),   # first clip at 900, then discharge 180
    (-750., -1., 0., -500.),   # first clip at -680, then charge 180
    (-750., 0., 110., -250.),  # infeasible surplus retains both requests
])
def test_archived_preallocation(net, battery_cmd, diesel, grid):
    # Isolate the old preallocation with a fixed set of instantaneous device bounds.
    env = object.__new__(IEEE33SingleMGEnv)
    env.config = {"exchange_rule": "archived"}
    env.zone_name, env.num_microgrids, env.battery_action_deadband = "MG1", 1, .05
    env._all_zone_inputs = lambda: ([max(-net, 0.)], [0.], [max(net, 0.)], .12)
    env._build_action_bounds = lambda: dict(diesel_min=0., diesel_max=220.,
                                           battery_min=-180., battery_max=180.,
                                           grid_min=-500., grid_max=500.)
    plan = env.propose([0., battery_cmd, -.5])
    assert plan["diesel_power"] == diesel
    assert plan["pre_loss_grid"] == grid
    assert plan["grid_target"] == -250.
    assert plan["zone_snapshot"]["MG1"]["load_kw"] == max(net, 0.)
    assert plan["zone_snapshot"]["MG1"]["pv_kw"] == max(-net, 0.)
    corrected = min(500., grid + 4.)
    assert env._exchange_limits(plan, 4.) == (corrected, corrected)
