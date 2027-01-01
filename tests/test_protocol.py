import math

import numpy as np
import torch

from src.series import Series, calendar
from src.protocol import active_clients, sequential_mix
from src.ring import ring_mean


def test_digest_ignores_inactive_mixer():
    from train import settings_digest
    cfg = dict(system=33, mode="ring", training={}, environment={}, validation_day="2018-10-01",
               federated=dict(rounds=2, local_updates=1, outage=False, inter_round_momentum=.1))
    original = settings_digest(cfg)
    cfg["federated"]["mix_alpha"] = .5
    assert settings_digest(cfg) == original
    cfg["federated"]["outage"] = True
    assert settings_digest(cfg) != original


def test_frozen_config_check(tmp_path):
    import pytest
    import json
    from train import settings_digest, check_origin
    cfg = dict(system=33, mode="single", mg_id=1, training={"seed": 12}, environment={},
               validation_day="2018-10-01")
    origin = dict(action="train", data_sha256="a", config=cfg)
    (tmp_path/"manifest.json").write_text(json.dumps(origin),encoding="utf8")
    check = dict(data_sha256="a", settings_sha256=settings_digest(cfg))
    assert check_origin(tmp_path/"model.pt",check) == "unverified_weights"
    origin["final_model_sha256"] = "declared"
    (tmp_path/"manifest.json").write_text(json.dumps(origin),encoding="utf8")
    with pytest.raises(ValueError,match="checksum"):
        check_origin(tmp_path/"model.pt",dict(check,model_sha256="different"))
    check["model_sha256"] = "declared"
    assert check_origin(tmp_path/"model.pt",check) == "verified"
    assert check_origin(tmp_path/"round01.pt",check) == "unverified_weights"
    with pytest.raises(ValueError,match="training manifest"):
        check_origin(tmp_path/"model.pt",dict(check,data_sha256="b"))


def test_dual_trace_floor_and_units():
    import pytest
    from types import SimpleNamespace
    from src.protocol import dual_record
    cfg = SimpleNamespace(cost_limit=100,lambda_lr=.01)
    row = SimpleNamespace(horizon_cost=50,lambda_value=0.)
    assert dual_record(.2,row,cfg)["lambda_change"] == -.2
    row.horizon_cost = 150
    with pytest.raises(ValueError,match="unscaled"):
        dual_record(.2,row,cfg)


def test_shared_state_guard():
    import pytest
    from src.protocol import check_aggregation
    state = dict(lagrange_multiplier=.2,reward_critic={"q_weights":torch.ones(3)},
                 safety_critic={"q_weights":torch.zeros(3)})
    check_aggregation(state,.2)
    with pytest.raises(ValueError,match="multiplier"):
        check_aggregation(state,.3)
    state["reward_critic"]["q_weights"][1] = float("nan")
    with pytest.raises(ValueError,match="angles"):
        check_aggregation(state,.2)


def test_untracked_weights_are_labelled(tmp_path):
    from train import check_origin
    assert check_origin(tmp_path/"model.pt",{}) == "untracked"


def test_calendar(qcmdp_data):
    days = calendar()
    assert [len(v) for v in days.values()] == [273,31,60]
    assert days["train"][-1] == "2018-09-30"
    assert days["validation"][0] == "2018-10-01"
    assert days["test"][0] == "2018-11-01"
    assert days["test"][-1] == "2018-12-30"
    data = Series(qcmdp_data, 33, {})
    assert data.train.shape == (273*96,4) and data.data.shape == (365*96,4)
    assert len(set(sum(days.values(),[]))) == 364


def test_scenarios(monkeypatch, qcmdp_data):
    import src.ieee33_mmg_env as net
    monkeypatch.setattr(net,"IEEE33SingleMGEnv",lambda df,*args:df)
    data = Series(qcmdp_data, 33, {})
    day = data.days["validation"][0]
    nominal = data.env(1,day).copy()
    for key, factors in [("load120",[1.2,1.,1.,1.]),("renew120",[1.,1.2,1.2,1.])]:
        frame = data.env(1,day,key)
        for col,ratio in zip(["household_power","solar_power","wind_power","EUR/kWh"],factors):
            np.testing.assert_allclose(frame[col],nominal[col]*ratio)
    assert data.env(1,day).equals(nominal)


def test_outage_rounds():
    for r in range(1,51):
        expected = (1,2,4,5) if 21<=r<=40 else (1,2,3,4,5)
        assert active_clients(r,True)==expected
        assert len(active_clients(r,False))==5


def test_last_synchronized_policy(monkeypatch):
    from src import protocol
    workers = [dict() for _ in range(5)]
    monkeypatch.setattr(protocol, "receive", lambda worker, bundle: worker.update(bundle))
    for r in range(20, 41):
        protocol.synchronize(workers, active_clients(r, True), dict(version=r))
        assert workers[2]["version"] == 20
        assert all(workers[i]["version"] == r for i in (0,1,3,4))
    protocol.synchronize(workers, (3,), dict(version=40))
    assert all(w["version"] == 40 for w in workers)


def test_averaging():
    a = {"actor": torch.tensor([1.]), "critic":{"q_weights":torch.tensor([math.pi-.1])}, "lagrange_multiplier":.2}
    b = {"actor": torch.tensor([3.]), "critic":{"q_weights":torch.tensor([.1-math.pi])}, "lagrange_multiplier":.6}
    for avg in [ring_mean([a,b],a,0.),sequential_mix(a,b,.5)]:
        assert torch.allclose(avg["actor"],torch.tensor([2.]))
        assert abs(abs(avg["critic"]["q_weights"].item())-math.pi)<1e-5
        assert np.isclose(avg["lagrange_multiplier"],.4)
    assert torch.allclose(ring_mean([a,b],a,.2)["actor"],torch.tensor([1.8]))
