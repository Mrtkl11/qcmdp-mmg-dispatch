import json
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import torch

from src.critic_fit import discounted_returns, fit, rolling_folds
from src.qcmdp_model_pennylane import GaussianActor, QuantumCriticConfig, VQCCritic


def test_discounted_returns_and_training_only_folds():
    np.testing.assert_allclose(discounted_returns([1, 2, 4], .5), [3, 4, 4])
    days = pd.date_range("2018-01-01", periods=273).strftime("%Y-%m-%d").tolist()
    folds = rolling_folds(days, ["2018-11-01"])
    assert [len(prefix) for prefix, _ in folds] == [68, 136, 204]
    for prefix, held in folds:
        assert held in days and max(prefix) < held
    with pytest.raises(ValueError):
        rolling_folds(days, days[-1:])


@pytest.fixture
def fit_dir():
    # Inherit Windows directory permissions when the test runner uses a sandbox.
    path = Path(gettempdir()) / ("critic-fit-" + uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        for output in path.iterdir():
            output.unlink()
        path.rmdir()


def test_fixed_actor_five_fits_and_peak_valley(fit_dir, monkeypatch):
    tmp_path = fit_dir
    qcfg = QuantumCriticConfig(2, 1, 4, .1, None)
    agent = SimpleNamespace(
        device="cpu", actor=GaussianActor(3, 1, [4], -1., -3., 1.),
        reward_critic=VQCCritic(3, 1, qcfg), safety_critic=VQCCritic(3, 1, qcfg),
        config=SimpleNamespace(cost_scale=.01, gamma=.5, batch_size=512, epochs=1,
                               critic_lr=.001, max_grad_norm=.5),
    )
    days = ["2018-01-01", "2018-01-02"]
    tests = [f"2018-11-{i:02d}" for i in range(1, 9)]
    visited = []

    def make_env(mg, day):
        if day in tests:
            assert (tmp_path / "fit_protocol.json").is_file()
            assert len(list(tmp_path.glob("critics_*.pt"))) == 5
        visited.append((day, mg))
        return SimpleNamespace(mg_id=mg)

    def dispatch(trainer, envs, states):
        assert trainer is agent
        assert [e.mg_id for e in envs] == [1,2,3,4,5]
        states.extend(np.full(3,t/96,dtype=np.float32) for t in range(96))
        return [[dict(load_demand=100+t, reward=e.mg_id, constraint_cost=2*e.mg_id)
                 for t in range(96)] for e in envs]

    monkeypatch.setattr("src.critic_fit.joint_dispatch",dispatch)

    before = [(p, p.detach().clone()) for model in (agent.actor, agent.reward_critic, agent.safety_critic)
              for p in model.parameters()]
    result = fit(make_env, agent, days, tests, [1, 2, 3, 4, 5], tmp_path)
    assert visited == [(day,mg) for day in days+tests for mg in range(1,6)]
    for param, copy in before:
        torch.testing.assert_close(param, copy)
    estimates = pd.read_csv(tmp_path / "critic_predictions.csv")
    assert len(estimates) == 5 * 8 * 96
    assert (estimates.loc[estimates.step == 95, "cost_mc"] == 2.).all()
    assert (estimates.loc[estimates.step == 94, "cost_mc"] == 3.).all()
    assert result["fit_count"] == 5
    for channel in ("reward", "cost"):
        err = estimates[channel + "_prediction"] - estimates[channel + "_mc"]
        expected = np.sqrt(err.pow(2).groupby(estimates.seed).mean()).mean()
        assert result[channel + "_rmse"] == pytest.approx(expected)
        assert result[channel + "_mae"] == pytest.approx(err.abs().mean())
    extrema = pd.read_csv(tmp_path / "peak_valley.csv")
    assert list(extrema.step) == [95, 0] and list(extrema.day) == [tests[0]] * 2
    x = torch.tensor([json.loads(s) for s in extrema.observation])
    np.testing.assert_allclose(agent.safety_critic(x).detach().numpy(), extrema.cost * .01, atol=1e-6)
    np.testing.assert_allclose(agent.reward_critic(x).detach().numpy(), extrema.reward, atol=1e-6)
