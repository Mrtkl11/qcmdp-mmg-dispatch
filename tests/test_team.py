from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from src.team import collect_team
from src.ieee33_mmg_env import IEEE33SingleMGEnv


class Feeder:
    """Five single-bus partitions with zero loss and one common flow reading."""
    _exchange_limits = staticmethod(IEEE33SingleMGEnv._exchange_limits)

    def _settlement_flow(self, bus, correction):
        return self._run_power_flow(bus["p_net_mw"], bus["q_net_mvar"])

    episode_horizon = 3
    action_space = SimpleNamespace(shape=(3,))
    data = pd.DataFrame(index=pd.RangeIndex(9))
    bus_partitions = {f"MG{i}": [i] for i in range(1, 6)}
    device_map = {}
    power_flow_max_iterations = 3

    def __init__(self, mg):
        self.mg_id = mg
        self.zone_name = f"MG{mg}"
        self.buses = [mg]
        self.starts = []
        self.solves = 0

    def reset(self, start_step=None):
        if self.mg_id == 1:
            start_step = [3, 0, 6][len(self.starts)]
        self.starts.append(start_step)
        self.start_step = self.current_step = start_step
        return np.array([self.current_step, self.mg_id], dtype=np.float32)

    def propose(self, action):
        return dict(zone_snapshot={k: dict(load_kw=10., wind_kw=0., pv_kw=0.)
                                   for k in self.bus_partitions},
                    battery_power=0., diesel_power=action[0], price=1.,
                    bounds=dict(grid_min=-20., grid_max=20.))

    def _build_bus_injections(self, snapshot, commands):
        p = np.zeros(5)
        p[self.mg_id - 1] = 10. - commands["diesel_power_kw"]
        return dict(p_net_mw=p / 1000, q_net_mvar=np.zeros(5))

    def _run_power_flow(self, p, q):
        self.solves += 1
        return {"load": p.sum() * 1000}

    def _internal_loss_kw(self, pf):
        return 0.

    def step(self, action, *, joint):
        assert joint["pf"]["load"] == pytest.approx(48.5)
        assert joint["grid_power"] == pytest.approx(10. - self.mg_id / 10)
        reward = self.current_step + self.mg_id
        self.current_step += 1
        done = self.current_step - self.start_step == self.episode_horizon
        return (np.array([self.current_step, self.mg_id]), reward, done,
                {"constraint_cost": reward * 2})


def worker(mg, horizon=7):
    def act(x, deterministic):
        assert not deterministic and not torch.is_grad_enabled()
        assert x[0, 1] == mg
        return torch.tensor([[mg / 10., 0., 0.]]), -x[:, 0] - mg

    return SimpleNamespace(
        env=Feeder(mg), device="cpu", config=SimpleNamespace(horizon=horizon, cost_scale=0.01),
        actor=SimpleNamespace(act=act),
        reward_critic=Mock(side_effect=lambda x: x[:, 0] + mg),
        safety_critic=Mock(side_effect=lambda x: 2 * (x[:, 0] + mg)),
    )


def test_collect_team_shared_flow_and_local_batches():
    team = [worker(mg) for mg in range(1, 6)]
    results = collect_team(team)
    assert [t.env.solves for t in team] == [7, 0, 0, 0, 0]
    assert len(results) == 5
    for mg, (batch, reward, cost) in enumerate(results, 1):
        client = team[mg - 1]
        assert client.env.starts == [3, 0, 6]
        assert client.reward_critic.call_count == client.safety_critic.call_count == 1
        ticks = np.array([3, 4, 5, 0, 1, 2, 6])
        np.testing.assert_array_equal(batch.obs[:, 0], ticks)
        np.testing.assert_allclose(batch.act[:, 0], mg / 10)
        np.testing.assert_array_equal(batch.logp, -ticks - mg)
        np.testing.assert_array_equal(batch.rew, ticks + mg)
        np.testing.assert_array_equal(batch.real_cost, 2 * (ticks + mg))
        np.testing.assert_allclose(batch.cost, 0.02 * (ticks + mg))
        np.testing.assert_array_equal(batch.done, [0, 0, 1, 0, 0, 1, 0])
        np.testing.assert_array_equal(batch.val_r, ticks + mg)
        np.testing.assert_array_equal(batch.val_c, 2 * (ticks + mg))
        expected = np.where(batch.done, 0., ticks + mg + 1.)
        np.testing.assert_array_equal(batch.next_val_r, expected)
        np.testing.assert_array_equal(batch.next_val_c, expected * 2)
        assert reward == 7.5 + mg * 3
        assert cost == 2 * reward


def test_short_rollout_keeps_partial_return_and_bootstrap():
    result = collect_team([worker(mg, horizon=2) for mg in range(1, 6)])
    batch, reward, cost = result[0]
    assert reward == 9 and cost == 18
    assert batch.next_val_r[-1] == 6
    assert batch.next_val_c[-1] == 12


def test_shared_rollout_keeps_each_actors_pre_tanh_sample():
    clients = [worker(mg, horizon=3) for mg in range(1, 6)]

    def sample(x):
        action = torch.zeros((1, 3))
        action[:, 0] = x[:, 1] / 10
        return action, x[:, 1] - x[:, 0], torch.atanh(action)

    for client in clients:
        client.actor.sample_for_ppo = sample
    for mg, (batch, _, _) in enumerate(collect_team(clients), 1):
        np.testing.assert_allclose(np.tanh(batch.latent), batch.act, atol=1e-7)
        np.testing.assert_array_equal(batch.logp, mg - batch.obs[:, 0])
        assert batch.done[-1] and batch.next_val_c[-1] == 0


def test_reject_mismatched_clients_before_sampling():
    clients = [worker(mg) for mg in range(1, 6)]
    with pytest.raises(ValueError, match="order"):
        collect_team(clients[::-1])
    clients[-1].config.horizon -= 1
    with pytest.raises(ValueError, match="horizon"):
        collect_team(clients)
    assert all(not t.env.starts for t in clients)
