from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pennylane as qml
import pytest
import torch

from src.qcmdp_model_pennylane import QuantumCriticConfig, VQCCritic
from src.qcmdp_single_mg_training import QCMDPSingleMGTrainer, RolloutBatch, daily_cost_estimate


@pytest.fixture
def agent(qcmdp_training):
    env = SimpleNamespace(observation_space=SimpleNamespace(shape=(75,)),
                          action_space=SimpleNamespace(shape=(3,)), episode_horizon=96)
    return QCMDPSingleMGTrainer(env, qcmdp_training)


def test_parameter_counts(agent):
    modules = (agent.actor, agent.reward_critic, agent.safety_critic)
    counts = [sum(p.numel() for p in model.parameters() if p.requires_grad) for model in modules]
    cfg = agent.config
    widths = [agent.env.observation_space.shape[0], *cfg.actor_hidden, agent.env.action_space.shape[0]]
    actor_count = sum((a + 1) * b for a, b in zip(widths, widths[1:])) + widths[-1]
    n, h = cfg.n_qubits, cfg.critic_encoder_hidden
    critic_count = (widths[0] + 1) * h + (h + 1) * 3 * n + 2 * n * cfg.n_layers + n + 1
    assert counts == [actor_count, critic_count, critic_count]
    assert sum(counts) == actor_count + 2 * critic_count
    for critic in modules[1:]:
        assert critic.q_weights.shape == (cfg.n_layers, 2 * n)


def test_saturated_action_uses_same_latent_for_ppo_ratio(agent):
    agent.config = replace(agent.config, horizon=6)
    x = np.zeros(75, dtype=np.float32)
    agent.env.reset = lambda: x
    agent.env.step = lambda action: (x, 1., False, {"constraint_cost": 2.})
    with torch.no_grad():
        agent.actor.mu_layer.weight.zero_()
        agent.actor.mu_layer.bias.fill_(12. + 8 * np.exp(agent.config.log_std_max))
    batch, _, _ = agent.collect_rollout()
    assert np.all(batch.act == 1.) and np.all(batch.latent > 9.)
    obs, latent = torch.from_numpy(batch.obs), torch.from_numpy(batch.latent)
    old = torch.from_numpy(batch.logp)
    new = agent.actor.latent_log_prob(obs, latent)
    torch.testing.assert_close((new - old).exp(), torch.ones_like(new))
    assert "latent" in batch.as_dict()


def test_kl_stop_skips_actor_step_and_discards_stale_gradients(agent):
    obs = torch.zeros(4, 75)
    with torch.no_grad():
        action, logp, latent = agent.actor.sample_for_ppo(obs)
    before = [p.detach().clone() for p in agent.actor.parameters()]
    for p in agent.actor.parameters():
        p.grad = torch.ones_like(p)
    shift = 2. + agent.config.target_kl * agent.config.kl_stop_factor
    kl = agent._update_actor(obs, action, logp + shift, torch.ones(4), np.arange(4), latent)
    assert kl > agent.config.target_kl * agent.config.kl_stop_factor
    assert not agent.actor_opt.state
    for param, original in zip(agent.actor.parameters(), before):
        assert param.grad is None
        torch.testing.assert_close(param, original, rtol=0, atol=0)
    kl = agent._update_actor(obs, action, logp, torch.ones(4), np.arange(4), latent)
    assert kl < 1e-7
    assert any(not torch.equal(p, q) for p, q in zip(agent.actor.parameters(), before))


def test_vectorized_cz_outputs_and_gradients():
    # Independent device, wire and gate declarations for a four-layer circuit.
    @qml.qnode(qml.device("default.qubit", wires=4), interface="torch", diff_method="adjoint")
    def reference(x, angles):
        for q in range(4):
            qml.RX(x[3*q], wires=q)
            qml.RY(x[3*q+1], wires=q)
            qml.RZ(x[3*q+2], wires=q)
        for layer in range(4):
            for q in range(4):
                qml.RY(angles[layer, q], wires=q)
                qml.RZ(angles[layer, q+4], wires=q)
            qml.CZ(wires=[0, 1])
            qml.CZ(wires=[1, 2])
            qml.CZ(wires=[2, 3])
        return [qml.expval(qml.PauliZ(i)) for i in range(4)]

    def batch(circuit):
        outputs = []
        for obs in torch.atan(model.state_encoder(x)):
            result = circuit(obs, model.q_weights)
            outputs.append(result if torch.is_tensor(result) else torch.stack(tuple(result)))
        return model.value_head(torch.stack(outputs).to(model.q_weights)).squeeze(-1)

    torch.manual_seed(7)
    model = VQCCritic(75, 1, QuantumCriticConfig(4, 4, 256, 0.5, None)).double()
    x = torch.randn(3, 75, dtype=torch.double, requires_grad=True)
    expected = batch(reference)
    actual = model(x)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(batch(model.qnode), expected, atol=1e-9, rtol=1e-8)
    params = (x, *model.parameters())
    gradients = torch.autograd.grad(actual.sum(), params)
    ref_gradients = torch.autograd.grad(expected.sum(), params)
    for a, b in zip(gradients, ref_gradients):
        torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-7)
    # The nominal parameter count includes the final RZ angles.
    with torch.no_grad():
        model.q_weights[-1, 4:] += 1.25
        torch.testing.assert_close(model(x), expected, atol=1e-10, rtol=1e-9)


def test_scaled_actor_advantage_and_raw_daily_multiplier(agent):
    raw = np.zeros(256, dtype=np.float32)
    raw[192:] = 40
    reward = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    done = np.zeros(256, dtype=np.float32)
    done[[95, 191]] = 1
    z = np.zeros_like(raw)
    cfg = agent.config = replace(agent.config, batch_size=len(raw), epochs=1)
    batch = RolloutBatch(
        obs=np.zeros((256, 75)), act=np.zeros((256, 3)), rew=reward,
        cost=raw * cfg.cost_scale, real_cost=raw, done=done, logp=z, val_r=z, next_val_r=z,
        val_c=z, next_val_c=z,
    )
    with patch.object(agent, "_update_critics") as critics, \
            patch.object(agent, "_update_actor", return_value=0.) as actor:
        stats = agent.update(batch)
    # With zero value predictions, GAE discounts by gamma times lambda.
    targets = []
    for channel in (reward, raw * cfg.cost_scale):
        targets.append(np.array([
            np.dot(channel[i:end], (cfg.gamma * cfg.gae_lambda) ** np.arange(end-i))
            for start, end in ((0, 96), (96, 192), (192, 256)) for i in range(start, end)
        ], dtype=np.float32))
    for observed, expected in zip(critics.call_args.args[1:3], targets):
        np.testing.assert_allclose(observed.numpy(), expected, atol=1e-6, rtol=1e-5)
    compound = (cfg.reward_adv_scale * targets[0]
                - cfg.initial_lambda * cfg.cost_adv_scale * targets[1])
    normalized = (compound - compound.mean()) / (compound.std() + 1e-8)
    np.testing.assert_allclose(actor.call_args.args[3].numpy(), normalized, atol=1e-6, rtol=1e-5)
    assert stats.horizon_cost == 960.
    assert np.isclose(stats.lambda_value, max(0., cfg.initial_lambda + cfg.lambda_lr * (960 - cfg.cost_limit)))
    assert daily_cost_estimate([1., 2.], 96) == 144.
    with patch.object(agent, "_update_critics"), patch.object(agent, "_update_actor", return_value=0.):
        batch.real_cost = batch.cost = z
        agent.lagrange_multiplier = cfg.lambda_lr * cfg.cost_limit / 2
        assert agent.update(batch).lambda_value == 0.
