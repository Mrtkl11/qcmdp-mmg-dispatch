import torch

from src.qcmdp_model_pennylane import QuantumCriticConfig, VQCCritic


def test_vqc_structure_and_gradient(qcmdp_training):
    configuration = QuantumCriticConfig(
        n_qubits=int(qcmdp_training["n_qubits"]),
        n_layers=int(qcmdp_training["n_layers"]),
        encoder_hidden=int(qcmdp_training["critic_encoder_hidden"]),
        weight_scale=float(qcmdp_training["quantum_weight_scale"]),
        shots=qcmdp_training["shots"],
    )
    critic = VQCCritic(75, 1, configuration)
    observation = torch.zeros(2, 75, requires_grad=True)
    values = critic(observation)
    values.sum().backward()

    assert critic.q_input_dim == 3 * configuration.n_qubits
    assert tuple(critic.q_weights.shape) == (
        configuration.n_layers,
        2 * configuration.n_qubits,
    )
    assert critic.value_head.in_features == configuration.n_qubits
    assert critic.value_head.out_features == 1
    assert tuple(values.shape) == (2,)
    assert torch.isfinite(values).all()
    assert observation.grad is not None
    assert torch.isfinite(observation.grad).all()
    assert critic.q_weights.grad is not None
    assert torch.isfinite(critic.q_weights.grad).all()
