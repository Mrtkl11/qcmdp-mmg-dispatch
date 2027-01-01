from dataclasses import dataclass
from typing import Optional, Sequence

import pennylane as qml
import torch as th
import torch.nn as nn


@dataclass(frozen=True)
class QuantumCriticConfig:
    n_qubits: int
    n_layers: int
    encoder_hidden: int
    weight_scale: float
    shots: Optional[int]


def build_quantum_device(config: QuantumCriticConfig):
    if config.shots is None or int(config.shots) <= 0:
        return qml.device("default.qubit", wires=config.n_qubits)
    return qml.device("default.qubit", wires=config.n_qubits, shots=int(config.shots))


class VQCCritic(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        qcfg: QuantumCriticConfig,
    ):
        super().__init__()
        self.qcfg = qcfg
        self.n_qubits = self.qcfg.n_qubits
        self.n_layers = self.qcfg.n_layers
        self.q_input_dim = 3 * self.n_qubits

        self.state_encoder = nn.Sequential(
            nn.Linear(input_dim, self.qcfg.encoder_hidden),
            nn.Tanh(),
            nn.Linear(self.qcfg.encoder_hidden, self.q_input_dim),
        )
        weight_shape = (self.n_layers, 2 * self.n_qubits)
        self.q_weights = nn.Parameter(th.randn(*weight_shape) * self.qcfg.weight_scale)

        self.value_head = nn.Linear(self.n_qubits, output_dim)

        self.analytic = self.qcfg.shots is None or self.qcfg.shots <= 0
        if self.analytic:
            # The nearest-neighbor CZ chain contributes one minus sign for
            # each pair of adjacent 1 bits. Wire zero is the leading bit.
            bits = th.arange(self.n_qubits - 1, -1, -1)
            basis = th.arange(2 ** self.n_qubits)
            digits = (basis[:, None] >> bits) & 1
            pairs = (digits[:, :-1] * digits[:, 1:]).sum(dim=1)
            self.register_buffer("entangler", (1 - 2 * (pairs % 2)).float(), persistent=False)
            self.register_buffer("pauli_z", (1 - 2 * digits).float(), persistent=False)
        self.qnode = self._build_qnode()

    def _build_qnode(self):
        device = build_quantum_device(self.qcfg)
        qnode_kwargs = {"interface": "torch"}
        if self.qcfg.shots is None or int(self.qcfg.shots) <= 0:
            qnode_kwargs["diff_method"] = "adjoint"
        else:
            qnode_kwargs["diff_method"] = "parameter-shift"

        @qml.qnode(device, **qnode_kwargs)
        def circuit(inputs, weights):
            for qubit_index in range(self.n_qubits):
                base = 3 * qubit_index
                qml.RX(inputs[base], wires=qubit_index)
                qml.RY(inputs[base + 1], wires=qubit_index)
                qml.RZ(inputs[base + 2], wires=qubit_index)
            for layer_index in range(self.n_layers):
                for qubit_index in range(self.n_qubits):
                    qml.RY(weights[layer_index, qubit_index], wires=qubit_index)
                    qml.RZ(
                        weights[layer_index, qubit_index + self.n_qubits],
                        wires=qubit_index,
                    )
                for wire in range(self.n_qubits - 1):
                    qml.CZ(wires=[wire, wire + 1])

            return [
                qml.expval(qml.PauliZ(qubit_index))
                for qubit_index in range(self.n_qubits)
            ]

        return circuit

    def _analytic_features(self, encoded: th.Tensor) -> th.Tensor:
        """Exact batched state vectors. Wire zero is the most significant bit."""
        n = self.n_qubits
        # RZ(z) RY(y) RX(x)|0> for each qubit.
        x, y, z = (encoded.reshape(-1, n, 3) * 0.5).unbind(-1)
        cx, sx, cy, sy = x.cos(), x.sin(), y.cos(), y.sin()
        phase = th.exp(1j * z)
        a = th.complex(cy * cx, sy * sx) * phase.conj()
        b = th.complex(sy * cx, -cy * sx) * phase
        qubits = th.stack((a, b), dim=-1)
        state = qubits[:, 0]
        for wire in range(1, n):
            state = (state.unsqueeze(-1) * qubits[:, wire, None, :]).flatten(1)

        # Apply RY then RZ on each wire, followed by the diagonal CZ chain.
        ry, rz = (self.q_weights * 0.5).chunk(2, dim=-1)
        c, s = ry.cos(), ry.sin()
        phase = th.exp(1j * rz)
        gates = th.stack((phase.conj() * c, -phase.conj() * s,
                          phase * s, phase * c), dim=-1).reshape(-1, n, 2, 2)
        for layer in gates:
            for gate in layer:
                # Rotate the leading bit and move it to the end, restoring
                # the original bit order after the last wire.
                state = state.reshape(len(state), 2, -1).transpose(1, 2)
                state = (state @ gate.T).flatten(1)
            state = state * self.entangler
        probabilities = state.real.square() + state.imag.square()
        return probabilities @ self.pauli_z

    def _to_reference_tensor(self, value: th.Tensor) -> th.Tensor:
        if not isinstance(value, th.Tensor):
            value = th.as_tensor(value)
        return value.to(device=self.q_weights.device, dtype=self.q_weights.dtype)

    def forward(self, x: th.Tensor) -> th.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)

        encoded = th.atan(self.state_encoder(self._to_reference_tensor(x)))
        if self.analytic:
            return self.value_head(self._analytic_features(encoded)).squeeze(-1)
        quantum_features = []
        for encoded_state in encoded.unbind(dim=0):
            circuit_output = self.qnode(encoded_state, self.q_weights)
            if isinstance(circuit_output, Sequence):
                circuit_output = th.stack(list(circuit_output))
            quantum_features.append(self._to_reference_tensor(circuit_output))
        quantum_features = th.stack(quantum_features, dim=0)
        return self.value_head(quantum_features).squeeze(-1)


class GaussianActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int],
        log_std_init: float,
        log_std_min: float,
        log_std_max: float,
    ):
        super().__init__()
        layers = []
        last_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(last_dim, hidden_dim), nn.Tanh()])
            last_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.mu_layer = nn.Linear(last_dim, act_dim)
        self.log_std = nn.Parameter(th.full((act_dim,), float(log_std_init)))
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.eps = 1e-6

    def _distribution(self, obs: th.Tensor):
        mu = self.mu_layer(self.backbone(obs))
        log_std = self.log_std.clamp(self.log_std_min, self.log_std_max)
        std = th.exp(log_std)
        return th.distributions.Normal(mu, std)

    def _squashed_log_prob(
        self, dist, pre_tanh_action: th.Tensor, squashed_action: th.Tensor
    ) -> th.Tensor:
        log_prob = dist.log_prob(pre_tanh_action).sum(dim=-1)
        squash_correction = th.log1p(-squashed_action.pow(2) + self.eps).sum(dim=-1)
        return log_prob - squash_correction

    def act(self, obs: th.Tensor, deterministic: bool = False):
        dist = self._distribution(obs)
        pre_tanh_action = dist.mean if deterministic else dist.rsample()
        action = th.tanh(pre_tanh_action)
        log_prob = self._squashed_log_prob(dist, pre_tanh_action, action)
        return action, log_prob

    def sample_for_ppo(self, obs: th.Tensor):
        # The common tanh Jacobian cancels in the old/new policy ratio.
        dist = self._distribution(obs)
        latent = dist.sample()
        return th.tanh(latent), dist.log_prob(latent).sum(-1), latent

    def latent_log_prob(self, obs: th.Tensor, latent: th.Tensor):
        return self._distribution(obs).log_prob(latent).sum(-1)

    def log_prob(self, obs: th.Tensor, action: th.Tensor) -> th.Tensor:
        action = action.clamp(-1.0 + self.eps, 1.0 - self.eps)
        pre_tanh_action = 0.5 * (th.log1p(action) - th.log1p(-action))
        dist = self._distribution(obs)
        return self._squashed_log_prob(dist, pre_tanh_action, action)

    def entropy(self, obs: th.Tensor) -> th.Tensor:
        return self._distribution(obs).entropy().sum(dim=-1)


PennyLaneCritic = VQCCritic
