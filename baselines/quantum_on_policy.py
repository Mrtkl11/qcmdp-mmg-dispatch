"""PPO with a quantum reward critic."""
from src.qcmdp_model_pennylane import QuantumCriticConfig, VQCCritic

from .on_policy import PPOTrainer


class QPPOTrainer(PPOTrainer):
    def _build_reward_critic(self, obs_dim, options):
        cfg = self.config
        critic = QuantumCriticConfig(
            cfg.n_qubits, cfg.n_layers, cfg.critic_encoder_hidden,
            cfg.quantum_weight_scale, cfg.shots,
        )
        return VQCCritic(obs_dim, 1, critic)
