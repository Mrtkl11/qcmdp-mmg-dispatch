"""Export a trained Q-CMDP model's reward and safety circuits for a validation day."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

from src.joint import joint_reset, joint_step
from src.qcmdp_single_mg_training import QCMDPSingleMGTrainer
from src.series import Series
from train import check_origin, load_settings, settings_digest

from .config import load_config


@torch.no_grad()
def collect_extreme_load_states(trainer, envs, mg_id):
    """Pair each requested load with its observation before the dispatch action."""
    idx = next(i for i, env in enumerate(envs) if env.mg_id == mg_id)
    env = envs[idx]
    obs = joint_reset(envs) if len(envs) > 1 else [env.reset()]
    observations = []
    for t in range(env.episode_horizon):
        observations.append(obs[idx].copy())
        inputs = torch.as_tensor(np.stack(obs), dtype=torch.float32, device=trainer.device)
        actions, _ = trainer.actor.act(inputs, deterministic=True)
        actions = actions.cpu().numpy()
        steps = joint_step(envs, actions) if len(envs) > 1 else [env.step(actions[0])]
        if any(bool(done) != (t == env.episode_horizon - 1) for _, _, done, _ in steps):
            raise RuntimeError("Validation episode length differs from episode_horizon")
        obs = [step[0] for step in steps]
    history = env.operation_history
    loads = [r["load_demand"] for r in history]
    indices = {"minimum_load": np.argmin(loads), "maximum_load": np.argmax(loads)}
    return {
        name: dict(timestamp=str(history[i]["timestamp"]), load_kw=float(loads[i]),
                   observation=observations[i])
        for name, i in indices.items()
    }


def circuit_operations(critic, angles):
    """Materialize PennyLane's gate sequence with bound angles in radians."""
    tape = qml.tape.make_qscript(critic.qnode.func)(angles, critic.q_weights)
    observables = [(m.obs.name, list(m.wires)) for m in tape.measurements]
    if observables != [("PauliZ", [i]) for i in range(critic.n_qubits)]:
        raise ValueError("Expected one Pauli-Z measurement per wire")
    return [dict(gate=op.name, wires=list(op.wires),
                 parameters=[float(value) for value in op.parameters])
            for op in tape.operations]


@torch.no_grad()
def critic_payload(critic, states):
    observations = torch.as_tensor(
        np.stack([row["observation"] for row in states.values()]), dtype=torch.float32
    )
    angles = torch.atan(critic.state_encoder(observations))
    circuits, rows = {}, []
    for name, encoded in zip(states, angles):
        circuits[name] = circuit_operations(critic, encoded)
        values = critic.qnode(encoded, critic.q_weights)
        rows.append(torch.stack(list(values)).to(critic.q_weights.dtype))
    expectations = torch.stack(rows)
    # Cross-check the exported PennyLane circuit against the batched training path.
    torch.testing.assert_close(expectations, critic._analytic_features(angles),
                               rtol=1e-4, atol=1e-5)
    return {
        "operations": circuits,
        "encoded_angles": angles.tolist(),
        "variational_angles": critic.q_weights.tolist(),
        "local_expectations": expectations.tolist(),
        "local_values": critic.value_head(expectations).squeeze(-1).tolist(),
        "value_head": {k: v.tolist() for k, v in critic.value_head.state_dict().items()},
    }


def build_payload(config_path):
    hw = load_config(config_path)
    cfg = load_settings(hw["experiment_config"])
    mg_id = hw["mg_id"]
    single = cfg["mode"] == "single"
    if single and mg_id != cfg["mg_id"]:
        raise ValueError("mg_id must match the single-microgrid experiment")
    model = hw["checkpoint_dir"] / "model.pt"
    data = Series(hw["data_path"], cfg["system"], cfg["environment"])
    hashes = dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                  data_sha256=data.sha, settings_sha256=settings_digest(cfg))
    if check_origin(model, hashes) != "verified":
        raise ValueError("Expected model.pt and a completed training manifest.json")
    ids = [mg_id] if single else range(1, 6)
    envs = [data.env(i, cfg["validation_day"]) for i in ids]
    # Verify the training configuration before selecting a local analytic reference.
    trainer = QCMDPSingleMGTrainer(envs[0], dict(cfg["training"], device="cpu", shots=None))
    trainer.load_state_dict_bundle(torch.load(model, map_location="cpu", weights_only=True))
    trainer.actor.eval()
    trainer.reward_critic.eval()
    trainer.safety_critic.eval()
    states = collect_extreme_load_states(trainer, envs, mg_id)
    return {
        "origin": dict(**hashes, system=cfg["system"], mode=cfg["mode"],
                       validation_day=cfg["validation_day"], mg_id=mg_id),
        "shots": hw["shots"],
        "repetitions": hw["repetitions"],
        "n_qubits": trainer.config.n_qubits,
        "n_layers": trainer.config.n_layers,
        "state_labels": list(states),
        "states": {k: dict(timestamp=v["timestamp"], load_kw=v["load_kw"])
                   for k, v in states.items()},
        "measurement": "PauliZ on each wire in ascending order",
        "critics": {
            "reward": critic_payload(trainer.reward_critic, states),
            "safety": critic_payload(trainer.safety_critic, states),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        config = load_config(args.config)
        output = config["payload_path"]
        payload = build_payload(args.config)
        content = json.dumps(payload, indent=2, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(content)
        print(output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
