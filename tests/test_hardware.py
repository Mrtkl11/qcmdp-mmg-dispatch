import os
from pathlib import Path

import numpy as np
import pytest

from hardware.config import load_config
from hardware.export_qpu_payload import build_payload
from hardware.summarize_qpu_results import apply_value_head


def test_hardware_template_requires_local_inputs():
    template = Path(__file__).resolve().parents[1] / "configs/hardware_evaluation.template.json"
    with pytest.raises(ValueError, match="experiment_config"):
        load_config(template)


def test_circuit_layout_and_local_readout():
    path = os.getenv("QCMDP_TEST_HARDWARE_CONFIG")
    if not path:
        pytest.skip("Set QCMDP_TEST_HARDWARE_CONFIG to a local hardware JSON")
    payload = build_payload(path)
    n = payload["n_qubits"]
    encoding = [(gate, [i]) for i in range(n) for gate in ("RX", "RY", "RZ")]
    layer = [(gate, [i]) for i in range(n) for gate in ("RY", "RZ")]
    layer.extend(("CZ", [i, i + 1]) for i in range(n - 1))
    for critic in payload["critics"].values():
        for key in payload["state_labels"]:
            gates = [(op["gate"], op["wires"]) for op in critic["operations"][key]]
            assert gates == encoding + layer * payload["n_layers"]
        z = np.asarray(critic["local_expectations"])
        local = apply_value_head(z, critic["value_head"])
        np.testing.assert_allclose(local, critic["local_values"], rtol=1e-5, atol=1e-6)
