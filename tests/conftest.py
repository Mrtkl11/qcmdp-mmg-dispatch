import json
import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def qcmdp_config():
    path = os.getenv("QCMDP_TEST_CONFIG")
    if not path or not Path(path).is_file():
        pytest.skip("Set QCMDP_TEST_CONFIG to a populated external configuration")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@pytest.fixture
def qcmdp_training(qcmdp_config):
    training = dict(qcmdp_config["training"], device="cpu")
    training.setdefault("shots", None)
    if qcmdp_config.get("mode") == "ring":
        training["updates"] = qcmdp_config["federated"]["local_updates"]
    return training


@pytest.fixture(scope="session")
def qcmdp_data():
    path = Path(os.getenv("QCMDP_TEST_DATA") or ROOT / "data/Environment_data_2018.csv")
    if not path.is_file():
        pytest.skip("Provide the full CSV via QCMDP_TEST_DATA or data/Environment_data_2018.csv")
    return path
