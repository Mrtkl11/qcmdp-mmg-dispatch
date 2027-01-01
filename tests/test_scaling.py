import json
from pathlib import Path
from statistics import median
from uuid import uuid4

import pandas as pd
import pytest
import torch

from src.scaling import CLIENTS, benchmark, estimate, local_seconds, message_bytes


def weights():
    return {
        "actor": {"layer": torch.zeros(7, dtype=torch.float64)},
        "reward_critic": {"q_weights": torch.zeros(3), "layer": torch.zeros(5)},
        "safety_critic": {"q_weights": torch.zeros(3), "layer": torch.zeros(5)},
        "lagrange_multiplier": 1.,
    }


def test_message_size_and_network_cost():
    # 56 ordinary actor bytes, two 32-byte critics, and one 8-byte scalar.
    # Only aggregation sends two real numbers per angle.
    pa, ps = message_bytes(weights())
    assert (pa, ps) == (152, 128)
    row = estimate(5, pa, ps, 8., 0.002)
    assert row["volume_bytes"] == 1120 and row["transmissions"] == 8
    assert row["volume_MB"] == pytest.approx(0.00112)
    assert row["communication_100Mbps_s"] == pytest.approx(0.0080896)
    assert row["communication_1Gbps_s"] == pytest.approx(0.00800896)
    assert row["round_100Mbps_s"] == pytest.approx(8.0100896)


def test_ignore_outages_for_five_client_timing():
    rounds = pd.DataFrame(dict(round=[1, 2, 3, 4, 5], active_clients=[5, 4, 0, 5, 5],
                               local_seconds=[50., 25., 0., 100., 40.]))
    assert local_seconds(rounds) == 10.
    with pytest.raises(ValueError, match="five-client"):
        local_seconds(rounds.iloc[1:3])
    with pytest.raises(ValueError, match="one timing"):
        local_seconds(pd.concat([rounds, rounds]))


@pytest.fixture
def timing_directory():
    folder = Path.cwd() / (".timing-test-" + uuid4().hex)
    folder.mkdir()
    try:
        yield folder
    finally:
        for name in ("model.pt", "rounds.csv", "report/aggregation_samples.csv",
                     "report/table3.csv", "report/timing_protocol.json"):
            (folder / name).unlink(missing_ok=True)
        if (folder / "report").is_dir():
            (folder / "report").rmdir()
        folder.rmdir()


def test_timing_output_matches_measured_samples(timing_directory):
    tmp_path = timing_directory
    torch.save({**weights(), "config": {"seed": 8}}, tmp_path / "model.pt")
    pd.DataFrame(dict(round=[1, 2], active_clients=[5, 5], local_seconds=[60., 40.])).to_csv(
        tmp_path / "rounds.csv", index=False
    )
    dest = tmp_path / "report"
    benchmark(tmp_path, dest, repeats=3)
    table = pd.read_csv(dest / "table3.csv")
    samples = pd.read_csv(dest / "aggregation_samples.csv")
    assert table.clients.tolist() == list(CLIENTS)
    assert table.local_training_s.tolist() == [10.] * len(CLIENTS)
    for row in table.itertuples(index=False):
        subset = samples.loc[samples.clients == row.clients, "aggregation_ns"]
        assert len(subset) == 3
        assert row.aggregation_ms == pytest.approx(median(subset) / 1e6)
        assert row.volume_bytes == (row.clients - 1) * 280
    protocol = json.loads((dest / "timing_protocol.json").read_text(encoding="utf-8"))
    assert protocol["five_client_rounds"] == [1, 2]
