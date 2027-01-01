"""Regression checks for interrupted and reconfigured rings."""

from copy import deepcopy

import pytest

from scripts.experiments import validate_pair
from src.protocol import active_clients, training_clients
from train import settings_digest


def test_participation_and_recovery():
    for flag in (True, None, False):
        settings = dict(outage=True, topology_reconfiguration=flag)
        for index in (20, 21, 40, 41):
            expected = active_clients(index, True)
            if flag is False and 21 <= index <= 40:
                expected = ()
            assert training_clients(index, settings) == expected
    assert training_clients(21, {"outage": False}) == active_clients(21, False)


def test_ablation_pair_and_manifest():
    base = dict(mode="ring", system=33, environment={}, training={}, validation_day="",
                federated=dict(rounds=41, local_updates=1, outage=True,
                               inter_round_momentum=None, topology_reconfiguration=True))
    paused = deepcopy(base)
    paused["federated"]["topology_reconfiguration"] = False
    validate_pair(base, paused)
    assert settings_digest(base) != settings_digest(paused)
    auto = deepcopy(base)
    del auto["federated"]["topology_reconfiguration"]
    assert settings_digest(auto) == settings_digest(base)
    paused["training"]["device"] = "cpu"
    with pytest.raises(ValueError, match="Only topology"):
        validate_pair(base, paused)
