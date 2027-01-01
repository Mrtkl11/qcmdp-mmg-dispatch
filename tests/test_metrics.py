import csv
import gzip
import io
import json

import pandas as pd
import pytest

from src.metrics import save_dispatch, summarize, summarize_days


def test_period_counts_and_rates():
    a = summarize([day(1)], .25, 200, voltage_limits=(.95,1.05))
    b = dict(a, MG1_over_budget=0, voltage_samples=384, vmin=.90)
    actual = summarize_days([a,b])
    assert actual["voltage_samples"] == 576 and actual["undervoltage_count"] == 192
    assert actual["voltage_pct"] == pytest.approx(100/3)
    assert actual["MG1_over_budget_days"] == 1 and actual["vmin"] == .90


def day(mg):
    return [
        dict(timestamp=t, mg=f"MG{mg}", reward=mg / 10, operating_cost=mg,
             economic_cost=500, constraint_cost=3, load_shedding=mg, curtailment=2,
             background_load_shedding_kw=0, network_total_loss_kw=10,
             power_balance_error=-mg * 1e-7, voltage_samples=2, voltage_violations=1,
             bus_voltage_pu=[0.94, 1.05], line_loading_pu={"1->2": 1.0, "2->3": 1.1})
        for t in pd.date_range("2018-01-01", periods=96, freq="15min")
    ]


def test_shared_feeder_counted_once():
    data = [day(i) for i in range(1, 6)]
    metrics = summarize(data, 0.25)
    assert metrics["return_mean"] == pytest.approx(28.8)
    assert metrics["direct_cost"] == 3 * 96
    assert metrics["direct_cost_total"] == 15 * 96
    assert metrics["constraint_mean"] == 3 * 96
    assert metrics["loss_kwh"] == 240
    assert metrics["shed_kwh"] == 72
    assert metrics["shed_kwh_total"] == 360
    assert metrics["curtail_kwh"] == 48
    assert metrics["curtail_kwh_total"] == 240
    assert metrics["voltage_pct"] == metrics["overload_pct"] == 50
    assert metrics["balance_error_kw"] == pytest.approx(5e-7)


def test_voltage_endpoints_and_loading_denominators():
    h = day(1)
    result = summarize([h], .25, voltage_limits=(.95,1.05))
    assert result["undervoltage_count"] == result["overloaded_count"] == 96
    assert result["voltage_samples"] == result["branch_samples"] == 192
    assert result["overvoltage_count"] == 0
    with pytest.raises(ValueError, match="counts disagree"):
        summarize([h], .25, voltage_limits=(.94,1.05))


def test_energy_cost_excludes_recourse_and_shaping():
    h = day(1)
    for r in h:
        r.update(recourse_cost=2., shaping_cost=3., economic_cost=6.)
    result = summarize([h], .25)
    assert result["direct_cost"] == 96 and result["economic_cost"] == 576
    h[-1]["economic_cost"] += 1
    with pytest.raises(ValueError, match="Economic"):
        summarize([h], .25)


def test_storage_sequence():
    from src.metrics import check_storage
    history = [dict(battery_soc=.2, fuel_level=100.), dict(battery_soc=.95, fuel_level=90.)]
    assert check_storage(history,.2,.95) == (.2,.95,90.)
    with pytest.raises(ValueError,match="fuel"):
        check_storage(history[::-1],.2,.95)
    with pytest.raises(ValueError,match="Battery"):
        check_storage(history,.3,.95)


def test_boundary_gap_has_its_own_units():
    h = day(1)
    for r in h:
        r.update(boundary_import_kw=-6.,grid_power=-5.,boundary_minus_schedule_kw=-1.)
    result = summarize([h],.25)
    assert result["boundary_gap_max_kw"] == 1. and result["balance_error_kw"] < 1e-6
    h[0]["boundary_minus_schedule_kw"] = 1.
    with pytest.raises(ValueError,match="Boundary"):
        summarize([h],.25)


def test_voltage_dependent_load_response():
    h = day(1)
    for r in h:
        r.update(boundary_import_kw=22.,grid_power=20.,boundary_minus_schedule_kw=2.,
                 load_response_kw=1.99)
    result = summarize([h],.25)
    assert result["boundary_residual_max_kw"] == pytest.approx(.01)


def test_days_with_any_client_over_budget():
    h = [day(i) for i in range(1,6)]
    first = summarize(h,.25,288.)
    for i in (2,4):
        h[i][-1]["constraint_cost"] += i
    second = summarize(h,.25,288.)
    period = summarize_days([first,second])
    assert period["any_over_budget_days"] == 1 and period["peak_client_excess"] == 4


def test_safety_breakdown():
    d = day(1)
    for r in d:
        r.update(voltage_penalty=1., branch_capacity_excess_kw=30., dispatch_capacity_excess_kw=10.)
    result = summarize([d], .25, capacity_weight=.05)
    assert result["branch_cost"] == 144 and result["channel_cost"] == 48
    d[0]["constraint_cost"] += .1
    with pytest.raises(ValueError, match="reconcile"):
        summarize([d], .25, capacity_weight=.05)


def test_individual_budget_can_exceed_the_mean():
    data = [day(i) for i in range(1, 6)]
    data[2][2]["constraint_cost"] += 10.
    metrics = summarize(data, .25, 290.)
    assert metrics["constraint_mean"] == 290
    assert metrics["MG3_cost"] == 298 and metrics["MG3_excess"] == 8
    assert metrics["MG3_over_budget"] == 1 and metrics["MG1_over_budget"] == 0
    assert metrics["MG2_return"] == pytest.approx(.2 * 96)


def test_single_and_phase_voltage():
    history = day(2)
    for row in history:
        row.update(phase_voltage_rows=[("7", 1, 1.07), ("7", 2, 0.94), ("9", 3, 1.05)],
                   voltage_samples=3, voltage_violations=2)
    metrics = summarize([history], 0.25)
    assert metrics["vmax"] == 1.07
    assert metrics["vmin"] == 0.94
    assert metrics["voltage_pct"] == pytest.approx(200 / 3)
    assert metrics["direct_cost"] == metrics["direct_cost_total"]


def test_reject_incomplete_or_inconsistent_data():
    data = [day(i) for i in range(1, 6)]
    with pytest.raises(ValueError, match="24-hour"):
        summarize([data[0][:-1]], 0.25)
    data[1][5]["bus_voltage_pu"][0] = 1
    with pytest.raises(ValueError, match="feeder"):
        summarize(data, 0.25)
    data[1].pop()
    with pytest.raises(ValueError, match="time steps"):
        summarize(data, 0.25)


def test_dispatch_csv_round_trip(monkeypatch):
    buffer = io.BytesIO()
    gzip_open = gzip.open
    monkeypatch.setattr(gzip, "open", lambda path, *a, **kw: gzip_open(buffer, *a, **kw))
    assert save_dispatch([day(3)], "day.csv.gz").name == "day.csv.gz"
    buffer.seek(0)
    with gzip_open(buffer, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 96
    assert rows[-1]["MG"] == "MG3"
    assert pd.Timestamp(rows[-1]["timestamp"]) == pd.Timestamp("2018-01-01 23:45")
    assert json.loads(rows[0]["bus_voltage_pu"]) == [0.94, 1.05]
    assert json.loads(rows[0]["line_loading_pu"]) == {"1->2": 1.0, "2->3": 1.1}
