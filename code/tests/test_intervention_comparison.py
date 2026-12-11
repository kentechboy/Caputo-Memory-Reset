"""Focused checks for the history-aware intervention design."""

from pathlib import Path
import json
import math
import mpmath as mp
from solver.intervention_comparison import (
    positive_ml_upper,
    case_information,
    generic_candidate,
    retained_input_candidate,
    continuation_enclosure,
    continuation_partition,
    V,
    GAIN,
)
from solver.guaranteed_return import Bounds, design, sufficient_repetitions

REF = Path(__file__).resolve().parents[2] / "data/reference"


def info():
    return case_information(
        json.loads((REF / "exp37_calibration_S000.json").read_text())
    )


def test_interval_resolvent_majorant_dominates_high_precision_series():
    with mp.workdps(75):
        for a in [0.4, 0.55, 0.85]:
            for z in [0.0, 0.1, 1.0, 3.0]:
                got = positive_ml_upper(a, z)
                exact = mp.fsum(
                    mp.mpf(z) ** n / mp.gamma(mp.mpf(a) * (n + 1)) for n in range(500)
                )
                assert mp.mpf(got["upper"]) >= exact
                assert float(exact) > 0 and got["upper"] / float(exact) < 1 + 2e-13
                assert got["ratio_upper"] < 1


def test_post_input_never_changes_prehistory_enclosure():
    d = info()
    rows = [
        generic_candidate(d, 0.12, 8e-5, u, theta)
        for u in [0, 1, 10]
        for theta in [0, 1]
    ]
    assert len({r["M_pre"] for r in rows}) == 1
    for theta in [0, 1]:
        base = generic_candidate(d, 0.12, 8e-5, 0, theta)
        one = generic_candidate(d, 0.12, 8e-5, 1, theta)
        assert math.isclose(one["M"] - base["M"], V)
        assert math.isclose(one["a0"] - base["a0"], GAIN)
        assert one["L"] == base["L"]


def test_generic_count_agrees_with_existing_design_transform():
    d = info()
    row = generic_candidate(d, 0.12, 8e-5, 1.0, 0.0)
    b = Bounds(
        d["prior"],
        row["M"],
        row["L"],
        row["a0"],
        1.0,
        radius=0.12,
        horizon=4 * 8e-5,
        restoration=2e-4,
        M_pre=d["M_pre"],
        retained=0.0,
        sensor_time=1e-6,
        sensor_mismatch=2e-6 + 3e-15,
    )
    p = design([8e-5], b)
    assert row["certified"] == (p["chosen"] >= 0)
    assert row["R"] == sufficient_repetitions(1e-4, p)


def test_refined_domain_extends_history_and_input_gain_is_not_hidden_force():
    d = info()
    r = retained_input_candidate(d, 0.12, 8e-5, 1.0)
    c = continuation_partition(d["rr_json"], d["prior"], 0.2, 4 * 8e-5)
    assert c["bins"] == 12 and c["extended_first_exit"] < 0.6
    assert r["a0"] == GAIN and r["M_pre"] == d["M_pre"]
    assert r["retention"] == 0 and r["restoration"] == 0 and r["continuation"] > 0
    assert r["domain_value"] > 2e-4 + c["J"] * 4 * 8e-5


def test_continuous_amplitude_limits_are_strict_and_allowance_decreases():
    d = info()
    for rad in [0.04, 0.12, 0.24]:
        for h in [1e-5, 8e-5, 0.00064]:
            for method in ["generic_clear", "generic_retain", "evolved"]:
                fun = (
                    (lambda u: retained_input_candidate(d, rad, h, u))
                    if method == "evolved"
                    else (
                        lambda u: generic_candidate(
                            d, rad, h, u, float(method == "generic_retain")
                        )
                    )
                )
                seed = fun(1.0)
                lim = seed["input_domain_upper"]
                if lim > 0:
                    low, high = fun(0.2 * lim), fun(0.8 * lim)
                    assert high["epsilon"] <= low["epsilon"]
                    assert low["domain_ok"] and high["domain_ok"]
                    assert fun(lim * (1 + 1e-10))["domain_value"] > rad
