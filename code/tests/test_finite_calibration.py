"""Check finite-event constructions and enlarged-window behavior."""

import sys
from pathlib import Path
import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from solver.finite_calibration import (
    sensor_time_upper,
    uniform_mismatch_upper,
    uniform_timing_upper,
    jittered_allowance,
)
from solver.guaranteed_return import Bounds, allowance


def test_sensor_interval_covers_all_noise_vectors_on_declared_event():
    t = np.geomspace(2e-8, 2e-5, 40)
    amp_upper = 0.00202
    risk = 0.0025
    sig = 2e-4
    n = 20
    radius = norm.isf(risk / len(t)) * sig * np.sqrt(2 / n)
    for tau in np.geomspace(2e-7, 1e-6, 7):
        for amp in [0.00198, 0.002, 0.00202]:
            truth = amp * (1 - np.exp(-t / tau))
            # The largest allowed upward error gives the smallest valid upper limit.
            upper = sensor_time_upper(t, truth + radius, sig, n, amp_upper, risk)
            assert upper >= tau * (1 - 1e-12)


def test_sensor_no_signal_declines_instead_of_claiming_precision():
    assert np.isinf(
        sensor_time_upper(np.array([1.0, 2.0]), np.zeros(2), 1.0, 2, 1.0, 0.01)
    )


def test_uniform_limits_cover_on_order_statistic_and_readout_events():
    n = 20
    risk = 0.0025
    m = 1e-7
    q = (risk / 2) ** (1 / n)
    sig = 1e-4
    reads = 10000
    noise = norm.isf((risk / 2) / (2 * n)) * sig * np.sqrt(2 / reads)
    samples = np.linspace(-q * m, q * m, n)
    # readout errors point inward; added noise radius must restore the extremum
    seen = samples - np.sign(samples) * min(noise, q * m)
    assert uniform_mismatch_upper(seen, sig, reads, risk) >= m * (1 - 1e-12)
    offsets = np.linspace(-0.01, 0.01, 50)
    assert uniform_timing_upper(offsets, 0.0, risk) >= 0.01


def test_zero_jitter_agrees_and_positive_jitter_increases_allowance():
    b = Bounds((0.55, 0.85), 0.954, 0.407, 0.852, 1.0)
    h = np.array([0.00032, 0.00064, 0.00128])
    base, _ = allowance(h, b)
    zero, _ = jittered_allowance(h, b, 0.0)
    pert, _ = jittered_allowance(h, b, 2e-7)
    np.testing.assert_allclose(base, zero, rtol=1e-14)
    assert np.all(pert > zero)


def test_expanded_window_cannot_exceed_certified_horizon():
    b = Bounds((0.55, 0.85), 0.954, 0.407, 0.852, 1.0)
    result, _ = jittered_allowance(np.array([b.horizon / 4]), b, 1e-7)
    assert np.isinf(result[0])


def test_shared_capture_error_is_not_removed_by_more_conversions():
    error = 2e-7
    upper = uniform_mismatch_upper(
        np.zeros(20), 1e-4, 10**12, 0.0025, held_level_error=error
    )
    assert upper > error
