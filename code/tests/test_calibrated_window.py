"""Independent numerical checks of the prior-uniform calibration construction."""

import dataclasses
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solver.calibrated_window import (
    Calibration,
    completed_rates,
    constants,
    kernel_boost,
    certify_blocks,
    block_allowance,
    sensor_mismatch_bound,
    select_certified,
)
from solver.initialized_memory import rate_quadrature
from solver.observation_window import power_interval


class CalibrationChecks(unittest.TestCase):
    def test_midpoint_error_against_independent_band_integral(self):
        lo, hi = 1e-4, 1e8
        n = 64
        step = np.log(hi / lo) / n
        for alpha in (0.35, 0.7, 0.95):
            rates, w = rate_quadrature(alpha, n, lo, hi)
            c = np.sin(np.pi * alpha) / np.pi
            for t in (1e-4, 0.0064, 0.1):
                exact = (
                    c
                    * quad(
                        lambda v: np.exp((1 - alpha) * v - t * np.exp(v)),
                        np.log(lo),
                        np.log(hi),
                        epsabs=1e-11,
                    )[0]
                )
                error = abs(w @ np.exp(-rates * t) - exact)
                envelope = (1 - alpha) * step**2 / 4 * t ** (alpha - 1) / gamma(alpha)
                self.assertLessEqual(error, envelope + 1e-10)

    def test_completed_kernel_envelope_and_integral_error(self):
        cal = Calibration()
        for alpha in (0.35, 0.7, 0.95):
            rates, w = completed_rates(alpha, cal.modes, cal.rate_min, cal.rate_max)
            for t in (1e-4, 0.0064, 0.1):
                kn = lambda s: float(w @ np.exp(-rates * s))
                self.assertLessEqual(
                    kn(t), kernel_boost(cal, 1) * t ** (alpha - 1) / gamma(alpha) + 1e-9
                )
                actual = quad(
                    lambda s: abs(kn(s) * s ** (1 - alpha) - 1 / gamma(alpha)),
                    0,
                    t,
                    weight="alg",
                    wvar=(alpha - 1, 0),
                    epsabs=1e-11,
                    limit=300,
                )[0]
                k = constants(cal)
                bound = (
                    (
                        k["midpoint"]
                        + k["low_integral"] * (cal.rate_min * t) ** (2 - cal.prior[1])
                        + k["high"] * (cal.rate_max * t) ** (-cal.prior[0])
                    )
                    * t**alpha
                    / gamma(1 + alpha)
                )
                self.assertLessEqual(actual, bound + 1e-9)

    def test_declared_coefficient_class_implies_drive_and_lipschitz_bounds(self):
        cal = Calibration()
        self.assertLessEqual(0.0055 + 3 * 0.0012 * 0.5**2, cal.L + 1e-15)
        self.assertGreaterEqual(1.2 * (0.0058 - 0.0055 * 0.3 - 0.0012 * 0.3**3), cal.a0)
        for u in (0.0058, 0.0062):
            for k in (0.0045, 0.0055):
                for v in (0.0008, 0.0012):
                    x = np.linspace(0, 0.5, 41)
                    f = u - k * x - v * x**3
                    self.assertTrue(np.all((f > 0) & (f <= cal.M)))

    def test_prior_uniform_certificate_and_two_unfavorable_cases(self):
        h = 1e-4 * 2.0 ** np.arange(9)
        cal = Calibration()
        eps, mask = certify_blocks(h, cal, 5e-6)
        np.testing.assert_array_equal(np.flatnonzero(mask), [6, 7, 8])
        self.assertTrue(np.all(eps[mask] < 0.03))
        self.assertFalse(certify_blocks(h, cal, 5e-6, 0.05)[1].any())
        self.assertFalse(certify_blocks(h, cal, 1e-3, 0)[1].any())

    def test_a_good_output_power_cannot_override_a_failed_certificate(self):
        h = 1e-4 * 2.0 ** np.arange(9)
        t = np.unique(np.r_[0, (h[:, None] * np.arange(1, 5)).ravel()])
        ix = np.searchsorted(t, np.c_[np.zeros(9), h[:, None] * np.arange(1, 5)])
        obs = (0.01 * t[:, None] ** 0.7 * np.array([1.0, 0.7, -0.4]))[None]
        eps, mask = certify_blocks(h, Calibration(), 5e-6, 0.05)
        selected, _ = select_certified(obs, ix, eps, mask, 1e-8)
        self.assertEqual(selected[0], -1)

    def test_calibrated_selection_and_interval_on_exact_power(self):
        h = 1e-4 * 2.0 ** np.arange(9)
        t = np.unique(np.r_[0, (h[:, None] * np.arange(1, 5)).ravel()])
        ix = np.searchsorted(t, np.c_[np.zeros(9), h[:, None] * np.arange(1, 5)])
        order = 0.7
        obs = (0.01 * t[:, None] ** order * np.array([1.0, 0.7, -0.4]))[None]
        eps, mask = certify_blocks(h, Calibration(), 5e-6)
        selected, _ = select_certified(obs, ix, eps, mask, 1e-8)
        self.assertEqual(selected[0], 6)
        d = obs[:, ix[6][1:]] - obs[:, :1]
        lo, hi = power_interval(d, 1e-8, eps[6])
        self.assertLessEqual(lo[0], order)
        self.assertGreaterEqual(hi[0], order)

    def test_ball_safeguard_can_withdraw_every_certificate(self):
        cal = dataclasses.replace(Calibration(), radius=0.002)
        eps, mask = certify_blocks(1e-4 * 2.0 ** np.arange(9), cal, 5e-6)
        self.assertTrue(np.isinf(eps).all())
        self.assertFalse(mask.any())

    def test_inherited_sensor_bound_is_positive_and_scales_with_speed(self):
        cal = Calibration()
        fast = sensor_mismatch_bound(cal, 5e-6)
        slow = sensor_mismatch_bound(cal, 1e-3)
        self.assertGreater(fast, 0)
        self.assertGreater(slow, fast)
        self.assertLess(slow, 0.025 * 1e-3)
        with self.assertRaises(ValueError):
            sensor_mismatch_bound(cal, 0.01)


if __name__ == "__main__":
    unittest.main()
