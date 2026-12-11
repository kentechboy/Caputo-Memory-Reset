import unittest
import numpy as np
from solver.observation_window import power_interval, select_lags, estimates
from solver.observation_window import wilson
from solver.initialized_memory import rate_quadrature
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import gamma


class PracticalSelection(unittest.TestCase):
    def test_interval_contains_order_for_bounded_vector_deviations(self):
        alpha = 0.67
        epsilon = 0.03
        delta = 0.002
        a = np.array([1.0, -0.5, 0.3])
        t = np.arange(1, 5, dtype=float)
        leading = t[:, None] ** alpha * a
        changes = np.array([[1, 0, 0], [0, -1, 0], [-1, 0, 0], [0, 1, 0]], float)
        changes *= epsilon * np.linalg.norm(leading, axis=1)[:, None]
        noise = (
            np.array([[-1, 0, 0], [1, 0, 0], [-1, 0, 0], [1, 0, 0]], float) * 2 * delta
        )
        d = (leading + changes + noise)[None]
        lo, hi = power_interval(d, delta, epsilon)
        self.assertLessEqual(lo[0], alpha)
        self.assertGreaterEqual(hi[0], alpha)

    def test_sensor_transient_is_excluded_by_calibrated_time(self):
        lags = np.array([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064])
        times = np.unique(np.r_[0, (lags[:, None] * np.arange(1, 5)).ravel()])
        ix = np.searchsorted(
            times, np.c_[np.zeros(len(lags)), lags[:, None] * np.arange(1, 5)]
        )
        y = (times**0.7)[None, :, None]
        calibration = dict(
            tau=0.01,
            trigger_bound=0,
            rate_min=1e-6,
            rate_max=1e6,
            cleared_lower=1,
            horizon=0.125,
        )
        chosen, blind, _ = select_lags(y, ix, lags, 1e-5, calibration)
        self.assertEqual(chosen[0], -1)
        self.assertGreaterEqual(blind[0], 0)

    def test_stable_hidden_power_cannot_certify_visibility(self):
        # Hidden-coordinate alpha=.35 and a visible scalar alpha=.70 have
        # exactly the same response. Output screening must not claim otherwise.
        lags = np.array([0.001, 0.002, 0.004])
        times = np.unique(np.r_[0, (lags[:, None] * np.arange(1, 5)).ravel()])
        ix = np.searchsorted(
            times, np.c_[np.zeros(len(lags)), lags[:, None] * np.arange(1, 5)]
        )
        y = (times**0.7)[None, :, None]
        calibration = dict(
            tau=1e-6,
            trigger_bound=0,
            rate_min=1e-6,
            rate_max=1e6,
            cleared_lower=1,
            horizon=0.125,
        )
        chosen, _, _ = select_lags(y, ix, lags, 1e-6, calibration)
        self.assertGreaterEqual(chosen[0], 0)
        d = y[:, ix[chosen[0], 1:]] - y[:, :1]
        lo, hi = power_interval(d, 1e-6, 0.03)
        self.assertGreater(lo[0], 0.35)
        self.assertLessEqual(lo[0], 0.7)
        self.assertGreaterEqual(hi[0], 0.7)

    def test_comparators_agree_on_exact_vector_power(self):
        alpha = 0.73
        a = np.array([1.0, -0.5, 0.3])
        times = np.arange(5, dtype=float)
        data = np.broadcast_to(times[:, None] ** alpha * a, (3, 8, 5, 3)).copy()
        for value in estimates(data).values():
            np.testing.assert_allclose(value, alpha, atol=1e-13)

    def test_insufficient_signal_returns_no_order(self):
        lags = np.array([0.001, 0.002])
        times = np.unique(np.r_[0, (lags[:, None] * np.arange(1, 5)).ravel()])
        ix = np.searchsorted(
            times, np.c_[np.zeros(len(lags)), lags[:, None] * np.arange(1, 5)]
        )
        calibration = dict(
            tau=1e-6,
            trigger_bound=0,
            rate_min=1e-6,
            rate_max=1e6,
            cleared_lower=1,
            horizon=0.125,
        )
        chosen, blind, _ = select_lags(
            np.zeros((2, len(times), 3)), ix, lags, 1e-3, calibration
        )
        np.testing.assert_equal(chosen, [-1, -1])
        np.testing.assert_equal(blind, [-1, -1])

    def test_finite_kernel_bound_against_exact_linear_mode_solution(self):
        alpha = 0.7
        rates, weights = rate_quadrature(alpha, 32, 1e-4, 1e4)
        decay = 0.3
        matrix = -np.diag(rates) - decay * np.ones((32, 1)) * weights

        def kernel(t):
            return weights @ np.exp(-rates * t)

        def primitive(t):
            return weights @ (-np.expm1(-rates * t) / rates)

        for t in (0.001, 0.01, 0.1):
            z = np.linalg.solve(matrix, (expm(matrix * t) - np.eye(32)) @ np.ones(32))
            actual = weights @ z
            leading = t**alpha / gamma(1 + alpha)
            discrepancy = quad(
                lambda s: abs(kernel(s) * s ** (1 - alpha) - 1 / gamma(alpha)),
                0,
                t,
                weight="alg",
                wvar=(alpha - 1, 0),
                epsabs=1e-10,
                limit=200,
            )[0]
            convolution = quad(
                lambda s: kernel(s) * primitive(t - s), 0, t, epsabs=1e-11
            )[0]
            self.assertLess(primitive(t), 0.5)
            self.assertLessEqual(
                abs(actual - leading), discrepancy + decay * convolution + 1e-9
            )

    def test_wilson_bounds_at_zero_and_all_successes(self):
        for successes in (0, 1000):
            low, high = wilson(successes, 1000)
            self.assertLessEqual(low, successes / 1000)
            self.assertGreaterEqual(high, successes / 1000)
            self.assertGreaterEqual(low, 0)
            self.assertLessEqual(high, 1)


if __name__ == "__main__":
    unittest.main()
