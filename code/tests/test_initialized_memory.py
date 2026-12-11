"""Independent equation, matrix-exponential and asymptotic checks."""

import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import gamma

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solver.initialized_memory import (
    constant_response,
    mode_response,
    estimate,
    rate_quadrature,
    cascade_step,
    relative_envelope,
    nonlinear_realization,
)


class InitializedMemoryTests(unittest.TestCase):
    def test_exact_response_solves_initialized_caputo_equation(self):
        # Fractional derivative computed by endpoint-weighted quadrature,
        # independently of both response implementations.
        for a in (0.4, 0.7, 0.9):
            for rho in (0, 0.1, 0.5, 1):
                for t in (0.001, 0.1, 1):
                    history = quad(
                        lambda s: (1 + t - s) ** (-a),
                        0,
                        1,
                        weight="alg",
                        wvar=(a - 1, 0),
                        epsabs=1e-11,
                    )[0] / (gamma(a) * gamma(1 - a))
                    continuation = (
                        quad(
                            lambda s: (1 + s) ** (a - 1),
                            0,
                            t,
                            weight="alg",
                            wvar=(0, -a),
                            epsabs=1e-11,
                        )[0]
                        * a
                        / (gamma(1 + a) * gamma(1 - a))
                    )
                    self.assertAlmostEqual(
                        rho + (1 - rho) * continuation,
                        1 - (1 - rho) * history,
                        places=11,
                    )

    def test_mode_and_sensor_response_against_matrix_exponential(self):
        a = 0.7
        n = 24
        tau = 0.03
        rho = 0.4
        T = 1
        rates, weights = rate_quadrature(a, n, 0.01, 100)
        previous = (1 - np.exp(-rates * T)) / rates
        initial = (1 - rho) * previous
        # Increment modes, sensor displacement, and one constant source state.
        matrix = np.zeros((n + 2, n + 2))
        matrix[:n, :n] = -np.diag(rates)
        matrix[:n, -1] = 1 - rates * initial
        matrix[n, :n] = weights / tau
        matrix[n, n] = -1 / tau
        origin = np.zeros(n + 2)
        origin[-1] = 1
        for t in (1e-6, 1e-4, 0.01, 0.1, 1):
            solution = expm(matrix * t) @ origin
            expected = mode_response(
                [t], a, cleared=rho, tau=tau, modes=n, rate_min=0.01, rate_max=100
            )[0]
            self.assertAlmostEqual(
                solution[n], expected, delta=max(2e-13, abs(expected) * 2e-10)
            )
            direct = mode_response(
                [t], a, cleared=rho, modes=n, rate_min=0.01, rate_max=100
            )[0]
            self.assertAlmostEqual(weights @ solution[:n], direct, delta=2e-12)

    def test_equal_relaxation_rates_have_no_cascade_singularity(self):
        t = np.geomspace(1e-12, 0.1, 40)
        r = 100.0
        got = cascade_step(t, np.array([r]), 1 / r)[:, 0]
        for h, value in zip(t, got):
            matrix = np.array([[-r, 0, r], [r, -r, 0], [0, 0, 0]])
            reference = (expm(matrix * h) @ np.array([0, 0, 1]))[1]
            self.assertGreaterEqual(value, 0)
            self.assertAlmostEqual(
                value, reference, delta=max(1e-25, reference * 1e-12)
            )

    def test_sensor_and_memory_limits_are_different(self):
        a = 0.7
        tau = 0.01
        hs = np.geomspace(1e-13, 1e-6, 8)
        fractional = estimate(
            constant_response(hs, a, tau=tau), constant_response(2 * hs, a, tau=tau)
        )
        finite = estimate(
            mode_response(hs, a, tau=tau), mode_response(2 * hs, a, tau=tau)
        )
        self.assertLess(abs(fractional[0] - (a + 1)), 1e-10)
        self.assertLess(abs(finite[0] - 2), 2e-8)
        self.assertTrue(np.all(np.diff(abs(fractional - (a + 1))) >= 0))
        direct = estimate(mode_response(hs, a), mode_response(2 * hs, a))
        self.assertLess(abs(direct[0] - 1), 2e-8)

    def test_partial_reset_retains_the_fractional_initial_exponent(self):
        a = 0.7
        hs = np.geomspace(1e-15, 1e-4, 12)
        partial = estimate(
            constant_response(hs, a, cleared=0.1),
            constant_response(2 * hs, a, cleared=0.1),
        )
        self.assertLess(abs(partial[0] - a), 1e-4)
        self.assertTrue(np.all(np.diff(abs(partial - a)) > 0))
        continuation = estimate(
            constant_response(hs, a, cleared=0), constant_response(2 * hs, a, cleared=0)
        )
        self.assertLess(abs(continuation[0] - 1), 1e-13)

    def test_sensor_initial_mismatch_changes_the_initial_power(self):
        a = 0.7
        t = np.array([1e-12, 2e-12])
        response = constant_response(t, a, tau=0.01, mismatch=-0.01)
        self.assertLess(abs(float(estimate(*response)) - 1), 3e-7)

    def test_continuous_band_envelope_bounds_actual_displacement(self):
        for a in (0.4, 0.7, 0.9):
            for rho in (0.1, 0.5, 1):
                for tau in (0, 0.001):
                    for t in (0.001, 0.05, 0.5):
                        # Integrate over log-rate directly with adaptive quad,
                        # rather than using midpoint quadrature weights.
                        def integrand(u):
                            r = np.exp(u)
                            amp = rho + (1 - rho) * np.exp(-r)
                            step = (
                                -np.expm1(-r * t)
                                if tau == 0
                                else cascade_step([t], [r], tau)[0, 0]
                            )
                            return np.sin(np.pi * a) / np.pi * r ** (-a) * amp * step

                        truncated = quad(
                            integrand,
                            np.log(1e-6),
                            np.log(1e6),
                            epsabs=1e-11,
                            limit=150,
                        )[0]
                        leading = rho * t**a / gamma(1 + a)
                        error = abs(truncated / leading - 1)
                        self.assertLessEqual(
                            error, relative_envelope(t, a, rho, tau) + 2e-9
                        )

    def test_memory_intervention_retains_state_continuity(self):
        for rho in (0, 0.1, 0.5, 1):
            s = nonlinear_realization(
                0.7, rho, 1e-4, [0.001, 0.01], modes=32, rate_min=0.001, rate_max=1000
            )
            self.assertEqual(s["state_jump"], 0)
            self.assertEqual(s["output_jump"], 0)
            self.assertGreater(s["reset_state"], 0)
            self.assertTrue(np.all(np.isfinite(s["estimate"])))

    def test_no_grid_window_for_half_erasure_with_specified_sensor(self):
        hs = np.geomspace(1e-8, 0.5, 181)
        a = 0.7
        tau = 1e-4
        full = estimate(
            mode_response(hs, a, tau=tau, modes=256),
            mode_response(2 * hs, a, tau=tau, modes=256),
        )
        half = estimate(
            mode_response(hs, a, cleared=0.5, tau=tau, modes=256),
            mode_response(2 * hs, a, cleared=0.5, tau=tau, modes=256),
        )
        self.assertTrue(np.any(abs(full - a) <= 0.03))
        self.assertFalse(np.any(abs(half - a) <= 0.03))

    def test_continued_sensor_retains_its_actual_initial_value(self):
        s = nonlinear_realization(
            0.7,
            1,
            0.01,
            [1e-8, 0.001],
            modes=32,
            rate_min=0.001,
            rate_max=1000,
            rtol=2e-11,
            atol=2e-13,
            equilibrated_sensor=False,
        )
        self.assertLess(s["sensor_mismatch"], 0)
        self.assertEqual(s["output"][0], s["sensor_initial_value"])
        self.assertEqual(s["state_jump"], 0)
        self.assertEqual(s["output_jump"], 0)
        self.assertLess(abs(s["estimate"][0] - 1), 0.002)


if __name__ == "__main__":
    unittest.main()
