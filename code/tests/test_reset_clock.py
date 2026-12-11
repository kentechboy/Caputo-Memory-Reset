"""Locks the numerical claims stated in the manuscript appendix.

These checks do not rerun the saved experiments and do not read results/.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from math import gamma

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cases.topologies import topology
from solver.fk_inverse import ml_relaxation
from solver.reset_clock import (
    caputo_product_integrate,
    clock_quotient,
    cross_replicate_clock,
    estimate_alpha_clock,
    kuramoto_graph_rhs,
)


def _explicit_cross(y0: np.ndarray, yh: np.ndarray, y2h: np.ndarray) -> float:
    first = yh - y0
    second = y2h - y0
    numerator = 0.0
    denominator = 0.0
    for row in range(first.shape[0]):
        for column in range(first.shape[0]):
            if row == column:
                continue
            numerator += float(first[row] @ second[column])
            denominator += float(first[row] @ first[column])
    return numerator / denominator


class ResetClockClaims(unittest.TestCase):
    def test_product_integration_matches_appendix_formula(self) -> None:
        alpha = 0.5
        dt = 1.0
        trajectory = caputo_product_integrate(
            np.array([1.0]), lambda state: np.ones_like(state), alpha, dt, 2
        )[:, 0]
        exact = 1.0 + 2.0 * np.sqrt(np.arange(3, dtype=float)) / math.sqrt(math.pi)
        self.assertTrue(np.allclose(trajectory, exact, rtol=0.0, atol=1e-12))

    def test_affine_sensor_invariance_and_no_clipping(self) -> None:
        alpha = 0.7
        displacement = np.array([0.2, -0.1, 0.05])
        sensor = np.array([[1.0, -0.3, 0.2], [0.0, 1.4, 0.5]])
        offset = np.array([3.0, -1.0])
        y0 = offset
        yh = sensor @ displacement + offset
        y2h = sensor @ (2.0**alpha * displacement) + offset
        self.assertAlmostEqual(estimate_alpha_clock(y0, yh, y2h), alpha, places=12)

        scaled = -2.5 * np.vstack([y0, yh, y2h]) + np.array([4.0, -1.0])
        self.assertAlmostEqual(
            estimate_alpha_clock(scaled[0], scaled[1], scaled[2]),
            alpha,
            places=12,
        )
        self.assertEqual(estimate_alpha_clock(0.0, 1.0, 8.0), 3.0)
        self.assertTrue(math.isnan(estimate_alpha_clock(0.0, 1.0, -3.0)))
        self.assertTrue(math.isnan(estimate_alpha_clock(0.0, 1.0, 0.0)))
        self.assertTrue(math.isnan(clock_quotient([0.0], [1e-160], [1.0])))

    def test_cross_replicate_uses_only_distinct_replicates(self) -> None:
        y0 = np.zeros((2, 2))
        yh = np.array([[1.0, 0.0], [3.0, 0.5]])
        y2h = np.array([[10.0, 1.0], [2.0, -1.0]])
        quotient = cross_replicate_clock(y0, yh, y2h)
        self.assertAlmostEqual(quotient, _explicit_cross(y0, yh, y2h), places=12)

        first = yh - y0
        second = y2h - y0
        inclusive = float(np.sum(first @ second.T) / np.sum(first @ first.T))
        self.assertGreater(abs(quotient - inclusive), 0.1)

        clean = [
            np.vstack([row, row])
            for row in (
                np.array([0.2, -0.4]),
                np.array([1.0, 0.3]),
                np.array([1.7, 0.1]),
            )
        ]
        self.assertAlmostEqual(
            cross_replicate_clock(*clean),
            clock_quotient(clean[0][0], clean[1][0], clean[2][0]),
            places=12,
        )

    def test_directed_kuramoto_field(self) -> None:
        n_nodes = 10
        adjacency = topology("directed", n_nodes, seed=0)
        for node in range(n_nodes):
            self.assertEqual(adjacency[node, (node + 1) % n_nodes], 1.0)
            self.assertEqual(adjacency[node, (node + 3) % n_nodes], 0.35)
        self.assertEqual(int(np.count_nonzero(adjacency)), 20)

        state = np.linspace(-0.4, 0.5, n_nodes)
        omega = np.linspace(-0.2, 0.2, n_nodes)
        omega -= omega.mean()
        coupling = 0.8
        got = kuramoto_graph_rhs(state, omega, coupling, adjacency)
        degree = adjacency.sum(axis=1)
        phase_difference = state[None, :] - state[:, None]
        manual = (
            omega
            + coupling * np.sum(adjacency * np.sin(phase_difference), axis=1) / degree
        )
        self.assertTrue(np.allclose(got, manual))

    def test_invalid_solver_output_is_rejected(self) -> None:
        state = np.array([1.0])
        identity = lambda value: value
        for alpha, dt, n_steps in (
            (0.0, 0.1, 2),
            (1.2, 0.1, 2),
            (0.5, 0.0, 2),
            (0.5, 0.1, 0),
        ):
            with self.assertRaises(ValueError):
                caputo_product_integrate(state, identity, alpha, dt, n_steps)
        with self.assertRaises(ValueError):
            caputo_product_integrate(
                state, lambda value: np.array([np.nan]), 0.5, 0.1, 2
            )
        with self.assertRaises(FloatingPointError):
            caputo_product_integrate(
                np.array([0.0]), lambda value: np.array([1e308]), 0.5, 10.0, 1
            )
        self.assertTrue(math.isnan(estimate_alpha_clock([0.0], [np.nan], [1.0])))

    def test_decreasing_h_reduces_clock_error(self) -> None:
        alpha = 0.6
        rate = 1.3
        steps = 24
        errors = []
        for horizon in (0.08, 0.02, 0.005, 0.00125):
            trajectory = caputo_product_integrate(
                np.array([1.0]),
                lambda state, rate=rate: -rate * np.asarray(state, dtype=float),
                alpha,
                horizon / steps,
                2 * steps,
            )
            estimate = estimate_alpha_clock(
                trajectory[0], trajectory[steps], trajectory[2 * steps]
            )
            errors.append(abs(estimate - alpha))
        self.assertEqual(errors, sorted(errors, reverse=True))
        self.assertGreater(errors[0], errors[-1])
        self.assertLess(errors[-1], 0.02)

    def test_markov_boundary_uses_rk4(self) -> None:
        dt = 0.2
        state = np.array([0.7])

        def nonlinear(value: np.ndarray) -> np.ndarray:
            return np.sin(value) + value**2

        k1 = nonlinear(state)
        k2 = nonlinear(state + 0.5 * dt * k1)
        k3 = nonlinear(state + 0.5 * dt * k2)
        k4 = nonlinear(state + dt * k3)
        rk4 = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        euler = state + dt * k1
        step = caputo_product_integrate(state, nonlinear, 1.0, dt, 1)[1]
        self.assertTrue(np.allclose(step, rk4))
        self.assertGreater(float(np.max(np.abs(step - euler))), 1e-3)

        estimates = []
        for horizon in (0.2, 0.05, 0.0125):
            steps = 8
            trajectory = caputo_product_integrate(
                np.array([1.0]), lambda value: -value, 1.0, horizon / steps, 2 * steps
            )
            estimates.append(
                estimate_alpha_clock(
                    trajectory[0], trajectory[steps], trajectory[2 * steps]
                )
            )
        self.assertLess(estimates[0], estimates[1])
        self.assertLess(estimates[1], estimates[2])
        self.assertLess(abs(estimates[-1] - 1.0), 0.02)


class MittagLefflerClaims(unittest.TestCase):
    alpha = 0.6
    rate = 1.3

    def test_trajectory_approaches_exact_solution(self) -> None:
        def max_error(dt: float) -> float:
            n_steps = int(round(0.2 / dt))
            times = np.arange(n_steps + 1) * dt
            exact = ml_relaxation(times, self.alpha, [self.rate])[0]
            numerical = caputo_product_integrate(
                np.array([1.0]),
                lambda state, rate=self.rate: -rate * np.asarray(state, dtype=float),
                self.alpha,
                dt,
                n_steps,
            )[:, 0]
            return float(np.max(np.abs(numerical - exact)))

        coarse = max_error(0.02)
        fine = max_error(0.005)
        self.assertLess(fine, coarse)
        self.assertLess(fine, 1e-2)

    def test_second_term_coefficient(self) -> None:
        def coefficient_error(time: float) -> float:
            leading = -self.rate / gamma(1.0 + self.alpha)
            second = self.rate**2 / gamma(1.0 + 2.0 * self.alpha)
            value = float(ml_relaxation([time], self.alpha, [self.rate])[0, 0])
            measured = (value - 1.0 - leading * time**self.alpha) / time ** (
                2.0 * self.alpha
            )
            return abs(measured - second)

        self.assertLess(coefficient_error(1e-8), coefficient_error(1e-4))
        self.assertLess(coefficient_error(1e-8), 1e-4)

    def test_reset_clock_converges_and_passive_window_goes_to_one(self) -> None:
        errors = []
        for horizon in (0.08, 0.02, 0.005, 0.00125):
            triplet = ml_relaxation(
                [0.0, horizon, 2.0 * horizon], self.alpha, [self.rate]
            )[0]
            estimate = estimate_alpha_clock(
                float(triplet[0]), float(triplet[1]), float(triplet[2])
            )
            errors.append(abs(estimate - self.alpha))
        self.assertEqual(errors, sorted(errors, reverse=True))
        self.assertLess(errors[-1], 0.02)

        origin = 0.5
        horizon = 0.001
        passive = ml_relaxation(
            [origin, origin + horizon, origin + 2.0 * horizon], self.alpha, [self.rate]
        )[0]
        estimate = estimate_alpha_clock(
            float(passive[0]), float(passive[1]), float(passive[2])
        )
        self.assertLess(abs(estimate - 1.0), 0.01)
        self.assertGreater(abs(estimate - self.alpha), 0.2)

    def test_limit_does_not_depend_on_rate(self) -> None:
        gaps = []
        for horizon in (0.1, 0.01, 0.001):
            estimates = []
            for rate in (0.4, 2.5):
                triplet = ml_relaxation(
                    [0.0, horizon, 2.0 * horizon], self.alpha, [rate]
                )[0]
                estimates.append(
                    estimate_alpha_clock(
                        float(triplet[0]), float(triplet[1]), float(triplet[2])
                    )
                )
            gaps.append(abs(estimates[0] - estimates[1]))
        self.assertGreater(gaps[0], gaps[1])
        self.assertGreater(gaps[1], gaps[2])
        self.assertLess(max(abs(item - self.alpha) for item in estimates), 0.03)


if __name__ == "__main__":
    unittest.main()
