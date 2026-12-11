"""Focused checks of the new finite-budget contract, not the legacy gates."""

import unittest
from dataclasses import replace
import numpy as np
from scipy.special import gamma
from solver.guaranteed_return import Bounds, design, sufficient_repetitions, infer


class GuaranteedReturnTest(unittest.TestCase):
    def setUp(self):
        self.b = Bounds((0.55, 0.85), 0.9534, 0.4067, 0.852, 1.0)
        self.plan = design(1e-5 * 2.0 ** np.arange(9), self.b)

    def test_budget_and_both_prior_endpoints(self):
        p = self.plan
        R = sufficient_repetitions(1e-4, p)
        delta = 1e-4 * np.sqrt(p["chi2_quantile"] / R)
        self.assertLessEqual(delta, p["delta_limit"])
        # Exhaustive corners of the observation-error ball for scalar outputs,
        # plus opposite clean response-envelope endpoints at the two times.
        for alpha in self.b.prior:
            for s1 in (-1.0, 1.0):
                for s4 in (-1.0, 1.0):
                    clean = np.array(
                        [
                            0.0,
                            (1 + s1 * p["epsilon"])
                            * self.b.a0
                            * p["lag"] ** alpha
                            / gamma(1 + alpha),
                            (1 + s4 * p["epsilon"])
                            * self.b.a0
                            * (4 * p["lag"]) ** alpha
                            / gamma(1 + alpha),
                        ]
                    )
                    for bits in range(8):
                        noise = np.array(
                            [delta if bits & (1 << j) else -delta for j in range(3)]
                        )
                        mid, lo, hi, ret = infer(
                            (clean + noise)[None, :, None],
                            delta,
                            p["epsilon"],
                            self.b.prior,
                            0.1,
                        )
                        self.assertTrue(ret[0])
                        self.assertLessEqual(lo[0], alpha + 1e-14)
                        self.assertGreaterEqual(hi[0], alpha - 1e-14)
                        self.assertLessEqual(abs(mid[0] - alpha), 0.05 + 1e-14)

    def test_hidden_leading_direction(self):
        self.assertEqual(design([0.001], replace(self.b, a0=0.0))["chosen"], -1)

    def test_failed_ball_is_inconclusive(self):
        self.assertEqual(design([0.001], replace(self.b, radius=0.001))["chosen"], -1)

    def test_invalid_inputs(self):
        for kwargs in ({"L": -1}, {"modes": 0}, {"rate_min": -1}):
            with self.assertRaises(ValueError):
                design([0.001], replace(self.b, **kwargs))
        with self.assertRaises(ValueError):
            sufficient_repetitions(-1.0, self.plan)
        for kwargs in ({"radius": float("inf")}, {"rate_max": float("inf")}):
            with self.assertRaises(ValueError):
                design([0.001], replace(self.b, **kwargs))
        valid = np.ones((2, 3, 1))
        for d, e, prior, w in [
            (-1.0, 0.01, (0.55, 0.85), 0.1),
            (0.01, 1.0, (0.55, 0.85), 0.1),
            (0.01, 0.01, (0.85, 0.55), 0.1),
            (0.01, 0.01, (0.55, 0.85), -0.1),
        ]:
            with self.assertRaises(ValueError):
                infer(valid, d, e, prior, w)
        with self.assertRaises(ValueError):
            infer(np.ones((2, 4, 1)), 0.01, 0.01, (0.55, 0.85), 0.1)


if __name__ == "__main__":
    unittest.main()
