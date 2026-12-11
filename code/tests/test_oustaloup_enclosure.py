"""Sanity checks for formulas used in the continuous enclosure.

The proof is the interval-cell coverage, interpolation remainder and zero-tail
inequality, not these finite off-grid checks.
"""

import importlib.util
import sys
from pathlib import Path
import numpy as np
import mpmath as mp
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[2] / "code"
sys.path.insert(0, str(ROOT))
from solver.oustaloup_enclosure import (
    poles_residues,
    continuous_constants,
    ivnum,
    upper,
    lower,
)


def direct(alpha, lo, hi):
    n = 2 * ((2 * (hi - lo) - 1) // 2) + 1
    wb, wh = mp.mpf(10) ** lo, mp.mpf(10) ** hi
    p = [wb * (wh / wb) ** ((i + (1 - alpha) / 2) / n) for i in range(n)]
    z = [wb * (wh / wb) ** ((i + (1 + alpha) / 2) / n) for i in range(n)]
    c = [
        wh ** (-alpha)
        * mp.fprod(zj - pi for zj in z)
        / mp.fprod(pj - pi for j, pj in enumerate(p) if j != i)
        for i, pi in enumerate(p)
    ]
    return p + [wh], c + [wh ** (1 - alpha)]


def test_interlacing_positive_residues_and_log_derivatives():
    mp.iv.dps = 35
    with mp.workdps(70):
        alpha = mp.mpf(".7")
        p, c, g, gp, k, n = poles_residues(ivnum(".7"), -1, 7)
        pp, cc = direct(alpha, -1, 7)
        assert n == 15 and len(c) == 16
        for i in range(len(c)):
            assert lower(c[i]) > 0
            assert mp.mpf(lower(c[i])) < cc[i] < mp.mpf(upper(c[i]))
            assert mp.mpf(lower(p[i])) < pp[i] < mp.mpf(upper(p[i]))
            gg = mp.diff(lambda a: mp.log(direct(a, -1, 7)[1][i]), alpha)
            ggp = mp.diff(lambda a: mp.log(direct(a, -1, 7)[1][i]), alpha, 2)
            assert mp.mpf(lower(g[i])) <= gg <= mp.mpf(upper(g[i]))
            assert mp.mpf(lower(gp[i])) <= ggp <= mp.mpf(upper(gp[i]))


def test_coarse_enclosure_covers_nonvertex_values_and_zero_tail():
    # Deliberately coarse cells make this cheap. Their remainder is retained.
    hs = np.array([0.0001, 0.0004])
    bh, ds, mn, meta = continuous_constants(
        -1, 5, 0.00256, hs, alpha_cells=3, qstep=0.5, tmin="1e-8", dps=35
    )
    assert mn > 0 and meta["positive_modes"] == 12
    assert all(x["interpolation_remainder"] > 0 for x in meta["D"])
    rng = np.random.default_rng(723)
    with mp.workdps(45):
        for _ in range(60):
            a = mp.mpf(str(rng.uniform(0.55, 0.85)))
            t = mp.mpf(str(10 ** rng.uniform(-16, np.log10(0.00256))))
            p, c = direct(a, -1, 5)
            k = sum(ci * mp.exp(-pi * t) for pi, ci in zip(p, c))
            assert k * mp.gamma(a) * t ** (1 - a) <= bh
            integ = sum(ci * (-mp.expm1(-pi * t)) / pi for pi, ci in zip(p, c))
            for h, d in zip(hs, ds):
                if t <= 4 * h:
                    err = (
                        mp.gamma(1 + a)
                        * abs(integ - t**a / mp.gamma(1 + a))
                        / max(t, mp.mpf(str(h))) ** a
                    )
                    assert err <= d
