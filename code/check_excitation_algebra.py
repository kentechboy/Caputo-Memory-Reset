"""Focused numerical checks of the algebraic excitation consequence."""

from pathlib import Path
import json
import math
import numpy as np
from scipy.special import gamma

rng = np.random.default_rng(20261206)
checks = 0
eligible_sequences = 0
max_derivative_error = 0.0
max_root_residual = 0.0
for _ in range(500):
    amin, amax = 0.55, 0.85
    h = 10 ** rng.uniform(-5, -3)
    H = 4 * h
    c = rng.uniform(0.5, 2)
    Mg = rng.uniform(0.01, 1)
    V = rng.uniform(0.2, 2)
    g = rng.uniform(0.2, 0.9) * c * V
    G = rng.uniform(0.1, 1) * c * Mg
    L = rng.uniform(0.01, 0.3)
    b = 1.001
    D = 0.001
    ex = 1e-5
    theta = 0.002
    pre = rng.uniform(0, 1)
    m = 1e-10
    tau = 0.001 * h
    r = rng.uniform(0.5, 2)
    ud = ((r - ex) * gamma(1 + amin) / (b * H**amin) - Mg - theta * pre) / V
    uv = G / g
    if ud <= uv * 1.02:
        continue
    us = np.linspace(uv + 0.02 * (ud - uv), uv + 0.9 * (ud - uv), 12)
    J = b * b * gamma(1 + amin) / gamma(1 + 2 * amin) * (4 * h) ** amin
    A = c * (D + L * J)
    B = (
        c * b * (theta * pre + L * ex)
        + c * L * theta * pre * J
        + gamma(1 + amax) * m / h**amax
    )

    def eps(u):
        return tau / h + (A * (Mg + u * V) + B) / (g * u - G)

    ee = np.array([eps(u) for u in us])
    assert np.all(np.diff(ee) <= 1e-14)
    for u in us:
        delta_u = (u - uv) * 1e-5
        num = (eps(u + delta_u) - eps(u - delta_u)) / (2 * delta_u)
        exact = -(A * (V * G + g * Mg) + g * B) / (g * u - G) ** 2
        err = abs(num - exact) / max(abs(exact), 1e-30)
        max_derivative_error = max(max_derivative_error, err)
        assert err < 2e-7
        dom = ex + (Mg + u * V + theta * pre) * b * H**amin / gamma(1 + amin)
        assert dom < r
        checks += 1
    ds = []
    rs = []
    for u, e in zip(us, ee):
        q = ((1 + e) / (1 - e)) ** 2 * 4 ** (-0.10)
        if e >= 1 or q >= 1:
            continue
        B1 = (1 - e) * (g * u - G) * h**amax / gamma(1 + amax)
        B4 = B1 * 4**amax
        d = (
            (1 - q)
            * B1
            * B4
            / (2 * (B1 + B4 + math.sqrt((B4 - B1) ** 2 + 4 * q * B1 * B4)))
        )
        res = abs((1 - 4 * d / B1) * (1 - 4 * d / B4) - q)
        max_root_residual = max(max_root_residual, res)
        assert res < 1e-14
        ds.append(d)
        rs.append(max(1, math.ceil(1e-8 / d**2)))
    if len(ds) > 1:
        assert np.all(np.diff(ds) > 0)
        assert np.all(np.diff(rs) <= 0)
        eligible_sequences += 1
out = {
    "random_classes": 500,
    "derivative_and_domain_checks": checks,
    "eligible_monotone_sequences": eligible_sequences,
    "max_relative_derivative_difference": max_derivative_error,
    "max_quadratic_root_residual": max_root_residual,
    "scope": "Algebraic consistency checks for the excitation corollary, not a new nonlinear simulation campaign.",
}
print(json.dumps(out, indent=2))
