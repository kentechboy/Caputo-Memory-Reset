"""Legacy operating-trajectory generator and exploratory partial-retention study.

The sampled global prehistory boxes in this program do not prove confinement
for the entire class. Its partial-retention certification counts and ideal-
Caputo attractor interpretation are not manuscript claims. Experiment44 uses
only the saved operating-state coordinates and recomputes local acquisition
after complete clearing. The archived noise-free input/clearing control is
used separately with its actual retained fraction.
"""

from pathlib import Path
from dataclasses import replace
import sys
import os
import math
import time
import json
import importlib.util
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "e35", ROOT / "experiments" / "35_guaranteed_coupled.py"
)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
from solver.guaranteed_return import Bounds, design, sufficient_repetitions, infer
from solver.calibrated_window import completed_rates
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()

SEED = 2026120303
SIGMA = 1e-4
DRAWS = 500
MU = (0.95, 1.05)
MU0 = 1.0
ALPHAS = [0.85, 0.90]
PRIOR = (0.75, 0.95)
WIDTH = 0.10
THETA = 0.002
EX = 2e-4
MISMATCH = 1e-7
LAGS = 1e-5 * 2.0 ** np.arange(9)
MENU = [
    (r, H, tau)
    for tau in (1e-6, 1e-7)
    for r in (0.02, 0.05, 0.1, 0.2)
    for H in (0.00256, 0.0128)
]
NPTS = 60
T_PRE = 40.0
# X39_RIGOROUS=1: interval-arithmetic class bounds over the box enclosing each ball and the
# whole mu interval, M_pre over one declared box enclosing the orbits of all prior orders and mu (margin 0.1),
# and Monte Carlo at mu = 0.95, 1.00 and 1.05.
RIGOROUS = os.environ.get("X39_RIGOROUS", "0") == "1"
TAG = "_rigorous" if RIGOROUS else ""


def imul(a, b):
    p = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (min(p), max(p))


def isq(a):
    lo, hi = a
    if lo <= 0 <= hi:
        return (0.0, max(lo * lo, hi * hi))
    return (min(lo * lo, hi * hi), max(lo * lo, hi * hi))


def iabs(a):
    return max(abs(a[0]), abs(a[1]))


def box_bounds(b1, b2):
    # rigorous bounds of ||f|| and ||Df||_2 (via Frobenius) over box b1 x b2 and mu in MU
    m = MU
    one_minus = (1 - isq(b1)[1], 1 - isq(b1)[0])
    f2 = imul(m, imul(one_minus, b2))
    f2 = (f2[0] - b1[1], f2[1] - b1[0])
    M = math.hypot(iabs(b2), iabs(f2))
    j21 = imul(m, imul(b1, b2))
    j21 = (-1 - 2 * j21[1], -1 - 2 * j21[0])
    j22 = imul(m, one_minus)
    L = math.sqrt(1 + iabs(j21) ** 2 + iabs(j22) ** 2)
    return M * (1 + 1e-12), L * (1 + 1e-12)


def field(x, mu):
    return np.array([x[1], mu * (1 - x[0] ** 2) * x[1] - x[0]])


def jac(x, mu):
    return np.array([[0.0, 1.0], [-1 - 2 * mu * x[0] * x[1], mu * (1 - x[0] ** 2)]])


def evolve(alpha, mu=MU0):
    rates, w = completed_rates(alpha, 256, 1e-4, 1e8)
    n = len(rates)
    x0 = np.array([2.0, 0.0])

    def rhs(t, U):
        u = U.reshape(n, 2)
        x = x0 + u.sum(0)
        return (-rates[:, None] * u + w[:, None] * field(x, mu)).ravel()

    def jc(t, U):
        x = x0 + U.reshape(n, 2).sum(0)
        jf = jac(x, mu)
        j = np.kron(w[:, None] * np.ones((1, n)), jf)
        j[np.arange(2 * n), np.arange(2 * n)] -= np.repeat(rates, 2)
        return j

    ts = np.linspace(0, T_PRE, 4001)
    sol = solve_ivp(
        rhs,
        (0, T_PRE),
        np.zeros(2 * n),
        t_eval=ts,
        method="BDF",
        jac=jc,
        rtol=1e-7,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    U = sol.y.T.reshape(len(ts), n, 2)
    X = x0 + U.sum(1)
    return ts, X, U, rates, w


def declared_box():
    # One box for every admissible order and mu: extrema of orbits simulated at five orders across
    # the prior and three mu, with margin 0.1.  It does not depend on the generating order.
    rows = []
    for a in (0.75, 0.80, 0.85, 0.90, 0.95):
        for mu in (MU[0], MU0, MU[1]):
            X = evolve(a, mu)[1]
            rows.append(
                dict(
                    alpha=a,
                    mu=mu,
                    x1_min=X[:, 0].min(),
                    x1_max=X[:, 0].max(),
                    x2_min=X[:, 1].min(),
                    x2_max=X[:, 1].max(),
                )
            )
    lo = [min(r_[k] for r_ in rows) - 0.1 for k in ("x1_min", "x2_min")]
    hi = [max(r_[k] for r_ in rows) + 0.1 for k in ("x1_max", "x2_max")]
    b1, b2 = (lo[0], hi[0]), (lo[1], hi[1])
    M = box_bounds(b1, b2)[0]
    e.write_csv("exp39_declared_box.csv", rows)
    print("BOX", b1, b2, "Mpre", M, flush=True)
    return M


def class_bounds(xbar, r, C):
    if RIGOROUS:
        M, L = box_bounds((xbar[0] - r, xbar[0] + r), (xbar[1] - r, xbar[1] + r))
        v = [float((C @ field(xbar, mu))[0]) for mu in MU]  # C f is affine in mu
        a0 = 0.0 if v[0] * v[1] <= 0 else min(abs(v[0]), abs(v[1]))
        return M, L, a0, float(np.linalg.norm(C, 2))
    # bounds over the closed ball of radius r about xbar and mu in MU (vertices + grid)
    ang = np.linspace(0, 2 * np.pi, 73)
    rad = np.linspace(0, r, 7)
    pts = np.array(
        [xbar + q * np.array([math.cos(a), math.sin(a)]) for q in rad for a in ang]
    )
    M = max(np.linalg.norm(field(p, mu)) for p in pts for mu in MU)
    L = max(np.linalg.norm(jac(p, mu), 2) for p in pts for mu in MU)
    # This sampled estimate is exploratory; it is not an interval enclosure.
    M *= 1.02
    L *= 1.02
    a0 = min(np.linalg.norm(C @ field(xbar, mu)) for mu in np.linspace(*MU, 11))
    return M, L, a0, float(np.linalg.norm(C, 2))


def response(alpha, xstar, inherited, rates, w, tau, times, mu):
    n = len(rates)

    def rhs(t, s):
        u = s[:-2].reshape(n, 2)
        x = xstar + u.sum(0)
        return np.r_[
            (-rates[:, None] * (u + inherited) + w[:, None] * field(x, mu)).ravel(),
            (x - s[-2:]) / tau,
        ]

    def jc(t, s):
        x = xstar + s[:-2].reshape(n, 2).sum(0)
        jf = jac(x, mu)
        j = np.zeros((2 * n + 2, 2 * n + 2))
        j[:-2, :-2] = np.kron(w[:, None] * np.ones((1, n)), jf)
        j[np.arange(2 * n), np.arange(2 * n)] -= np.repeat(rates, 2)
        j[-2:, :-2] = np.tile(np.eye(2), (1, n)) / tau
        j[-2:, -2:] = -np.eye(2) / tau
        return j

    sol = solve_ivp(
        rhs,
        (0, float(times[-1])),
        np.r_[np.zeros(2 * n), xstar],
        t_eval=times,
        method="BDF",
        jac=jc,
        rtol=2e-9,
        atol=2e-12,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return xstar + sol.y[:-2].T.reshape(len(times), n, 2).sum(1), sol.y[-2:].T


def main():
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    rows = []
    mc = []
    M_BOX = declared_box() if RIGOROUS else None
    for alpha in ALPHAS:
        ts, X, U, rates, w = evolve(alpha)
        Mpre = max(np.linalg.norm(field(x, MU0)) for x in X) * 1.05
        if RIGOROUS:
            Mpre = M_BOX
        # last period: from the last two upward zero crossings of x2 after T_PRE/2
        zc = [i for i in range(len(ts) // 2, len(ts) - 1) if X[i, 1] < 0 <= X[i + 1, 1]]
        i0, i1 = zc[-2], zc[-1]
        period = ts[i1] - ts[i0]
        idx = np.linspace(i0, i1, NPTS, endpoint=False).astype(int)
        print(
            "EVOLVED",
            alpha,
            "period",
            round(period, 3),
            "amp",
            round(float(np.max(np.abs(X[i0:i1, 0]))), 3),
            "Mpre",
            round(Mpre, 3),
            round(time.perf_counter() - t0, 1),
            flush=True,
        )
        for Cname, C in (
            ("velocity", np.array([[0.0, 1.0]])),
            ("position", np.array([[1.0, 0.0]])),
        ):
            for j, i in enumerate(idx):
                xbar = X[i]
                best = None
                for r, H, tau in MENU:
                    M, L, a0, c = class_bounds(xbar, r, C)
                    if a0 <= 0:
                        continue
                    b = Bounds(
                        PRIOR,
                        M,
                        L,
                        a0,
                        c,
                        radius=r,
                        horizon=H,
                        restoration=EX,
                        M_pre=Mpre,
                        retained=THETA,
                        sensor_time=tau,
                        sensor_mismatch=MISMATCH,
                    )
                    lags = LAGS[4 * LAGS <= H]
                    try:
                        p = design(lags, b, WIDTH, 0.05, 1)
                    except ValueError:
                        continue
                    if p["chosen"] < 0:
                        continue
                    R = sufficient_repetitions(SIGMA, p)
                    if best is None or R < best[0]:
                        best = (R, r, H, tau, M, L, a0, p)
                M0, L0, a00, _ = class_bounds(xbar, 0.05, C)
                row = dict(
                    alpha=alpha,
                    observation=Cname,
                    point=j,
                    phase=float((ts[i] - ts[i0]) / period),
                    x1=xbar[0],
                    x2=xbar[1],
                    a0=a00,
                    L_local=L0,
                    certified=best is not None,
                )
                if best:
                    R, r, H, tau, M, L, a0, p = best
                    row.update(
                        R_suff=R,
                        radius=r,
                        horizon=H,
                        sensor_time=tau,
                        lag=p["lag"],
                        epsilon=p["epsilon"],
                        lag_times_L_pow=p["lag"] * L ** (1 / alpha),
                        M=M,
                        L=L,
                    )
                rows.append(row)
                # Subsample operating points to limit repeated trajectory integrations.
                if best and j % 6 == 0:
                    R, r, H, tau, M, L, a0, p = best
                    h = p["lag"]
                    times = np.r_[0.0, h, 4 * h]
                    times_full = np.unique(np.r_[0.0, np.geomspace(h, 4 * h, 30)])
                    inh = THETA * U[i]  # retained registers (w_k z_k)
                    for mu in ((MU[0], MU0, MU[1]) if RIGOROUS else (MU0,)):
                        outs = []
                        worst = 0.0
                        for pool, off in enumerate(e.OFFSETS):
                            xs, s = response(
                                alpha,
                                xbar + EX * off,
                                inh,
                                rates,
                                w,
                                tau,
                                times_full,
                                mu,
                            )
                            m = MISMATCH * (pool - 2) / 2
                            y = s @ C.T + np.exp(-times_full[:, None] / tau) * m
                            lead = C @ field(xbar, mu) / gamma(1 + alpha)
                            take = times_full >= h * (1 - 1e-12)
                            rel = np.linalg.norm(
                                y[take]
                                - y[0]
                                - times_full[take, None] ** alpha * lead[None],
                                axis=1,
                            ) / (np.linalg.norm(lead) * times_full[take] ** alpha)
                            worst = max(worst, float(rel.max()))
                            outs.append(y[np.searchsorted(times_full, times)])
                        outs = np.array(outs)
                        for frac in (0.5, 1.0):
                            Rf = max(1, math.ceil(frac * R))
                            mean, _ = e.exact_cyclic_mean(outs, Rf)
                            delta = (
                                SIGMA / math.sqrt(Rf) * math.sqrt(p["chi2_quantile"])
                            )
                            meas = mean[None] + SIGMA / math.sqrt(Rf) * rng.normal(
                                size=(DRAWS, 3, 1)
                            )
                            est, lo, hi, ret = infer(
                                meas, delta, p["epsilon"], PRIOR, WIDTH
                            )
                            cov = (lo <= alpha) & (alpha <= hi)
                            joint = ret & cov & ((hi - lo) <= WIDTH + 1e-12)
                            mc.append(
                                dict(
                                    alpha=alpha,
                                    observation=Cname,
                                    point=j,
                                    R_suff=R,
                                    fraction=frac,
                                    R=Rf,
                                    draws=DRAWS,
                                    returned=int(ret.sum()),
                                    joint_success=int(joint.sum()),
                                    exclusions=int((ret & ~cov).sum()),
                                    realized_over_allowance=worst / p["epsilon"],
                                    mu=mu,
                                )
                            )
            print(
                "POINTS",
                alpha,
                Cname,
                sum(
                    r_["certified"]
                    for r_ in rows
                    if r_["alpha"] == alpha and r_["observation"] == Cname
                ),
                "/",
                NPTS,
                round(time.perf_counter() - t0, 1),
                flush=True,
            )
    e.write_csv(f"exp39_points{TAG}.csv", rows)
    e.write_csv(f"exp39_montecarlo{TAG}.csv", mc)
    print("FINISHED", round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    main()
