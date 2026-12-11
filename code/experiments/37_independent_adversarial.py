"""Test response allowances using extreme preparations and random state offsets.

The tests supplement the analytical response and repetition-count results;
sampled trajectories do not enclose the continuous-time solution."""

from pathlib import Path
from dataclasses import replace
import sys
import os
import json
import math
import csv
import time
import itertools
import importlib.util
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "e35", ROOT / "experiments" / "35_guaranteed_coupled.py"
)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
spec = importlib.util.spec_from_file_location(
    "e36", ROOT / "experiments" / "36_remedy_validation.py"
)
e36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e36)
from solver.guaranteed_return import design, sufficient_repetitions, infer
from solver.calibrated_window import completed_rates
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()

SEED = 2026120301
SIGMA = 1e-4
DRAWS = 400
POOL = 300
BASE = e36.BASE
DESIGNS = [  # name, case changes, radius, horizon, width
    ("baseline", {}, 0.12, 0.0128, 0.10),
    ("feedback_2x", dict(strength=2.0), 0.12, 0.0128, 0.10),
    ("feedback_4x_local_fast", dict(strength=4.0, tau=1e-7), 0.04, 0.00256, 0.10),
]
ORDERS = [0.55, 0.70, 0.85]
KEYS = ["U", "k", "nu", "b", "lam", "g"]


def integrate(alpha, p, tau, xstar, inherited, times):
    rates, w = completed_rates(alpha, 256, 1e-4, 1e8)
    n = len(rates)
    inh = inherited(rates, w)

    def rhs(t, s):
        u = s[:-2].reshape(n, 2)
        x = xstar + u.sum(axis=0)
        return np.r_[
            (-rates[:, None] * (u + inh) + w[:, None] * e.field(x, p)).ravel(),
            (x - s[-2:]) / tau,
        ]

    def jac(t, s):
        x = xstar + s[:-2].reshape(n, 2).sum(axis=0)
        jf = e.field_jac(x, p)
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
        jac=jac,
        rtol=2e-9,
        atol=2e-12,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[-2:].T  # sensor state, before mismatch


def registers(theta, direction, profile=None):
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)

    def f(rates, w):
        pr = np.ones_like(rates) if profile is None else profile(rates)
        return (
            theta * w[:, None] / rates[:, None] * pr[:, None] * d[None, :]
        )  # w_k z_k, ||z_k|| <= theta/r_k

    return f


def rel_error(out, times, take, alpha, lead, C, mismatch_vec, tau):
    y = out @ C.T + np.exp(-times[:, None] / tau) * mismatch_vec[None, :]
    d = y[take] - y[0]
    target = times[take, None] ** alpha * lead[None, :]
    return float(
        np.max(
            np.linalg.norm(d - target, axis=1)
            / (np.linalg.norm(lead) * times[take] ** alpha)
        )
    )


def corner_params(strength):
    rr = e.ranges(strength)
    for bits in itertools.product((0, 1), repeat=6):
        yield {k: rr[k][b] for k, b in zip(KEYS, bits)}


def main():
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    adv_rows, trial_rows = [], []
    for name, ch, radius, H, w in DESIGNS:
        if os.environ.get("X37_DESIGN") and name != os.environ["X37_DESIGN"]:
            continue
        case = dict(BASE, **ch, name=name)
        b, lags, plan = e36.plan_for(case, radius, H, w)
        h = plan["lag"]
        eps = plan["epsilon"]
        Rs = sufficient_repetitions(SIGMA, plan)
        C = np.asarray(case["C"], float)
        ex, theta, tau, mbar = (
            case["restoration"],
            case["retained"],
            case["tau"],
            case["mismatch"],
        )
        times = np.unique(np.r_[0.0, np.geomspace(h, 4 * h, 40)])
        take = times >= h * (1 - 1e-12)
        print("DESIGN", name, "h", h, "eps", round(eps, 5), "R", Rs, flush=True)
        for alpha in ORDERS:
            if (
                os.environ.get("X37_ALPHA")
                and abs(alpha - float(os.environ["X37_ALPHA"])) > 1e-9
            ):
                continue
            rng = np.random.default_rng(
                [SEED, DESIGNS.index((name, ch, radius, H, w)), int(round(alpha * 100))]
            )
            worst = (-1, None)
            offsets = [np.array(v) * ex for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            regdirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            for p in corner_params(case["strength"]):
                lead = C @ e.field(e.XBAR, p) / math.gamma(1 + alpha)
                for off in offsets:
                    for rd in regdirs:
                        out = integrate(
                            alpha, p, tau, e.XBAR + off, registers(theta, rd), times
                        )
                        for sgn in (1, -1):
                            r = rel_error(
                                out,
                                times,
                                take,
                                alpha,
                                lead,
                                C,
                                sgn * mbar * np.ones(len(C)) / math.sqrt(len(C)),
                                tau,
                            )
                            if r > worst[0]:
                                worst = (
                                    r,
                                    dict(p=p, off=off.tolist(), reg=rd, sgn=sgn),
                                )
            # slow-mode-heavy and fast-mode-heavy register profiles at the worst vertex
            wp = worst[1]
            for prof_name, prof in (
                ("slow", lambda r: (r < 1 / h).astype(float)),
                ("fast", lambda r: (r >= 1 / h).astype(float)),
            ):
                p = wp["p"]
                lead = C @ e.field(e.XBAR, p) / math.gamma(1 + alpha)
                out = integrate(
                    alpha,
                    p,
                    tau,
                    e.XBAR + np.array(wp["off"]),
                    registers(theta, wp["reg"], prof),
                    times,
                )
                r = rel_error(
                    out,
                    times,
                    take,
                    alpha,
                    lead,
                    C,
                    wp["sgn"] * mbar * np.ones(len(C)) / math.sqrt(len(C)),
                    tau,
                )
                if r > worst[0]:
                    worst = (r, dict(wp, profile=prof_name))
            adv_rows.append(
                dict(
                    design=name,
                    alpha=alpha,
                    lag=h,
                    epsilon=eps,
                    max_realized=worst[0],
                    ratio=worst[0] / eps,
                    vertices=64 * 16 * 2 + 2,
                    worst=json.dumps(worst[1]),
                )
            )
            print(
                "ADV",
                name,
                alpha,
                "ratio",
                round(worst[0] / eps, 4),
                round(time.perf_counter() - t0, 1),
                flush=True,
            )

            rr = e.ranges(case["strength"])
            for cset in range(2):
                p = {k: rng.uniform(*rr[k]) for k in KEYS}
                lead = C @ e.field(e.XBAR, p) / math.gamma(1 + alpha)
                pool = []
                ratios = []
                for _ in range(POOL):
                    v = rng.normal(size=2)
                    off = ex * v / np.linalg.norm(v) * rng.uniform() ** 0.5
                    th = theta * rng.uniform()
                    prof = rng.uniform(0.0, 1.0, size=256 + 1)
                    tau_s = rng.uniform(0.1, 1.0) * tau
                    out = integrate(
                        alpha,
                        p,
                        tau_s,
                        e.XBAR + off,
                        registers(
                            th, rng.normal(size=2), lambda r, pr=prof: pr[: len(r)]
                        ),
                        np.r_[0.0, h, 4 * h],
                    )
                    m = mbar * rng.uniform(-1, 1) * np.ones(len(C)) / math.sqrt(len(C))
                    y = (
                        out @ C.T
                        + np.exp(-np.r_[0.0, h, 4 * h][:, None] / tau_s) * m[None, :]
                    )
                    pool.append(y)
                pool = np.array(pool)  # POOL x 3 x p
                for frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
                    R = max(1, math.ceil(frac * Rs))
                    delta = SIGMA / math.sqrt(R) * math.sqrt(plan["chi2_quantile"])
                    idx_mean = np.empty((DRAWS, 3, len(C)))
                    for dd in range(DRAWS):  # each repetition draws its own preparation
                        cnt = np.bincount(rng.integers(0, POOL, R), minlength=POOL)
                        idx_mean[dd] = np.einsum("r,rtp->tp", cnt, pool) / R
                    for noise in ("gauss", "t3", "laplace", "ar1_0.3", "sigma_est30"):
                        if noise == "gauss" or noise == "sigma_est30":
                            z = rng.normal(size=(DRAWS, 3, len(C)))
                        elif (
                            noise == "t3"
                        ):  # mean of R t3 variables, scaled to unit variance per draw
                            z = (
                                (
                                    rng.standard_t(
                                        3, size=(DRAWS, 3, len(C), min(R, 2000))
                                    ).sum(-1)
                                    / math.sqrt(3 * min(R, 2000))
                                )
                                if R > 1
                                else rng.standard_t(3, size=(DRAWS, 3, len(C)))
                                / math.sqrt(3)
                            )
                        elif noise == "laplace":
                            z = rng.laplace(
                                scale=1 / math.sqrt(2),
                                size=(DRAWS, 3, len(C), min(R, 2000)),
                            ).sum(-1) / math.sqrt(min(R, 2000))
                        else:  # AR(1) across repetitions: variance of the mean inflated exactly
                            rho = 0.3
                            infl = (1 + rho) / (1 - rho) - 2 * rho * (1 - rho**R) / (
                                R * (1 - rho) ** 2
                            )
                            z = rng.normal(size=(DRAWS, 3, len(C))) * math.sqrt(infl)
                        meas = idx_mean + SIGMA / math.sqrt(R) * z
                        dl = delta
                        if noise == "sigma_est30":
                            s_hat = SIGMA * np.sqrt(
                                rng.chisquare(30 * len(C), size=DRAWS) / (30 * len(C))
                            )
                            dl = s_hat / math.sqrt(R) * math.sqrt(plan["chi2_quantile"])
                            res = [
                                infer(
                                    meas[i : i + 1], float(dl[i]), eps, case["prior"], w
                                )
                                for i in range(DRAWS)
                            ]
                            est = np.array([r[0][0] for r in res])
                            lo = np.array([r[1][0] for r in res])
                            hi = np.array([r[2][0] for r in res])
                            ret = np.array([r[3][0] for r in res])
                        else:
                            est, lo, hi, ret = infer(meas, dl, eps, case["prior"], w)
                        cov = (lo <= alpha) & (alpha <= hi)
                        joint = ret & cov & ((hi - lo) <= w + 1e-12)
                        trial_rows.append(
                            dict(
                                design=name,
                                alpha=alpha,
                                coefficient_set=cset,
                                R_sufficient=Rs,
                                fraction=frac,
                                R=R,
                                noise=noise,
                                draws=DRAWS,
                                returned=int(ret.sum()),
                                joint_success=int(joint.sum()),
                                exclusions=int((ret & ~cov).sum()),
                            )
                        )
                print(
                    "IND",
                    name,
                    alpha,
                    cset,
                    round(time.perf_counter() - t0, 1),
                    flush=True,
                )
    suf = os.environ.get("X37_SUFFIX", "")
    e.write_csv(f"exp37_adversarial{suf}.csv", adv_rows)
    e.write_csv(f"exp37_independent{suf}.csv", trial_rows)
    print("FINISHED", round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    main()
