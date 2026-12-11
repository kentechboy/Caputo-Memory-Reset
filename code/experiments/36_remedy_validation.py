"""Test acquisition designs with changed sensing, restoration and local domains.

Each design is selected before simulating its response. The model and noise
assumptions are those of experiment 35."""

from pathlib import Path
from dataclasses import replace, asdict
import sys
import json
import math
import csv
import time
import hashlib
import importlib.util
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "e35", ROOT / "experiments" / "35_guaranteed_coupled.py"
)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
from solver.guaranteed_return import Bounds, design, sufficient_repetitions, infer
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()

SEED = 2026120201
DRAWS = 750
SIGMA = 1e-4
LAGS = e.LAGS
PARAMS = ["middle", "corner_low", "corner_high"]


def class_bounds(case, radius=0.12):
    """Same construction as experiment 35, with the domain radius as an input."""
    rr = e.ranges(case["strength"], case.get("loose", False))
    r = radius
    x, y = e.XBAR
    f1lo = (
        rr["U"][0]
        - rr["k"][1] * (x + r)
        - rr["nu"][1] * (x + r) ** 3
        + rr["b"][0] * (y - r)
    )
    f1hi = (
        rr["U"][1]
        - rr["k"][0] * (x - r)
        - rr["nu"][0] * (x - r) ** 3
        + rr["b"][1] * (y + r)
    )
    M = math.hypot(max(abs(f1lo), abs(f1hi)), r * (rr["g"][1] + rr["lam"][1]))
    L = math.sqrt(
        (rr["k"][1] + 3 * rr["nu"][1] * (x + r) ** 2) ** 2
        + rr["b"][1] ** 2
        + rr["g"][1] ** 2
        + rr["lam"][1] ** 2
    )
    fstarlo = rr["U"][0] - rr["k"][1] * x - rr["nu"][1] * x**3 + rr["b"][0] * y
    C = np.asarray(case["C"], float)
    c = float(np.linalg.norm(C, 2))
    a0 = max(0.0, fstarlo) * float(np.linalg.norm(C[:, 0]))
    return Bounds(
        tuple(case["prior"]),
        M,
        L,
        a0,
        c,
        radius=r,
        restoration=case["restoration"],
        retained=case["retained"],
        sensor_time=case["tau"],
        sensor_mismatch=case["mismatch"],
    )


BASE = dict(
    strength=1.0,
    C=[[1.0, 0.0]],
    restoration=0.0002,
    retained=0.002,
    tau=1e-6,
    mismatch=1e-7,
    prior=[0.55, 0.85],
)
SINGLE = [  # name, case changes, radius, horizon, width, orders
    (
        "feedback_4x_local_fast",
        dict(strength=4.0, tau=1e-7),
        0.04,
        0.00256,
        0.10,
        [0.55, 0.70, 0.80, 0.85],
    ),
    (
        "feedback_4x_local_w20",
        dict(strength=4.0),
        0.04,
        0.00256,
        0.20,
        [0.55, 0.70, 0.80, 0.85],
    ),
    (
        "feedback_4x_w20",
        dict(strength=4.0),
        0.12,
        0.0128,
        0.20,
        [0.55, 0.70, 0.80, 0.85],
    ),
    (
        "feedback_2x_local",
        dict(strength=2.0),
        0.04,
        0.00256,
        0.10,
        [0.55, 0.70, 0.80, 0.85],
    ),
    (
        "feedback_2x_fast",
        dict(strength=2.0, tau=1e-7),
        0.12,
        0.0128,
        0.10,
        [0.55, 0.70, 0.80, 0.85],
    ),
    (
        "calibration_wide_fast",
        dict(loose=True, tau=1e-7),
        0.12,
        0.0128,
        0.10,
        [0.55, 0.70, 0.80, 0.85],
    ),
    (
        "hidden_plus_channel",
        dict(C=[[0.0, 1.0], [1.0, 0.0]]),
        0.12,
        0.0128,
        0.10,
        [0.55, 0.70, 0.80, 0.85],
    ),
]
WIDE = dict(BASE, prior=[0.35, 0.95], name="prior_wide_two_stage")
WIDE_ORDERS = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
STAGE_ETA = 0.025


def plan_for(case, radius, horizon, width, eta=0.05):
    b = replace(class_bounds(case, radius), horizon=horizon)
    lags = LAGS[4 * LAGS <= horizon * (1 + 1e-12)]
    return b, lags, design(lags, b, width, eta, len(case["C"]))


def stage2_plan(lo, hi):
    """Smallest certifiable width, then smallest count; prior is the stage-1 interval."""
    best = None
    for w in (0.10, 0.15, 0.20):
        if w >= hi - lo:
            continue
        for H in (0.0128, 0.00256, 0.00128):
            try:
                b, lags, p = plan_for(dict(WIDE, prior=[lo, hi]), 0.12, H, w, STAGE_ETA)
            except ValueError:
                continue
            if p["chosen"] < 0:
                continue
            R = sufficient_repetitions(SIGMA, p)
            if best is None or R < best[3]:
                best = (w, H, p, R)
        if best:
            return best
    return None


def clean_outputs(case, strength, pname, alpha, times, cache):
    key = (strength, pname, alpha, case["tau"], case["retained"], case["restoration"])
    if key not in cache:
        p = e.actual_params(strength, pname)
        latent = []
        for pool, offset in enumerate(e.OFFSETS):
            x, s, _ = e.response(
                alpha,
                p,
                case["tau"],
                case["retained"],
                case["restoration"] * offset,
                pool,
                times,
            )
            latent.append((x, s))
        cache[key] = latent
    latent = cache[key]
    return latent, e.output_pool(case, latent, times)


def response_check(case, latent, clean, times, alpha, pname, h, eps, horizon):
    p = e.actual_params(case["strength"], pname)
    C = np.asarray(case["C"])
    lead = C @ e.field(e.XBAR, p) / math.gamma(1 + alpha)
    take = (times >= h * (1 - 1e-12)) & (times <= 4 * h * (1 + 1e-12))
    target = times[take, None] ** alpha * lead[None, :]
    rel = np.linalg.norm(clean[:, take] - clean[:, :1] - target[None], axis=-1) / (
        np.linalg.norm(lead) * times[take] ** alpha
    )
    within = times <= horizon * (1 + 1e-12)
    dist = max(
        float(np.max(np.linalg.norm(x[within] - e.XBAR, axis=1))) for x, s in latent
    )
    return float(np.max(rel)), float(np.max(rel)) / eps, dist


def acquire(rng, clean, times, plan, R, channels):
    h = plan["lag"]
    ix = np.searchsorted(times, [0, h, 4 * h])
    mean, _ = e.exact_cyclic_mean(clean[:, ix, :], R)
    z = rng.normal(size=(DRAWS, 3, channels))
    delta = SIGMA / math.sqrt(R) * math.sqrt(plan["chi2_quantile"])
    event = np.all(np.linalg.norm(SIGMA / math.sqrt(R) * z, axis=-1) <= delta, axis=-1)
    return mean[None] + SIGMA / math.sqrt(R) * z, delta, event


def main():
    started = time.perf_counter()
    designs = {}
    for name, ch, radius, H, w, orders in SINGLE:
        case = dict(BASE, **ch, name=name)
        b, lags, p = plan_for(case, radius, H, w)
        designs[name] = dict(
            case=case,
            radius=radius,
            horizon=H,
            width=w,
            orders=orders,
            plan=p,
            R_sufficient=sufficient_repetitions(SIGMA, p),
            bounds=asdict(b),
        )
    b1, lags1, p1 = plan_for(WIDE, 0.12, 0.00128, 0.30, STAGE_ETA)
    designs["prior_wide_stage1"] = dict(
        case=WIDE,
        radius=0.12,
        horizon=0.00128,
        width=0.30,
        orders=WIDE_ORDERS,
        plan=p1,
        R_sufficient=sufficient_repetitions(SIGMA, p1),
        bounds=asdict(b1),
        stage2_rule="prior = stage-1 interval; smallest certifiable width in (.10,.15,.20) over H in (.0128,.00256,.00128), then smallest count; risk .025 per stage",
    )
    (OUT / "exp36_design.json").write_text(
        json.dumps(
            e.clean_json(dict(seed=SEED, draws=DRAWS, sigma=SIGMA, designs=designs)),
            indent=2,
        )
        + "\n"
    )
    print(
        "DESIGN_SAVED",
        hashlib.sha256((OUT / "exp36_design.json").read_bytes()).hexdigest(),
        flush=True,
    )
    for k, v in designs.items():
        print(
            k,
            "lag",
            v["plan"]["lag"],
            "eps",
            v["plan"]["epsilon"],
            "R",
            v["R_sufficient"],
            flush=True,
        )

    times = np.unique(np.r_[0.0, np.geomspace(1e-7, 0.0128, 150), LAGS, 4 * LAGS])
    rng = np.random.default_rng(SEED)
    cache = {}
    rows = []
    checks = []
    for name, ch, radius, H, w, orders in SINGLE:
        d = designs[name]
        case = d["case"]
        pl = d["plan"]
        Rs = d["R_sufficient"]
        if pl["chosen"] < 0:
            print("NOT CERTIFIED", name)
            continue
        for pname in PARAMS:
            for alpha in orders:
                latent, clean = clean_outputs(
                    case, case["strength"], pname, alpha, times, cache
                )
                err, ratio, dist = response_check(
                    case,
                    latent,
                    clean,
                    times,
                    alpha,
                    pname,
                    pl["lag"],
                    pl["epsilon"],
                    H,
                )
                checks.append(
                    dict(
                        case=name,
                        parameters=pname,
                        alpha=alpha,
                        lag=pl["lag"],
                        allowance=pl["epsilon"],
                        realized_error=err,
                        realized_over_allowance=ratio,
                        max_state_distance=dist,
                        radius=radius,
                    )
                )
                for factor in (0.5, 1.0):
                    R = max(1, math.ceil(factor * Rs))
                    meas, delta, event = acquire(
                        rng, clean, times, pl, R, len(case["C"])
                    )
                    est, lo, hi, ret = infer(
                        meas, delta, pl["epsilon"], case["prior"], w
                    )
                    cov = (lo <= alpha) & (alpha <= hi)
                    joint = ret & cov & ((hi - lo) <= w + 1e-12)
                    rows.append(
                        dict(
                            case=name,
                            parameters=pname,
                            alpha=alpha,
                            width=w,
                            lag=pl["lag"],
                            epsilon=pl["epsilon"],
                            R_sufficient=Rs,
                            budget_factor=factor,
                            R=R,
                            draws=DRAWS,
                            returned=int(ret.sum()),
                            joint_success=int(joint.sum()),
                            exclusions=int((ret & ~cov).sum()),
                            noise_event=int(event.sum()),
                            event_failures=int((event & ~joint).sum()),
                            scalar_observations=3 * len(case["C"]) * R,
                        )
                    )
        print("DONE", name, round(time.perf_counter() - started, 1), flush=True)

    wide_rows = []
    stage2_cache = {}
    R1 = designs["prior_wide_stage1"]["R_sufficient"]
    for pname in PARAMS:
        for alpha in WIDE_ORDERS:
            latent, clean = clean_outputs(WIDE, 1.0, pname, alpha, times, cache)
            err, ratio, dist = response_check(
                WIDE,
                latent,
                clean,
                times,
                alpha,
                pname,
                p1["lag"],
                p1["epsilon"],
                0.00128,
            )
            checks.append(
                dict(
                    case="prior_wide_stage1",
                    parameters=pname,
                    alpha=alpha,
                    lag=p1["lag"],
                    allowance=p1["epsilon"],
                    realized_error=err,
                    realized_over_allowance=ratio,
                    max_state_distance=dist,
                    radius=0.12,
                )
            )
            meas, delta, _ = acquire(rng, clean, times, p1, R1, 1)
            est1, lo1, hi1, ret1 = infer(
                meas, delta, p1["epsilon"], WIDE["prior"], 0.30
            )
            for i in range(DRAWS):
                out = dict(
                    parameters=pname,
                    alpha=alpha,
                    stage1_return=bool(ret1[i]),
                    stage1_cover=bool(ret1[i] and lo1[i] <= alpha <= hi1[i]),
                    stage1_width=float(hi1[i] - lo1[i]) if ret1[i] else None,
                    stage2_width_target=None,
                    stage2_return=False,
                    final_cover=False,
                    final_width=None,
                    total_R=R1,
                )
                if ret1[i]:
                    lo, hi = float(lo1[i]), float(hi1[i])
                    out.update(final_cover=out["stage1_cover"], final_width=hi - lo)
                    k = (round(lo, 6), round(hi, 6))
                    if k not in stage2_cache:
                        stage2_cache[k] = stage2_plan(lo, hi)
                    s2 = stage2_cache[k]
                    if s2:
                        w2, H2, p2, R2 = s2
                        out.update(stage2_width_target=w2, total_R=R1 + R2)
                        m2, d2, _ = acquire(
                            np.random.default_rng(
                                [SEED, i, int(alpha * 100), PARAMS.index(pname)]
                            ),
                            clean,
                            times,
                            p2,
                            R2,
                            1,
                        )
                        e2, l2, h2, r2 = infer(m2[:1], d2, p2["epsilon"], [lo, hi], w2)
                        if r2[0]:
                            out.update(
                                stage2_return=True,
                                final_cover=bool(l2[0] <= alpha <= h2[0]),
                                final_width=float(h2[0] - l2[0]),
                            )
                wide_rows.append(out)
            print(
                "WIDE",
                pname,
                alpha,
                round(time.perf_counter() - started, 1),
                flush=True,
            )

    e.write_csv("exp36_results.csv", rows)
    e.write_csv("exp36_response_checks.csv", checks)
    e.write_csv("exp36_two_stage.csv", wide_rows)
    print("FINISHED", round(time.perf_counter() - started, 1))


if __name__ == "__main__":
    main()
