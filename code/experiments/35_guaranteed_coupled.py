"""Prospective coupled common-order experiment for the fixed-lag return theorem.

The design is saved before generating clean trajectories. Five explicitly
bounded restored states form a deterministic cyclic acquisition sequence.
Only those five trajectories are integrated per physical configuration/order;
Gaussian sample-mean errors are then sampled EXACTLY with variance sigma^2/R.
R remains the number of experimental repetitions, not simulated ODE solves.
"""

from pathlib import Path
from dataclasses import asdict
import sys
import json
import math
import csv
import hashlib
import time
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.guaranteed_return import Bounds, design, sufficient_repetitions, infer
from solver.calibrated_window import completed_rates
from project_paths import (
    RESULTS_DIR as OUT,
    DIAGNOSTICS_DIR as ANALYSIS,
    ensure_output_dirs,
)

ensure_output_dirs()
XBAR = np.array([0.4, 0.2])
ORDERS = [0.55, 0.70, 0.80, 0.85]
LAGS = 1e-5 * 2.0 ** np.arange(9)
OFFSETS = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
SEED = 2026112304
DRAWS = 750
WIDTH = 0.10
ETA = 0.05
RANGES = {
    "U": [0.9, 0.94],
    "k": [0.08, 0.12],
    "nu": [0.15, 0.25],
    "b": [0.08, 0.12],
    "lam": [0.12, 0.18],
    "g": [0.08, 0.12],
}


def clean_json(v):
    if isinstance(v, dict):
        return {str(k): clean_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean_json(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean_json(v.tolist())
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def save_json(name, v):
    (OUT / name).write_text(json.dumps(clean_json(v), indent=2, allow_nan=False) + "\n")


def ranges(strength=1.0, loose=False):
    rr = {
        k: [v[0] * (strength if k != "U" else 1), v[1] * (strength if k != "U" else 1)]
        for k, v in RANGES.items()
    }
    if loose:
        rr = {
            k: [(v[0] + v[1]) / 2 - (v[1] - v[0]), (v[0] + v[1]) / 2 + (v[1] - v[0])]
            for k, v in rr.items()
        }
        rr["U"] = [0.85, 0.99]
    return rr


def class_bounds(case):
    rr = ranges(case["strength"], case.get("loose", False))
    r = 0.12
    x, y = XBAR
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
    f2max = r * (rr["g"][1] + rr["lam"][1])
    M = math.hypot(max(abs(f1lo), abs(f1hi)), f2max)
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
    mismatch = (
        c * case["restoration"] if case.get("continuous_sensor") else case["mismatch"]
    )
    b = Bounds(
        tuple(case["prior"]),
        M,
        L,
        a0,
        c,
        restoration=case["restoration"],
        retained=case["retained"],
        sensor_time=case["tau"],
        sensor_mismatch=mismatch,
    )
    return b, rr


def cases():
    base = dict(
        strength=1.0,
        C=[[1.0, 0.0]],
        restoration=0.0002,
        retained=0.002,
        tau=1e-6,
        mismatch=1e-7,
        prior=[0.55, 0.85],
    )
    changes = [
        ("baseline", {}),
        ("feedback_2x", {"strength": 2.0}),
        ("feedback_4x", {"strength": 4.0}),
        ("sensor_slow", {"tau": 1e-4}),
        ("clearing_poor", {"retained": 0.03}),
        ("restoration_poor", {"restoration": 0.005}),
        ("weak_projection", {"C": [[0.2, 1.0]]}),
        ("extra_channel", {"C": [[0.2, 1.0], [1.0, 0.0]]}),
        ("hidden_projection", {"C": [[0.0, 1.0]]}),
        ("calibration_wide", {"loose": True}),
        ("prior_wide", {"prior": [0.35, 0.95]}),
        ("continuous_sensor_restoration", {"continuous_sensor": True}),
        ("no_reset_control", {"retained": 1.0}),
    ]
    return [
        (
            dict(base, name=name, **updates)
            if not (set(updates) & set(base))
            else dict({**base, **updates}, name=name)
        )
        for name, updates in changes
    ]


def actual_params(strength, which="middle"):
    rr = ranges(strength)
    if which == "middle":
        return {k: sum(v) / 2 for k, v in rr.items()}
    # Two opposite, predeclared class corners, not selected against alpha.
    signs = {"U": 0, "k": 1, "nu": 1, "b": 0, "lam": 1, "g": 0}
    return {
        k: v[signs[k] if which == "corner_low" else 1 - signs[k]] for k, v in rr.items()
    }


def field(x, p):
    u, v = x
    return np.array(
        [
            p["U"] - p["k"] * u - p["nu"] * u**3 + p["b"] * v,
            p["g"] * (u - XBAR[0]) - p["lam"] * (v - XBAR[1]),
        ]
    )


def field_jac(x, p):
    return np.array([[-p["k"] - 3 * p["nu"] * x[0] ** 2, p["b"]], [p["g"], -p["lam"]]])


def response(
    alpha,
    p,
    tau,
    retained,
    offset,
    pool,
    times,
    modes=256,
    rate_min=1e-4,
    rate_max=1e8,
    rtol=2e-9,
    atol=2e-12,
):
    rates, w = completed_rates(alpha, modes, rate_min, rate_max)
    n = len(rates)
    xstar = XBAR + offset
    angle = 0.15 * (pool - 2)
    direction = np.array([math.cos(angle), math.sin(angle)])
    profile = 0.75 + 0.2 * np.cos(np.log(rates) + pool * 0.3)
    # Underlying unweighted registers obey ||z_k^-|| <= Mpre/r_k, Mpre=1.
    inherited = (
        retained * w[:, None] / rates[:, None] * profile[:, None] * direction[None, :]
    )

    def rhs(t, state):
        u = state[:-2].reshape(n, 2)
        x = xstar + u.sum(axis=0)
        return np.r_[
            (-rates[:, None] * (u + inherited) + w[:, None] * field(x, p)).ravel(),
            (x - state[-2:]) / tau,
        ]

    def jac(t, state):
        x = xstar + state[:-2].reshape(n, 2).sum(axis=0)
        jf = field_jac(x, p)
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
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    states = xstar + sol.y[:-2].T.reshape(len(times), n, 2).sum(axis=1)
    filtered = sol.y[-2:].T
    return states, filtered, dict(nfev=sol.nfev, njev=sol.njev, nlu=sol.nlu)


def output_pool(case, latent, times):
    C = np.asarray(case["C"])
    rows = []
    for pool, (x, s) in enumerate(latent):
        offset = case["restoration"] * OFFSETS[pool]
        if case.get("continuous_sensor"):
            m = -C @ offset
        else:
            direction = np.ones(len(C)) / math.sqrt(len(C))
            m = case["mismatch"] * (pool - 2) / 2 * direction
        rows.append(s @ C.T + np.exp(-times[:, None] / case["tau"]) * m)
    return np.array(rows)


def exact_cyclic_mean(clean, R):
    counts = np.full(len(clean), R // len(clean), int)
    counts[: R % len(clean)] += 1
    return np.einsum("r,rtp->tp", counts, clean) / R, counts


def cp_lower(k, n):
    return 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    ANALYSIS.mkdir(exist_ok=True)
    cs = cases()
    plans = {}
    design_rows = []
    for case in cs:
        b, rr = class_bounds(case)
        pl = design(LAGS, b, WIDTH, ETA, len(case["C"]))
        plans[case["name"]] = pl
        design_rows.append(
            dict(
                case=case,
                coefficient_class=rr,
                plan=pl,
                budgets={
                    str(s): sufficient_repetitions(s, pl) for s in (2e-5, 5e-5, 1e-4)
                },
            )
        )
    protocol = dict(
        attempt=2,
        design_amendment="After preserving the initial three-order campaign, add alpha=.80 to assess width away from prior endpoints; add explicit E-event diagnostics. Class, lags, budgets and thresholds unchanged.",
        source_sha256={
            str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), ROOT / "solver/guaranteed_return.py")
        },
        seed=SEED,
        draws=DRAWS,
        target_width=WIDTH,
        eta=ETA,
        true_orders_for_generation_only=ORDERS,
        reference_state=XBAR.tolist(),
        restoration_pool_unit_offsets=OFFSETS.tolist(),
        mean_noise="Exact Gaussian sample-mean noise, variance sigma^2/R; primary independent times/channels; additional temporal correlation 0.8.",
        acquisition="R deterministic cyclic repetitions of the five restored trajectories; 3*p*R scalar observations at 0,h,4h.",
        initialization="Programmable bounded retained registers, not a generated physical prehistory. Main sensor programmed to C*xstar_r+m_r; continuous-sensor control keeps q0=C*xbar.",
        model="f1=U-k*x1-nu*x1^3+b*x2; f2=g*(x1-.4)-lambda*(x2-.2), common alpha.",
        prior_note="Main prior [.55,.85] is stronger supplied information than submitted [.35,.95]; wide-prior control included.",
        cases=design_rows,
        relative_tolerance=2e-9,
        absolute_tolerance=2e-12,
    )
    save_json("exp35_design.json", protocol)
    design_hash = hashlib.sha256((OUT / "exp35_design.json").read_bytes()).hexdigest()
    print("DESIGN_SAVED", design_hash, flush=True)
    times = np.unique(np.r_[0.0, np.geomspace(1e-7, 0.0128, 150), LAGS, 4 * LAGS])
    rng = np.random.default_rng(SEED)
    cache = {}
    latent_rows = []
    clean_records = []
    all_trials = []
    records = []
    validation = []
    started = time.perf_counter()
    for case in cs:
        name = case["name"]
        pl = plans[name]
        C = np.asarray(case["C"])
        b, _ = class_bounds(case)
        # Additional baseline coefficient corners assess actual field variation.
        param_names = (
            ["middle", "corner_low", "corner_high"]
            if name == "baseline"
            else ["middle"]
        )
        for pname in param_names:
            p = actual_params(case["strength"], pname)
            for alpha in ORDERS:
                key = (
                    case["strength"],
                    pname,
                    alpha,
                    case["tau"],
                    case["retained"],
                    case["restoration"],
                )
                if key not in cache:
                    latent = []
                    for pool, offset in enumerate(OFFSETS):
                        x, s, stats = response(
                            alpha,
                            p,
                            case["tau"],
                            case["retained"],
                            case["restoration"] * offset,
                            pool,
                            times,
                        )
                        latent.append((x, s))
                        latent_rows.append(
                            dict(key=str(key), pool=pool, alpha=alpha, x=x, s=s)
                        )
                    cache[key] = latent
                    print(
                        "GENERATED",
                        name,
                        pname,
                        alpha,
                        "elapsed",
                        round(time.perf_counter() - started, 1),
                        flush=True,
                    )
                latent = cache[key]
                clean = output_pool(case, latent, times)
                clean_records.append(
                    dict(case=name, parameters=pname, alpha=alpha, outputs=clean)
                )
                f0 = field(XBAR, p)
                leading = C @ f0 / math.gamma(1 + alpha)
                max_state = max(
                    float(np.max(np.linalg.norm(x - XBAR, axis=1))) for x, s in latent
                )
                nonlinear = max(
                    float(
                        np.max(
                            np.linalg.norm(
                                np.array([field(v, p) for v in x]) - f0, axis=1
                            )
                        )
                    )
                    / np.linalg.norm(f0)
                    for x, s in latent
                )
                excess = 0.0
                actual_at_chosen = None
                if np.linalg.norm(leading) > 0 and pl["chosen"] >= 0:
                    h = pl["lag"]
                    take = (times >= h * (1 - 1e-12)) & (times <= 4 * h * (1 + 1e-12))
                    target = times[take, None] ** alpha * leading[None, :]
                    actual = np.linalg.norm(
                        clean[:, take] - clean[:, :1] - target[None, :, :], axis=-1
                    ) / (np.linalg.norm(leading) * times[take] ** alpha)
                    actual_at_chosen = float(np.max(actual))
                    excess = actual_at_chosen - pl["epsilon"]
                validation.append(
                    dict(
                        case=name,
                        parameters=pname,
                        alpha=alpha,
                        max_state_distance=max_state,
                        supplied_radius=b.radius,
                        actual_field_relative_change=nonlinear,
                        certified=pl["chosen"] >= 0,
                        actual_response_relative_error=actual_at_chosen,
                        allowance=pl["epsilon"],
                        excess=excess,
                    )
                )
                if pl["chosen"] < 0:
                    continue
                h = pl["lag"]
                ix = np.searchsorted(times, [0, h, 4 * h])
                clean3 = clean[:, ix, :]
                sigmas = (
                    (2e-5, 5e-5, 1e-4)
                    if name in ("baseline", "feedback_2x") and pname == "middle"
                    else (1e-4,)
                )
                for sigma in sigmas:
                    Rs = sufficient_repetitions(sigma, pl)
                    for factor in (0.25, 0.5, 1.0, 2.0):
                        R = max(1, int(math.ceil(factor * Rs)))
                        mean, counts = exact_cyclic_mean(clean3, R)
                        delta = sigma / math.sqrt(R) * math.sqrt(pl["chi2_quantile"])
                        correlations = (
                            (0.0, 0.8)
                            if name == "baseline"
                            and pname == "middle"
                            and sigma == 1e-4
                            and factor == 1
                            else (0.0,)
                        )
                        for rho in correlations:
                            z = math.sqrt(1 - rho) * rng.normal(
                                size=(DRAWS, 3, len(C))
                            ) + math.sqrt(rho) * rng.normal(size=(DRAWS, 1, len(C)))
                            measured = mean[None, :, :] + sigma / math.sqrt(R) * z
                            estimate, lo, hi, ret = infer(
                                measured, delta, pl["epsilon"], case["prior"], WIDTH
                            )
                            covered = (lo <= alpha) & (alpha <= hi)
                            joint = ret & covered & ((hi - lo) <= WIDTH)
                            accurate = ret & (abs(estimate - alpha) <= WIDTH / 2)
                            event = np.all(
                                np.linalg.norm(sigma / math.sqrt(R) * z, axis=-1)
                                <= delta,
                                axis=-1,
                            )
                            implication_fail = event & ~(joint & accurate)
                            row = dict(
                                case=name,
                                parameters=pname,
                                alpha=alpha,
                                sigma=sigma,
                                R_sufficient=Rs,
                                R=R,
                                budget_factor=factor,
                                temporal_correlation=rho,
                                draws=DRAWS,
                                returned=int(ret.sum()),
                                joint_success=int(joint.sum()),
                                accurate_midpoints=int(accurate.sum()),
                                interval_exclusions=int((ret & ~covered).sum()),
                                noise_event_count=int(event.sum()),
                                event_implication_failures=(
                                    int(implication_fail.sum()) if R >= Rs else None
                                ),
                                return_fraction=float(ret.mean()),
                                joint_fraction=float(joint.mean()),
                                joint_cp_lower=cp_lower(int(joint.sum()), DRAWS),
                                median_return_width=(
                                    float(np.median((hi - lo)[ret]))
                                    if ret.any()
                                    else None
                                ),
                                median_return_error=(
                                    float(np.median(abs(estimate[ret] - alpha)))
                                    if ret.any()
                                    else None
                                ),
                                max_return_error=(
                                    float(np.max(abs(estimate[ret] - alpha)))
                                    if ret.any()
                                    else None
                                ),
                                lag=h,
                                epsilon=pl["epsilon"],
                                delta=delta,
                                scalar_observations=3 * len(C) * R,
                                integrated_restoration_trajectories=5,
                                cyclic_counts=";".join(map(str, counts)),
                            )
                            trial_id = len(records)
                            records.append(row)
                            all_trials.append(
                                np.c_[
                                    np.full(DRAWS, trial_id),
                                    estimate,
                                    lo,
                                    hi,
                                    ret,
                                    joint,
                                    event,
                                ]
                            )
    # Separate generator verification: N at fixed band; widened band at matched log step; tolerances.
    refinement = []
    for strength, alpha in ((1.0, 0.55), (1.0, 0.85), (2.0, 0.70)):
        case = next(
            c
            for c in cs
            if c["name"] == ("baseline" if strength == 1 else "feedback_2x")
        )
        p = actual_params(strength)
        base = cache[
            (
                strength,
                "middle",
                alpha,
                case["tau"],
                case["retained"],
                case["restoration"],
            )
        ][0]
        for kind, kwargs in [
            ("mode_count", dict(modes=512)),
            ("rate_band", dict(modes=384, rate_min=1e-7, rate_max=1e11)),
            ("integrator", dict(rtol=2e-11, atol=2e-14)),
        ]:
            x, s, stats = response(
                alpha, p, case["tau"], case["retained"], np.zeros(2), 0, times, **kwargs
            )
            base_d = base[1][:, 0] - base[1][0, 0]
            new_d = s[:, 0] - s[0, 0]
            dchange = float(np.max(np.abs(new_d - base_d)))
            i1 = np.searchsorted(times, LAGS)
            i4 = np.searchsorted(times, 4 * LAGS)
            slopes = lambda d: np.log(np.abs(d[i4] / d[i1])) / np.log(4)
            h = plans[case["name"]]["lag"]
            ih = np.searchsorted(times, [h, 4 * h])
            refinement.append(
                dict(
                    case=case["name"],
                    alpha=alpha,
                    kind=kind,
                    max_absolute_displacement_change=dchange,
                    max_lag_exponent_change=float(
                        np.max(np.abs(slopes(base_d) - slopes(new_d)))
                    ),
                    selected_block_displacement_change=float(
                        np.max(np.abs(new_d[ih] - base_d[ih]))
                    ),
                    matched_log_step=kind == "rate_band",
                    **stats,
                )
            )
            print("REFINED", case["name"], alpha, kind, flush=True)
    write_csv("exp35_results.csv", records)
    write_csv("exp35_bound_validation.csv", validation)
    write_csv("exp35_refinement.csv", refinement)
    np.savez_compressed(
        OUT / "exp35_trials.npz",
        columns=np.array(
            [
                "condition",
                "midpoint",
                "lo",
                "hi",
                "returned",
                "joint_success",
                "noise_event",
            ]
        ),
        trials=np.concatenate(all_trials),
    )
    np.savez_compressed(
        OUT / "exp35_clean_outputs.npz",
        times=times,
        cases=np.array([r["case"] for r in clean_records]),
        parameters=np.array([r["parameters"] for r in clean_records]),
        alpha=np.array([r["alpha"] for r in clean_records]),
        **{f"outputs_{j}": r["outputs"] for j, r in enumerate(clean_records)},
    )
    np.savez_compressed(
        OUT / "exp35_latent_trajectories.npz",
        times=times,
        keys=np.array([r["key"] for r in latent_rows]),
        pool=np.array([r["pool"] for r in latent_rows]),
        alpha=np.array([r["alpha"] for r in latent_rows]),
        states=np.array([r["x"] for r in latent_rows]),
        filtered=np.array([r["s"] for r in latent_rows]),
    )
    guaranteed = [r for r in records if r["budget_factor"] >= 1]
    summary = dict(
        design_sha256_before_simulation=design_hash,
        elapsed_seconds=time.perf_counter() - started,
        distinct_integrated_primary_trajectories=len(latent_rows),
        refinement_trajectories=len(refinement),
        noise_conditions=len(records),
        noise_trials=sum(r["draws"] for r in records),
        sufficient_budget_trials=sum(r["draws"] for r in guaranteed),
        sufficient_budget_returns=sum(r["returned"] for r in guaranteed),
        sufficient_budget_joint_successes=sum(r["joint_success"] for r in guaranteed),
        sufficient_budget_exclusions=sum(r["interval_exclusions"] for r in guaranteed),
        sufficient_budget_noise_event_count=sum(
            r["noise_event_count"] for r in guaranteed
        ),
        sufficient_budget_event_implication_failures=sum(
            r["event_implication_failures"] for r in guaranteed
        ),
        certified_response_bound_violations=sum(
            v["excess"] > 1e-7 for v in validation if v["certified"]
        ),
        all_tested_state_domains_satisfied=all(
            v["max_state_distance"] < v["supplied_radius"] for v in validation
        ),
        maximum_actual_field_relative_change=max(
            v["actual_field_relative_change"] for v in validation
        ),
        plans={
            k: dict(
                chosen=v["chosen"],
                lag=v["lag"],
                epsilon=v["epsilon"],
                ball=v["ball"],
                reason=v["reason"],
                R_at_sigma_1e4=sufficient_repetitions(1e-4, v),
            )
            for k, v in plans.items()
        },
        limitations=[
            "Fixed simulated coefficient/order grid and five restored-state pool; not physical validation.",
            "Sufficient budgets are conservative and not optimal sample complexity.",
            "Primary sensor initialization is programmable; nominal sensor-state carryover q0=C*xbar is a separate control.",
            "no_reset_control means uncleared prescribed registers, not an evolved Caputo prehistory.",
            "Calibration-wide is deterministic bound sensitivity, not statistical calibration-confidence validation.",
            "Attempt1 is preserved; attempt2 adds an interior order and event diagnostics without changing class bounds, lags or thresholds.",
            "Uncertified configurations indicate an inconclusive sufficient certificate, not impossibility.",
            "Refinement values are numerical diagnostics, not rigorous integration-error bounds.",
        ],
    )
    save_json("exp35_summary.json", summary)
    (ANALYSIS / "new_experiments_summary.txt").write_text(
        json.dumps(clean_json(summary), indent=2)
        + "\n\nExact prospective settings: exp35_design.json in the run results directory. Condition-level results: exp35_results.csv. Bounds: exp35_bound_validation.csv. Numerical refinements: exp35_refinement.csv.\n"
    )
    print(json.dumps(clean_json(summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
