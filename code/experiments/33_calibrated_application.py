"""Choose observation windows from supplied nonlinear-class bounds."""

from pathlib import Path
import csv
import json
import sys
import time
from dataclasses import asdict
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.calibrated_window import (
    Calibration,
    completed_rates,
    certify_blocks,
    sensor_mismatch_bound,
    ball_bound,
    constants,
    select_certified,
)
from solver.observation_window import radius, quotient, power_interval, wilson
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()
CAL = Calibration()
DESIGN = dict(
    seed=20261007,
    prior=list(CAL.prior),
    orders=[0.4, 0.55, 0.7, 0.85, 0.95],
    field_class=dict(U=[0.0058, 0.0062], kappa=[0.0045, 0.0055], nu=[0.0008, 0.0012]),
    field_tests=[
        [0.0058, 0.0055, 0.0012],
        [0.006, 0.005, 0.001],
        [0.0062, 0.0045, 0.0008],
    ],
    initial_state=0.2,
    operating_state_range=[0.2, 0.3],
    gain_norm_range=[1.2, 1.3],
    gains=[1.0, 0.7, -0.4],
    prehistory=1.0,
    calibration=asdict(CAL),
    scenarios=[
        dict(name="complete", tau=5e-6, retained=0.0),
        dict(name="retained", tau=5e-6, retained=0.05),
        dict(name="slow_sensor", tau=1e-3, retained=0.0),
    ],
    lags=(1e-4 * 2.0 ** np.arange(9)).tolist(),
    draws=1000,
    repetitions=16,
    sigma=1e-7,
    eta=0.05,
    response_budget=0.03,
    interval_width=0.2,
    error_score=0.05,
    relative_tolerance=2e-10,
    absolute_tolerance=1e-13,
    information="Only prior, coarse calibration, noise and outputs enter inference.",
    reasons=dict(
        field_class="Weak feedback makes a certified interval possible under the same 3 percent response budget.",
        slow_mode="A positive aggregate represents rates below the midpoint band, avoiding a large near-integer low-rate truncation error.",
        sensor="The inherited mismatch bound follows from the entire independently declared prehistory class.",
        budget="The prior-wide allowance is computed before generation; the assigned orders only score subsequent results.",
    ),
)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def response(alpha, params, tau, retained, times, modes=256, rtol=2e-10, atol=1e-13):
    rates, w = completed_rates(alpha, modes, CAL.rate_min, CAL.rate_max)
    n = len(w)
    U, kappa, nu = params

    def f(x):
        return U - kappa * x - nu * x**3

    def df(x):
        return -kappa - 3 * nu * x * x

    def rhs_pre(t, state):
        x = 0.2 + state[:-1].sum()
        return np.r_[-rates * state[:-1] + w * f(x), (x - state[-1]) / tau]

    def jac_pre(t, state):
        x = 0.2 + state[:-1].sum()
        j = np.zeros((n + 1, n + 1))
        j[:-1, :-1] = -np.diag(rates) + w[:, None] * df(x)
        j[-1, :-1] = 1 / tau
        j[-1, -1] = -1 / tau
        return j

    pre = solve_ivp(
        rhs_pre,
        (0, 1),
        np.r_[np.zeros(n), 0.2],
        method="BDF",
        jac=jac_pre,
        rtol=rtol,
        atol=atol,
    )
    if not pre.success:
        raise RuntimeError(pre.message)
    vp = pre.y[:-1, -1]
    xstar = 0.2 + vp.sum()
    qstar = pre.y[-1, -1]
    inherited = retained * vp

    def rhs_post(t, state):
        x = xstar + state[:-1].sum()
        return np.r_[
            -rates * (state[:-1] + inherited) + w * f(x),
            (xstar - qstar + state[:-1].sum() - state[-1]) / tau,
        ]

    def jac_post(t, state):
        x = xstar + state[:-1].sum()
        j = np.zeros((n + 1, n + 1))
        j[:-1, :-1] = -np.diag(rates) + w[:, None] * df(x)
        j[-1, :-1] = 1 / tau
        j[-1, -1] = -1 / tau
        return j

    post = solve_ivp(
        rhs_post,
        (0, float(times.max())),
        np.zeros(n + 1),
        method="BDF",
        jac=jac_post,
        rtol=rtol,
        atol=atol,
        t_eval=times,
    )
    if not post.success:
        raise RuntimeError(post.message)
    q = qstar + post.y[-1]
    x = xstar + post.y[:-1].sum(axis=0)
    return q, x, float(xstar), float(qstar), float(f(xstar))


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "exp33_calibration_design.json").write_text(
        json.dumps(DESIGN, indent=2) + "\n"
    )
    hs = np.array(DESIGN["lags"])
    times = np.unique(np.r_[0, (hs[:, None] * np.arange(1, 5)).ravel()])
    ix = np.searchsorted(times, np.c_[np.zeros(len(hs)), hs[:, None] * np.arange(1, 5)])
    cert_rows = []
    certificates = {}
    for scenario in DESIGN["scenarios"]:
        eps, valid = certify_blocks(
            hs, CAL, scenario["tau"], scenario["retained"], DESIGN["response_budget"]
        )
        physical = (
            (hs >= 20 * scenario["tau"])
            & (hs * CAL.rate_max >= 100)
            & (4 * hs * CAL.rate_min / 2 <= 1e-5)
        )
        valid &= physical
        certificates[scenario["name"]] = (eps, valid)
        for h, e, v, p in zip(hs, eps, valid, physical):
            cert_rows.append(
                dict(
                    scenario=scenario["name"],
                    h=float(h),
                    allowance=float(e),
                    certified=bool(v),
                    physically_admissible=bool(p),
                    mismatch_bound=sensor_mismatch_bound(CAL, scenario["tau"]),
                    ball_bound=ball_bound(CAL, scenario["retained"]),
                )
            )
    write("exp33_certificate.csv", cert_rows)
    rng = np.random.default_rng(DESIGN["seed"])
    gains = np.array(DESIGN["gains"])
    n = DESIGN["draws"]
    d = radius(DESIGN["sigma"], 8, len(gains), len(times), DESIGN["eta"])
    case_rows = []
    validation = []
    responses = []
    trial_rows = []
    started = time.perf_counter()
    for field_id, params in enumerate(DESIGN["field_tests"]):
        for alpha in DESIGN["orders"]:
            for scenario in DESIGN["scenarios"]:
                case_id = len(case_rows)
                eps, eligible = certificates[scenario["name"]]
                q, x, xstar, qstar, fstar = response(
                    alpha, params, scenario["tau"], scenario["retained"], times
                )
                assert 0.2 <= xstar <= 0.3 and np.max(np.abs(x - xstar)) < CAL.radius
                actual_m = np.linalg.norm(gains) * (abs(qstar - xstar))
                assert actual_m <= sensor_mismatch_bound(CAL, scenario["tau"]) + 1e-11
                leading = np.linalg.norm(gains) * abs(fstar)
                assert leading >= CAL.a0 and np.linalg.norm(gains) <= CAL.c
                clean = q[:, None] * gains[None, :]
                obs = clean[None, None, :, :] + rng.normal(
                    scale=DESIGN["sigma"], size=(n, 16, len(times), len(gains))
                )
                chosen, _ = select_certified(
                    obs[:, :8].mean(axis=1),
                    ix,
                    eps,
                    eligible,
                    d,
                    CAL.prior,
                    DESIGN["interval_width"],
                )
                picked = np.take_along_axis(
                    obs[:, 8:], ix[np.maximum(chosen, 0)][:, None, :, None], axis=2
                )
                disp = (picked[:, :, 1:] - picked[:, :, :1]).mean(axis=1)
                estimate = quotient(disp[:, 0], disp[:, 1])
                avg = picked.mean(axis=1)
                local_eps = np.where(chosen >= 0, eps[np.maximum(chosen, 0)], 0.99)
                lo, hi = power_interval(
                    avg[:, 1:] - avg[:, :1], d, local_eps, CAL.prior
                )
                returned = (
                    (chosen >= 0)
                    & np.isfinite(estimate)
                    & (estimate >= CAL.prior[0])
                    & (estimate <= CAL.prior[1])
                )
                returned &= (
                    np.isfinite(lo)
                    & np.isfinite(hi)
                    & (lo <= hi)
                    & ((hi - lo) <= DESIGN["interval_width"])
                )
                error = np.abs(estimate - alpha)
                success = returned & (error <= DESIGN["error_score"])
                exclusion = returned & ((lo > alpha) | (hi < alpha))
                low, high = wilson(int(success.sum()), n)
                for h, e, qualifies, indices in zip(hs, eps, eligible, ix):
                    dj = q[indices[1:]] - q[indices[0]]
                    actual = np.max(
                        np.abs(
                            dj
                            / (
                                fstar
                                / gamma(1 + alpha)
                                * (h * np.arange(1, 5)) ** alpha
                            )
                            - 1
                        )
                    )
                    assert actual <= e + 5e-6
                    validation.append(
                        dict(
                            case=case_id,
                            scenario=scenario["name"],
                            alpha=alpha,
                            h=h,
                            actual_physical_coefficient_deviation=float(actual),
                            uniform_allowance=float(e),
                            certified=bool(qualifies),
                        )
                    )
                count = int(returned.sum())
                case_rows.append(
                    dict(
                        case=case_id,
                        field=field_id,
                        alpha=alpha,
                        scenario=scenario["name"],
                        tau=scenario["tau"],
                        retained=scenario["retained"],
                        xstar=xstar,
                        qstar=qstar,
                        sensor_mismatch_norm=float(actual_m),
                        U=params[0],
                        kappa=params[1],
                        nu=params[2],
                        draws=n,
                        returned=count,
                        successes=int(success.sum()),
                        exclusions=int(exclusion.sum()),
                        success_fraction=float(success.mean()),
                        success_low=low,
                        success_high=high,
                        coverage=(
                            float(1 - exclusion.sum() / count) if count else np.nan
                        ),
                        median_error=(
                            float(np.median(error[returned])) if count else np.nan
                        ),
                        q90_error=(
                            float(np.quantile(error[returned], 0.9))
                            if count
                            else np.nan
                        ),
                        median_interval_width=(
                            float(np.median((hi - lo)[returned])) if count else np.nan
                        ),
                        median_selected_h=(
                            float(np.median(hs[chosen[returned]])) if count else np.nan
                        ),
                    )
                )
                responses.append(q)
                trial_rows.append(
                    (np.full(n, case_id), estimate, returned, lo, hi, chosen)
                )
        print(
            "Completed field family test",
            field_id + 1,
            "elapsed",
            round(time.perf_counter() - started, 1),
            flush=True,
        )
    write("exp33_cases.csv", case_rows)
    write("exp33_bound_validation.csv", validation)
    np.savez_compressed(
        OUT / "exp33_clean_responses.npz",
        times=times,
        indices=ix,
        responses=np.array(responses),
    )
    np.savez_compressed(
        OUT / "exp33_trials.npz",
        case=np.concatenate([r[0] for r in trial_rows]),
        estimates=np.concatenate([r[1] for r in trial_rows]),
        accepted=np.concatenate([r[2] for r in trial_rows]),
        lo=np.concatenate([r[3] for r in trial_rows]),
        hi=np.concatenate([r[4] for r in trial_rows]),
        selected=np.concatenate([r[5] for r in trial_rows]),
    )
    refinements = []
    for alpha in (0.4, 0.7, 0.95):
        q, x, xs, qs, fs = response(alpha, DESIGN["field_tests"][1], 5e-6, 0, times)
        q2, x2, xs2, qs2, fs2 = response(
            alpha, DESIGN["field_tests"][1], 5e-6, 0, times, 512
        )
        qt, xt, xst, qst, fst = response(
            alpha, DESIGN["field_tests"][1], 5e-6, 0, times, 256, 2e-12, 1e-15
        )

        def estimates(z):
            delta = z[ix[:, 1:]] - z[0]
            return np.log2(delta[:, 1] / delta[:, 0])

        refinements.append(
            dict(
                alpha=alpha,
                max_order_mode_change=float(
                    np.max(np.abs(estimates(q) - estimates(q2)))
                ),
                max_order_tolerance_change=float(
                    np.max(np.abs(estimates(q) - estimates(qt)))
                ),
                max_displacement_mode_change=float(
                    np.max(np.abs((q - q[0]) - (q2 - q2[0])))
                ),
            )
        )
    write("exp33_refinement.csv", refinements)
    summary = {}
    for scenario in DESIGN["scenarios"]:
        rows = [r for r in case_rows if r["scenario"] == scenario["name"]]
        ids = np.concatenate(
            [np.flatnonzero(trial_rows[r["case"]][2]) + r["case"] * n for r in rows]
        )
        raw = np.load(OUT / "exp33_trials.npz")
        alpha_lookup = np.array([r["alpha"] for r in case_rows])
        errors = np.abs(raw["estimates"][ids] - alpha_lookup[raw["case"][ids]])
        summary[scenario["name"]] = dict(
            attempts=n * len(rows),
            returned=sum(r["returned"] for r in rows),
            successes=sum(r["successes"] for r in rows),
            exclusions=sum(r["exclusions"] for r in rows),
            median_error=float(np.median(errors)) if len(errors) else None,
            q90_error=float(np.quantile(errors, 0.9)) if len(errors) else None,
            minimum_allowance=float(
                min(
                    r["allowance"]
                    for r in cert_rows
                    if r["scenario"] == scenario["name"]
                )
            ),
            certified_blocks=int(
                sum(
                    r["certified"]
                    for r in cert_rows
                    if r["scenario"] == scenario["name"]
                )
            ),
        )
    report = dict(
        calibration=asdict(CAL),
        uniform_constants=constants(CAL),
        scenarios=summary,
        physical_leading_coefficient_checked_in_response_validation=True,
        calibration_uses_declared_class_bounds=True,
        true_order_excluded_from_inference=True,
        bound_violations=sum(
            r["actual_physical_coefficient_deviation"] > r["uniform_allowance"] + 5e-6
            for r in validation
        ),
        max_mode_order_change=max(r["max_order_mode_change"] for r in refinements),
        max_tolerance_order_change=max(
            r["max_order_tolerance_change"] for r in refinements
        ),
        observations_per_trial=16 * len(times) * 3,
        trial_count=n * len(case_rows),
    )
    (OUT / "exp33_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
