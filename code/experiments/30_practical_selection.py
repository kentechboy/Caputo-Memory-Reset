"""Output screening with equal observation counts in a nonlinear memory model."""

from __future__ import annotations
from pathlib import Path
import sys
import csv
import json
import time
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.initialized_memory import rate_quadrature
from solver.observation_window import (
    radius,
    select_lags,
    estimates,
    power_interval,
    wilson,
)
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()
OUT.mkdir(exist_ok=True)

CONFIG = dict(
    seed=20261006,
    orders=[0.40, 0.55, 0.70, 0.85, 0.95],
    sensor_times=[1e-6, 1e-4, 1e-2],
    profiles=["complete", "uniform95", "uniform50", "slow95", "fast95", "none"],
    bands=dict(broad=[1e-6, 1e6], narrow=[1e-4, 1e4]),
    modes=128,
    acquisition_dt=1e-4,
    prehistory=1.0,
    horizon=0.125,
    lags=(1e-4 * 2.0 ** np.arange(9)).tolist(),
    repetitions=16,
    draws=1000,
    channels=[1.0, 0.7, -0.4],
    sigma=[1e-5, 1e-4, 5e-4],
    state_offsets=[-0.002, 0.0, 0.002],
    trigger_offsets=[0.0, 2.5e-5, 5e-5],
    slope_spread=0.04,
    interval_max_width=0.20,
    relative_scaling_allowance=0.03,
    absolute_error_score=0.05,
    eta=0.05,
    reasons=dict(
        sensor_floor="20 sensor time constants limits leading-power attenuation to 5 percent.",
        band_floor="100 inverse maximum rates separates finite-mode initial differentiability.",
        band_ceiling="4h*rmin <= 1e-5 stays below slow-rate saturation.",
        clearing="At least 90 percent of every mode must be declared cleared.",
        monitoring="A prospective eighth of the prehistory duration, never selected using the true order.",
        split="Eight repetitions select the lag; eight independent repetitions assess all estimators.",
        draws="1000 draws give worst-case binomial standard error below 0.016.",
        allowance="Declared 3 percent relative power deviation gives a conditional, not output-certified interval.",
        restoration="A bounded 0.2 percent full-scale restoration perturbation and half-sample trigger uncertainty.",
    ),
)
METHODS = ["projection", "norm", "regression", "cross", "resolution_only"]


def write(name, rows):
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def field(x):
    return 1 - 0.8 * x - 0.2 * x**3


def jacfield(x):
    return -0.8 - 0.6 * x * x


def retention(rates, profile):
    if profile == "complete":
        return np.zeros_like(rates)
    if profile == "none":
        return np.ones_like(rates)
    if profile == "uniform95":
        return np.full_like(rates, 0.05)
    if profile == "uniform50":
        return np.full_like(rates, 0.5)
    if profile == "slow95":
        return np.where(rates <= 1.0, 0.05, 0.0)
    if profile == "fast95":
        return np.where(rates > 1.0, 0.05, 0.0)
    raise ValueError(profile)


def prehistory(alpha, tau, band, modes=128, rtol=2e-9, atol=2e-11):
    rates, weights = rate_quadrature(alpha, modes, *band)

    def rhs(t, z):
        x = weights @ z[:-1]
        return np.r_[-rates * z[:-1] + field(x), (x - z[-1]) / tau]

    def jac(t, z):
        block = (
            -np.diag(rates) + jacfield(weights @ z[:-1]) * np.ones((modes, 1)) * weights
        )
        j = np.zeros((modes + 1, modes + 1))
        j[:-1, :-1] = block
        j[-1, :-1] = weights / tau
        j[-1, -1] = -1 / tau
        return j

    sol = solve_ivp(
        rhs, (0, 1), np.zeros(modes + 1), method="BDF", jac=jac, rtol=rtol, atol=atol
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return rates, weights, sol.y[:-1, -1], float(sol.y[-1, -1])


def after(pre, profile, offset, times, tau, rtol=2e-9, atol=2e-11):
    rates, weights, zpre, qstar = pre
    n = len(rates)
    xstar = float(weights @ zpre) + offset
    initial = retention(rates, profile) * zpre

    def rhs(t, z):
        x = xstar + weights @ z[:-1]
        return np.r_[
            -rates * (z[:-1] + initial) + field(x),
            (xstar - qstar + weights @ z[:-1] - z[-1]) / tau,
        ]

    def jac(t, z):
        block = (
            -np.diag(rates)
            + jacfield(xstar + weights @ z[:-1]) * np.ones((n, 1)) * weights
        )
        j = np.zeros((n + 1, n + 1))
        j[:-1, :-1] = block
        j[-1, :-1] = weights / tau
        j[-1, -1] = -1 / tau
        return j

    sol = solve_ivp(
        rhs,
        (0, float(max(times))),
        np.zeros(n + 1),
        method="BDF",
        jac=jac,
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    vals = sol.sol(times)
    q = qstar + vals[-1]
    x = xstar + weights @ vals[:-1]
    return q, x, xstar, qstar


def realization_tables():
    lags = np.array(CONFIG["lags"])
    times = np.unique(np.r_[0, (lags[:, None] * np.arange(1, 5)).ravel()])
    indices = np.searchsorted(
        times, np.c_[np.zeros(len(lags)), lags[:, None] * np.arange(1, 5)]
    )
    offsets = np.array(CONFIG["trigger_offsets"])
    union = np.unique((times[None, :] + offsets[:, None]).ravel())
    response = []
    cases = []
    curve_rows = []
    refinement = []
    started = time.perf_counter()
    for bandname, band in CONFIG["bands"].items():
        for alpha in CONFIG["orders"]:
            for tau in CONFIG["sensor_times"]:
                pre = prehistory(alpha, tau, band)
                for profile in CONFIG["profiles"]:
                    caseid = len(cases)
                    qoffset = []
                    for offset in CONFIG["state_offsets"]:
                        q, x, xstar, qstar = after(pre, profile, offset, union, tau)
                        if abs(q[0] - qstar) > 1e-13:
                            raise AssertionError("Sensor state was reset")
                        if abs(x[0] - xstar) > 1e-13:
                            raise AssertionError("Incorrect restored state")
                        qoffset.append(
                            q[np.searchsorted(union, times[None, :] + offsets[:, None])]
                        )
                    qoffset = np.array(qoffset)
                    rates = pre[0]
                    clear = float(1 - retention(rates, profile).max())
                    cases.append(
                        dict(
                            case=caseid,
                            alpha=alpha,
                            tau=tau,
                            profile=profile,
                            band=bandname,
                            rate_min=band[0],
                            rate_max=band[1],
                            cleared_lower=clear,
                            reset_state=float(pre[1] @ pre[2]),
                            sensor_initial=pre[3],
                            state_offset_bound=0.002,
                            trigger_bound=5e-5,
                        )
                    )
                    response.append(qoffset)
                    central = qoffset[1, 0]
                    d = central[indices[:, 1:]] - central[0]
                    for h, dd in zip(lags, d):
                        curve_rows.append(
                            dict(
                                case=caseid,
                                alpha=alpha,
                                tau=tau,
                                profile=profile,
                                band=bandname,
                                h=h,
                                estimate=(
                                    float(np.log2(dd[1] / dd[0]))
                                    if dd[0] * dd[1] > 0
                                    else np.nan
                                ),
                                d1=float(dd[0]),
                                d2=float(dd[1]),
                                d4=float(dd[3]),
                            )
                        )
                print(
                    f"{bandname} alpha={alpha} tau={tau} {len(cases)} cases; {time.perf_counter()-started:.1f}s",
                    flush=True,
                )
    np.savez_compressed(
        OUT / "exp30_clean_responses.npz",
        times=times,
        indices=indices,
        responses=np.array(response),
    )
    write("exp30_cases.csv", cases)
    write("exp30_curves.csv", curve_rows)
    refinement_checks(times)
    return cases, np.array(response), times, indices


def refinement_checks(times):
    """Compare finite quotients and separately count invalid-sign changes."""
    lags = np.array(CONFIG["lags"])
    indices = np.searchsorted(
        times, np.c_[np.zeros(len(lags)), lags[:, None] * np.arange(1, 5)]
    )
    offsets = np.array(CONFIG["trigger_offsets"])
    union = np.unique((times[None, :] + offsets[:, None]).ravel())
    refinement = []
    # Refinements include a nonuniform reset and an actual restored-state error.
    for alpha, tau, profile, bandname, offset in [
        (0.4, 1e-6, "fast95", "broad", 0.002),
        (0.7, 1e-4, "slow95", "broad", -0.002),
        (0.95, 1e-2, "uniform50", "narrow", 0.0),
    ]:
        band = CONFIG["bands"][bandname]
        q128 = after(prehistory(alpha, tau, band), profile, offset, union, tau)[0]
        q256 = after(prehistory(alpha, tau, band, 256), profile, offset, union, tau)[0]
        qtight = after(
            prehistory(alpha, tau, band, 128, 2e-11, 2e-13),
            profile,
            offset,
            union,
            tau,
            2e-11,
            2e-13,
        )[0]
        ix = np.searchsorted(union, times)
        a = q128[ix]
        b = q256[ix]
        c = qtight[ix]

        def hats(q):
            d = q[indices[:, 1:]] - q[0]
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.log2(d[:, 1] / d[:, 0])

        aa, bb, cc = hats(a), hats(b), hats(c)
        mask = np.isfinite(aa) & np.isfinite(bb) & np.isfinite(cc)
        refinement.append(
            dict(
                alpha=alpha,
                tau=tau,
                profile=profile,
                band=bandname,
                state_offset=offset,
                max_q_128_256=float(np.max(np.abs(a - b))),
                max_estimate_128_256=float(np.max(np.abs(aa[mask] - bb[mask]))),
                max_estimate_tolerance=float(np.max(np.abs(aa[mask] - cc[mask]))),
                comparable_estimates=int(mask.sum()),
                invalid_classification_changes=int(
                    np.sum(np.isfinite(aa) != np.isfinite(bb))
                ),
            )
        )
    write("exp30_refinement.csv", refinement)
    return refinement


def monte_carlo(cases, responses, times, indices):
    rng = np.random.default_rng(CONFIG["seed"])
    n = CONFIG["draws"]
    R = 16
    split = 8
    gains = np.array(CONFIG["channels"])
    lags = np.array(CONFIG["lags"])
    all_rows = []
    raw = []
    for case in cases:
        caseid = case["case"]
        q = response = responses[caseid]
        for jitter in (False, True):
            if jitter:
                a = rng.integers(0, 3, size=(n, R))
                b = rng.integers(0, 3, size=(n, R))
            else:
                a = np.full((n, R), 1)
                b = np.zeros((n, R), int)
            clean = q[a, b][..., None] * gains
            clean_select = clean[:, :split].mean(axis=1)
            clean_test = clean[:, split:].mean(axis=1)
            for sigma in CONFIG["sigma"]:
                observations = clean + rng.normal(scale=sigma, size=clean.shape)
                selection = observations[:, :split].mean(axis=1)
                test = observations[:, split:]
                delta = radius(sigma, split, len(gains), len(times))
                calibration = dict(
                    tau=case["tau"],
                    rate_min=case["rate_min"],
                    rate_max=case["rate_max"],
                    trigger_bound=case["trigger_bound"] if jitter else 0.0,
                    cleared_lower=case["cleared_lower"],
                    horizon=0.125,
                )
                chosen, blind, _ = select_lags(
                    selection, indices, lags, delta, calibration
                )
                ci_idx = np.maximum(chosen, 0)
                # Broadcasting selects one common four-lag block per trial.
                picked = np.take_along_axis(
                    test, indices[ci_idx][:, None, :, None], axis=2
                )
                methods = estimates(picked)
                avg = picked.mean(axis=1)
                disp = avg[:, 1:] - avg[:, :1]
                lo, hi = power_interval(
                    disp, delta, CONFIG["relative_scaling_allowance"]
                )
                valid_common = (
                    (chosen >= 0)
                    & np.isfinite(lo)
                    & np.isfinite(hi)
                    & (lo <= hi)
                    & ((hi - lo) <= 0.20)
                )
                csel = clean_test[np.arange(n)[:, None], indices[ci_idx]]
                cd = csel[:, 1:] - csel[:, :1]
                # Oracle diagnostics only: these quantities are not passed to selection.
                signed = (
                    (cd @ gains)
                    / (gains @ gains)
                    / (np.arange(1, 5)[None, :] ** case["alpha"])
                )
                consistent_sign = np.all(signed > 0, axis=1) | np.all(
                    signed < 0, axis=1
                )
                scaled = np.abs(signed)
                eps_needed = np.where(
                    consistent_sign,
                    (scaled.max(axis=1) - scaled.min(axis=1))
                    / (scaled.max(axis=1) + scaled.min(axis=1)),
                    np.inf,
                )
                assumptions = eps_needed <= CONFIG["relative_scaling_allowance"] + 1e-12
                covered = (lo <= case["alpha"]) & (hi >= case["alpha"])
                bpicked = np.take_along_axis(
                    test, indices[np.maximum(blind, 0)][:, None, :, None], axis=2
                )
                methods["resolution_only"] = estimates(bpicked)["projection"]
                estimates_matrix = []
                accepted_matrix = []
                for method in METHODS:
                    est = methods[method]
                    base = (blind >= 0) if method == "resolution_only" else valid_common
                    accepted = base & np.isfinite(est)
                    if method != "resolution_only":
                        accepted &= (est >= 0.35) & (est <= 0.95)
                    err = np.abs(est - case["alpha"])
                    success = accepted & (err <= CONFIG["absolute_error_score"])
                    count = int(accepted.sum())
                    hits = int(success.sum())
                    wlo, whi = wilson(hits, n)
                    finite_err = err[accepted]
                    selected_h = lags[
                        np.maximum(blind if method == "resolution_only" else chosen, 0)
                    ]
                    calibrated = accepted & assumptions
                    all_rows.append(
                        dict(
                            case=caseid,
                            alpha=case["alpha"],
                            tau=case["tau"],
                            profile=case["profile"],
                            band=case["band"],
                            jitter=jitter,
                            sigma=sigma,
                            method=method,
                            draws=n,
                            accepted=count,
                            rejected=n - count,
                            successes=hits,
                            success_fraction=hits / n,
                            success_low=wlo,
                            success_high=whi,
                            median_error=(
                                float(np.median(finite_err)) if count else np.nan
                            ),
                            q90_error=(
                                float(np.quantile(finite_err, 0.9)) if count else np.nan
                            ),
                            median_selected_h=(
                                float(np.median(selected_h[accepted]))
                                if count
                                else np.nan
                            ),
                            outside_prior=int(
                                np.sum(accepted & ((est < 0.35) | (est > 0.95)))
                            ),
                            interval_coverage=(
                                float(np.mean(covered[accepted]))
                                if count and method != "resolution_only"
                                else np.nan
                            ),
                            scaling_allowance_fraction=(
                                float(np.mean(assumptions[accepted]))
                                if count and method != "resolution_only"
                                else np.nan
                            ),
                            calibrated_count=(
                                int(calibrated.sum())
                                if method != "resolution_only"
                                else 0
                            ),
                            calibrated_exclusions=(
                                int(np.sum(calibrated & ~covered))
                                if method != "resolution_only"
                                else 0
                            ),
                            interval_width=(
                                float(np.median((hi - lo)[accepted]))
                                if count and method != "resolution_only"
                                else np.nan
                            ),
                        )
                    )
                    estimates_matrix.append(est.astype(np.float32))
                    accepted_matrix.append(accepted)
                raw.append(
                    (
                        caseid,
                        float(sigma),
                        int(jitter),
                        np.stack(estimates_matrix, axis=1),
                        np.stack(accepted_matrix, axis=1),
                        chosen.astype(np.int16),
                        blind.astype(np.int16),
                    )
                )
    write("exp30_method_summary.csv", all_rows)
    np.savez_compressed(
        OUT / "exp30_trials.npz",
        case=np.repeat([r[0] for r in raw], n),
        sigma=np.repeat([r[1] for r in raw], n),
        jitter=np.repeat([r[2] for r in raw], n),
        estimates=np.concatenate([r[3] for r in raw]),
        accepted=np.concatenate([r[4] for r in raw]),
        selected=np.concatenate([r[5] for r in raw]),
        blind_selected=np.concatenate([r[6] for r in raw]),
        methods=np.array(METHODS),
    )
    return all_rows


def main():
    # This manifest is written before generating or scoring any trial.
    (OUT / "exp30_design.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    cases, responses, times, indices = realization_tables()
    rows = monte_carlo(cases, responses, times, indices)
    report = dict(
        cases=len(cases),
        monte_carlo_conditions=len(rows) // len(METHODS),
        draws_per_condition=CONFIG["draws"],
        methods=METHODS,
        unique_times=len(times),
        observations_per_trial=16 * len(times) * 3,
        mean_groups=[8, 8],
        selection_has_no_true_order_or_field_access=True,
        confidence_interval="Conditional on independently supplied 3 percent power deviation; not certified by screening.",
    )
    (OUT / "exp30_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
