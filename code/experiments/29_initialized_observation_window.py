"""Residual history, sensor dynamics and independently realized memory.

All estimates remain unclipped.  The known orders are used for evaluation,
not passed to the displacement estimator.  Windows are assessed on a declared
lag grid and are not claimed to be certified by observations alone.
"""

from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import gamma

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from solver.initialized_memory import (
    constant_response,
    mode_response,
    estimate,
    rate_quadrature,
    relative_envelope,
    nonlinear_realization,
)
from solver.reset_clock import caputo_product_integrate, estimate_alpha_clock

from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()
SEED = 20261005
TOLERANCE = 0.03
LAGS = np.geomspace(1e-8, 1e4, 241)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def limits_and_equations():
    checks = {}
    alpha = 0.7
    T = 1.0
    tau = 0.01
    for cleared in (0, 0.1, 0.5, 1):
        for t in (0.0001, 0.01, 0.1):
            H = quad(
                lambda s: (T + t - s) ** (-alpha),
                0,
                T,
                weight="alg",
                wvar=(alpha - 1, 0),
                epsabs=1e-11,
            )[0] / (gamma(alpha) * gamma(1 - alpha))
            D = (
                alpha
                / (gamma(1 + alpha) * gamma(1 - alpha))
                * quad(
                    lambda s: (T + s) ** (alpha - 1),
                    0,
                    t,
                    weight="alg",
                    wvar=(0, -alpha),
                    epsabs=1e-11,
                )[0]
            )
            discrepancy = abs(cleared + (1 - cleared) * D - (1 - (1 - cleared) * H))
            checks[f"initialized_equation_{cleared}_{t}"] = discrepancy
    h = np.array([1e-10, 2e-10])
    checks["fresh_filtered_limit_error"] = abs(
        float(estimate(*constant_response(h, alpha, tau=tau))) - (alpha + 1)
    )
    checks["partial_filtered_limit_error"] = abs(
        float(estimate(*constant_response(h, alpha, cleared=0.1, tau=tau)))
        - (alpha + 1)
    )
    checks["continuation_limit_error"] = abs(
        float(estimate(*constant_response(h, alpha, cleared=0))) - 1
    )
    checks["finite_mode_filtered_limit_error"] = abs(
        float(estimate(*mode_response(h, alpha, tau=tau))) - 2
    )
    checks["finite_mode_direct_limit_error"] = abs(
        float(estimate(*mode_response(h, alpha))) - 1
    )
    checks["sensor_mismatch_limit_error"] = abs(
        float(estimate(*constant_response(h, alpha, tau=tau, mismatch=-0.01))) - 1
    )
    checks["full_reset_exact_power_error"] = max(
        abs(
            estimate(constant_response(LAGS, alpha), constant_response(2 * LAGS, alpha))
            - alpha
        )
    )
    filtered = constant_response(
        np.array([0.001, 0.01, 0.1]), alpha, cleared=0.1, tau=tau, quadrature=160
    )
    finer = constant_response(
        np.array([0.001, 0.01, 0.1]), alpha, cleared=0.1, tau=tau, quadrature=320
    )
    checks["sensor_quadrature_change"] = float(max(abs(filtered - finer)))
    # A separately integrated sensor ODE checks the exact cascade expression.
    times = np.geomspace(1e-6, 0.2, 71)
    solution = solve_ivp(
        lambda t, y: (float(mode_response([t], alpha, cleared=0.4, modes=32)[0]) - y)
        / tau,
        (0, 0.2),
        [0.0],
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
        dense_output=True,
    )
    assert solution.success
    exact = mode_response(times, alpha, cleared=0.4, tau=tau, modes=32)
    checks["independent_sensor_ode_max_error"] = float(
        max(abs(solution.sol(times)[0] - exact))
    )
    assert (
        max(v for k, v in checks.items() if k.startswith("initialized_equation"))
        < 2e-10
    )
    assert checks["full_reset_exact_power_error"] < 3e-14
    assert checks["fresh_filtered_limit_error"] < 2e-8
    assert checks["partial_filtered_limit_error"] < 0.002
    assert checks["continuation_limit_error"] < 2e-8
    assert checks["finite_mode_filtered_limit_error"] < 1e-4
    assert checks["finite_mode_direct_limit_error"] < 1e-4
    assert checks["sensor_mismatch_limit_error"] < 1e-4
    assert checks["sensor_quadrature_change"] < 2e-12
    assert checks["independent_sensor_ode_max_error"] < 3e-10
    return checks


def analytic_sweep():
    rows = []
    refinement = []
    for alpha in (0.4, 0.55, 0.7, 0.85, 0.95):
        for cleared in (0, 0.02, 0.1, 0.5, 0.9, 1):
            for tau in (0, 1e-6, 1e-4, 1e-2):
                ideal = estimate(
                    constant_response(LAGS, alpha, cleared=cleared, tau=tau),
                    constant_response(2 * LAGS, alpha, cleared=cleared, tau=tau),
                )
                estimates = {}
                for modes in (128, 256):
                    d1 = mode_response(
                        LAGS, alpha, cleared=cleared, tau=tau, modes=modes
                    )
                    d2 = mode_response(
                        2 * LAGS, alpha, cleared=cleared, tau=tau, modes=modes
                    )
                    estimates[modes] = estimate(d1, d2)
                    for i, h in enumerate(LAGS):
                        rows.append(
                            dict(
                                alpha=alpha,
                                cleared=cleared,
                                tau=tau,
                                modes=modes,
                                h=h,
                                estimate=estimates[modes][i],
                                ideal_estimate=ideal[i],
                                displacement=d1[i],
                                error=abs(estimates[modes][i] - alpha),
                                implementation_effect=abs(
                                    estimates[modes][i] - ideal[i]
                                ),
                            )
                        )
                refinement.append(
                    dict(
                        alpha=alpha,
                        cleared=cleared,
                        tau=tau,
                        maximum_change=float(max(abs(estimates[128] - estimates[256]))),
                    )
                )
    write("exp29_initialized_sweep.csv", rows)
    write("exp29_mode_refinement.csv", refinement)
    return {
        "cases": len(refinement),
        "rows": len(rows),
        "maximum_128_256_estimate_change": max(r["maximum_change"] for r in refinement),
    }


def window_map():
    hs = np.geomspace(1e-8, 0.5, 181)
    rows = []
    bands = []
    alpha = 0.7
    sensitivity = {str(t): 0 for t in (0.01, 0.03, 0.05, 0.1)}
    for cleared in np.r_[np.geomspace(0.01, 0.5, 16), np.linspace(0.55, 1, 10)]:
        for tau in np.geomspace(1e-8, 0.1, 29):
            d1 = mode_response(hs, alpha, cleared=cleared, tau=tau, modes=256)
            d2 = mode_response(2 * hs, alpha, cleared=cleared, tau=tau, modes=256)
            ahat = estimate(d1, d2)
            # Remove quadrature as a confound: compare against a 512-mode sum.
            fine1 = mode_response(hs, alpha, cleared=cleared, tau=tau, modes=512)
            fine2 = mode_response(2 * hs, alpha, cleared=cleared, tau=tau, modes=512)
            qeffect = max(
                float(max(abs(d1 - fine1) / (cleared * hs**alpha / gamma(1 + alpha)))),
                float(
                    max(
                        abs(d2 - fine2)
                        / (cleared * (2 * hs) ** alpha / gamma(1 + alpha))
                    )
                ),
            )
            # This is a computable envelope plus a convergence indicator, not a
            # proof of an absolute midpoint-quadrature error bound.
            beta = np.maximum(
                relative_envelope(hs, alpha, cleared, tau),
                relative_envelope(2 * hs, alpha, cleared, tau),
            )
            bound = np.full(len(hs), np.inf)
            good = beta < 1
            bound[good] = np.log2((1 + beta[good]) / (1 - beta[good]))
            accepted = abs(ahat - alpha) <= TOLERANCE
            for threshold in sensitivity:
                sensitivity[threshold] += int(
                    np.min(abs(ahat - alpha)) <= float(threshold)
                )
            bounded = bound <= TOLERANCE
            for i, h in enumerate(hs):
                rows.append(
                    dict(
                        alpha=alpha,
                        cleared=cleared,
                        tau=tau,
                        h=h,
                        estimate=ahat[i],
                        error=abs(ahat[i] - alpha),
                        tolerance=TOLERANCE,
                        empirical_usable=bool(accepted[i]),
                        continuum_bound=bound[i],
                        continuum_bound_pass=bool(bounded[i]),
                    )
                )
            # All contiguous intervals are retained, including any gaps.
            groups = np.split(
                np.flatnonzero(accepted),
                np.flatnonzero(np.diff(np.flatnonzero(accepted)) > 1) + 1,
            )
            lengths = [float(np.log10(hs[g[-1]] / hs[g[0]])) for g in groups if len(g)]
            bands.append(
                dict(
                    alpha=alpha,
                    cleared=cleared,
                    tau=tau,
                    usable_points=int(accepted.sum()),
                    lower_h=float(min(hs[accepted])) if accepted.any() else None,
                    upper_h=float(max(hs[accepted])) if accepted.any() else None,
                    number_of_intervals=sum(bool(len(g)) for g in groups),
                    longest_interval_decades=max(lengths, default=0),
                    continuum_bound_points=int(bounded.sum()),
                    quadrature_relative_change=qeffect,
                )
            )
    write("exp29_window_map.csv", rows)
    write("exp29_window_summary.csv", bands)
    (OUT / "exp29_tolerance_sensitivity.json").write_text(
        json.dumps(
            dict(
                conditions=len(bands),
                conditions_with_any_usable_lag=sensitivity,
                domain="0 < 2h <= T",
                fixed_grid=True,
            ),
            indent=2,
        )
    )
    return {
        "conditions": len(bands),
        "conditions_with_window": sum(r["usable_points"] > 0 for r in bands),
        "conditions_without_window": sum(r["usable_points"] == 0 for r in bands),
        "continuum_envelope_conditions_with_window": sum(
            r["continuum_bound_points"] > 0 for r in bands
        ),
        "largest_256_512_relative_response_change": max(
            r["quadrature_relative_change"] for r in bands
        ),
        "domain": "0 < 2h <= T, with T=1; no observation noise",
        "tolerance": TOLERANCE,
    }


def noisy_windows():
    rng = np.random.default_rng(SEED)
    rows = []
    hs = np.geomspace(1e-6, 0.5, 81)
    draws = 2000
    sigma = 1e-4
    tau = 1e-4
    alpha = 0.7
    for cleared in (1, 0.5, 0.1):
        d1 = mode_response(hs, alpha, cleared=cleared, tau=tau, modes=256)
        d2 = mode_response(2 * hs, alpha, cleared=cleared, tau=tau, modes=256)
        for R in (1, 16, 64):
            # These mean errors have the exact law of R independent Gaussian
            # repetitions.  Shared y(0) produces correlated displacement errors.
            error = rng.normal(0, sigma / np.sqrt(R), (draws, len(hs), 3))
            hats = estimate(
                d1 + error[:, :, 1] - error[:, :, 0],
                d2 + error[:, :, 2] - error[:, :, 0],
            )
            for i, h in enumerate(hs):
                finite = np.isfinite(hats[:, i])
                errs = abs(hats[finite, i] - alpha)
                rows.append(
                    dict(
                        alpha=alpha,
                        cleared=cleared,
                        tau=tau,
                        h=h,
                        R=R,
                        sigma=sigma,
                        draws=draws,
                        invalid_fraction=1 - float(np.mean(finite)),
                        median_error=float(np.median(errs)),
                        q90_error=float(np.quantile(errs, 0.9)),
                        probability_within_tolerance=float(
                            np.mean(finite & (abs(hats[:, i] - alpha) <= TOLERANCE))
                        ),
                    )
                )
    write("exp29_noisy_windows.csv", rows)
    return {
        "draws_per_condition": draws,
        "absolute_sigma": sigma,
        "sensor_tau": tau,
        "seed": SEED,
        "rows": len(rows),
    }


def nonlinear():
    hs = np.geomspace(1e-5, 0.5, 81)
    rows = []
    refine = []
    reference = []
    extended = []
    for alpha in (0.55, 0.7, 0.85):
        for cleared in (0, 0.1, 0.5, 1):
            for tau in (0, 1e-4):
                solutions = {}
                for n in (128, 256):
                    s = nonlinear_realization(alpha, cleared, tau, hs, modes=n)
                    solutions[n] = s
                    assert (
                        abs(s["state_jump"]) < 2e-14 and abs(s["output_jump"]) < 2e-14
                    )
                    for i, h in enumerate(hs):
                        rows.append(
                            dict(
                                alpha=alpha,
                                cleared=cleared,
                                tau=tau,
                                modes=n,
                                h=h,
                                estimate=float(s["estimate"][i]),
                                error=float(abs(s["estimate"][i] - alpha)),
                                reset_state=s["reset_state"],
                                field_at_reset=s["field_at_reset"],
                                state_jump=s["state_jump"],
                            )
                        )
                stable = hs >= 1e-4
                refine.append(
                    dict(
                        alpha=alpha,
                        cleared=cleared,
                        tau=tau,
                        max_128_256_estimate_change=float(
                            max(
                                abs(
                                    solutions[128]["estimate"][stable]
                                    - solutions[256]["estimate"][stable]
                                )
                            )
                        ),
                        reset_state_change=abs(
                            solutions[128]["reset_state"]
                            - solutions[256]["reset_state"]
                        ),
                    )
                )
                if cleared == 1 and tau == 0:
                    s = solutions[256]
                    xstar = s["reset_state"]
                    for h in (0.001, 0.005, 0.02):
                        # Same retained state, completely different memory
                        # algorithm.  Integration resolution is separately checked.
                        estimates = []
                        for m in (256, 512, 1024):
                            x = caputo_product_integrate(
                                [xstar],
                                lambda x: 1 - 0.8 * x - 0.2 * x**3,
                                alpha,
                                h / m,
                                2 * m,
                            )
                            estimates.append(estimate_alpha_clock(x[0], x[m], x[2 * m]))
                        direct = nonlinear_realization(alpha, 1, 0, [h], modes=256)
                        reference.append(
                            dict(
                                alpha=alpha,
                                h=h,
                                reset_state=xstar,
                                mode_estimate=float(direct["estimate"][0]),
                                caputo_estimate=estimates[-1],
                                product_integration_change=abs(
                                    estimates[-1] - estimates[-2]
                                ),
                                implementation_difference=abs(
                                    float(direct["estimate"][0]) - estimates[-1]
                                ),
                            )
                        )
    # Solver tolerance is refined independently of the memory quadrature.
    baseline = nonlinear_realization(0.7, 0.5, 1e-4, hs, modes=256)
    tighter = nonlinear_realization(
        0.7, 0.5, 1e-4, hs, modes=256, rtol=2e-11, atol=2e-13
    )
    mask = hs >= 1e-4
    convergence = float(
        max(abs(baseline["estimate"][mask] - tighter["estimate"][mask]))
    )
    # Widen the rate band while retaining the logarithmic spacing, to separate
    # omitted rates from quadrature and time-stepping errors.
    for alpha in (0.55, 0.7, 0.85):
        lags = np.array([0.001, 0.005, 0.02])
        s = nonlinear_realization(
            alpha, 1, 0, lags, modes=512, rate_min=1e-12, rate_max=1e12
        )
        for i, h in enumerate(lags):
            x = caputo_product_integrate(
                [s["reset_state"]],
                lambda x: 1 - 0.8 * x - 0.2 * x**3,
                alpha,
                h / 1024,
                2048,
            )
            caputo = estimate_alpha_clock(x[0], x[1024], x[2048])
            extended.append(
                dict(
                    alpha=alpha,
                    h=h,
                    rate_min=1e-12,
                    rate_max=1e12,
                    modes=512,
                    reset_state=s["reset_state"],
                    mode_estimate=s["estimate"][i],
                    caputo_estimate=caputo,
                    implementation_difference=abs(s["estimate"][i] - caputo),
                )
            )
    write("exp29_nonlinear_modes.csv", rows)
    write("exp29_nonlinear_refinement.csv", refine)
    write("exp29_nonlinear_reference.csv", reference)
    write("exp29_band_extension.csv", extended)
    return {
        "conditions": len(refine),
        "rows": len(rows),
        "max_128_256_estimate_change_h_at_least_1e_4": max(
            r["max_128_256_estimate_change"] for r in refine
        ),
        "maximum_state_change": max(r["reset_state_change"] for r in refine),
        "tolerance_refinement_estimate_change_h_at_least_1e_4": convergence,
        "maximum_independent_caputo_difference": max(
            r["implementation_difference"] for r in reference
        ),
        "maximum_product_integration_refinement_change": max(
            r["product_integration_change"] for r in reference
        ),
        "maximum_extended_band_caputo_difference": float(
            max(r["implementation_difference"] for r in extended)
        ),
        "field": "f(x)=1-0.8x-0.2x^3",
        "prehistory": 1.0,
        "initial_state": 0.0,
        "state_continuity_checked": True,
        "solver": "SciPy BDF with analytic Jacobian",
        "rtol": 2e-9,
        "atol": 2e-11,
    }


def continued_sensor():
    hs = np.geomspace(1e-8, 0.5, 121)
    rows = []
    changes = []
    for tau in (1e-4, 0.01):
        for rho in (0, 0.5, 1):
            s = nonlinear_realization(
                0.7, rho, tau, hs, modes=256, equilibrated_sensor=False
            )
            fine = nonlinear_realization(
                0.7,
                rho,
                tau,
                hs,
                modes=256,
                rtol=2e-11,
                atol=2e-13,
                equilibrated_sensor=False,
            )
            assert s["state_jump"] == 0 and s["output_jump"] == 0
            mask = hs >= 1e-5
            changes.append(
                float(max(abs(s["estimate"][mask] - fine["estimate"][mask])))
            )
            for i, h in enumerate(hs):
                rows.append(
                    dict(
                        alpha=0.7,
                        cleared=rho,
                        tau=tau,
                        h=h,
                        estimate=s["estimate"][i],
                        refined_estimate=fine["estimate"][i],
                        reset_state=s["reset_state"],
                        initial_sensor_value=s["sensor_initial_value"],
                        sensor_mismatch=s["sensor_mismatch"],
                        state_jump=s["state_jump"],
                        output_jump=s["output_jump"],
                    )
                )
    write("exp29_continued_sensor.csv", rows)
    return dict(
        conditions=6,
        rows=len(rows),
        initial_sensor_state="Inherited from a complete prehistory; not reinitialized.",
        max_tolerance_change_h_at_least_1e_5=max(changes),
        time_constants=[1e-4, 0.01],
        state_and_sensor_continuity_checked=True,
    )


def main():
    OUT.mkdir(exist_ok=True)
    checks = limits_and_equations()
    print("Analytic and independent sensor checks:", json.dumps(checks), flush=True)
    summary = dict(
        seed=SEED,
        units="dimensionless: t/T, with T=1 and drive U=1",
        rate_band=[1e-6, 1e6],
        window_error_tolerance=TOLERANCE,
        equations_and_limits=checks,
        analytic_sweep=analytic_sweep(),
    )
    print("Exact initialized and mode sweep complete.", flush=True)
    summary["observation_windows"] = window_map()
    print("Window map:", json.dumps(summary["observation_windows"]), flush=True)
    summary["noise"] = noisy_windows()
    print("Noise repetitions complete.", flush=True)
    summary["nonlinear"] = nonlinear()
    print("Nonlinear implementation:", json.dumps(summary["nonlinear"]), flush=True)
    summary["continued_sensor"] = continued_sensor()
    print("Inherited sensor:", json.dumps(summary["continued_sensor"]), flush=True)
    (OUT / "exp29_validation_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
