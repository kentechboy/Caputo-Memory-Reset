"""Exact-response tests of observation visibility and repeated sampling.

Orders are used to score estimates, not to select the observation lag."""

from __future__ import annotations
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.special import gamma
from scipy.stats import chi2
from pymittagleffler import mittag_leffler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.reset_clock import caputo_product_integrate, estimate_alpha_clock

from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()
SEED = 20261004


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ml(t, alpha, rate=1.0):
    return np.array(
        [
            float(np.real(mittag_leffler(-rate * float(v) ** alpha, alpha, 1.0)))
            for v in np.atleast_1d(t)
        ]
    )


def q_batch(triplets):
    d1 = triplets[..., 1, :] - triplets[..., 0, :]
    d2 = triplets[..., 2, :] - triplets[..., 0, :]
    den = np.sum(d1 * d1, axis=-1)
    q = np.sum(d1 * d2, axis=-1) / np.maximum(den, np.finfo(float).tiny)
    return np.where(q > 0, np.log2(np.maximum(q, np.finfo(float).tiny)), np.nan)


def visibility():
    rows = []
    alpha = 0.35
    for eps in (0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0):
        for h in np.geomspace(1e-9, 0.1, 81):
            t = np.array([0.0, h, 2 * h])
            y = eps * t**alpha / gamma(1 + alpha) + t ** (2 * alpha) / gamma(
                1 + 2 * alpha
            )
            est = estimate_alpha_clock(y[0], y[1], y[2])
            rows.append(
                dict(
                    alpha=alpha,
                    sensor_epsilon=eps,
                    h=h,
                    estimate=est,
                    displacement=float(y[1]),
                    leading_visible=bool(eps),
                )
            )
    assert (
        max(abs(r["estimate"] - 2 * alpha) for r in rows if r["sensor_epsilon"] == 0)
        < 2e-15
    )
    write("exp26_visibility.csv", rows)
    return {
        "invisible_estimate": 2 * alpha,
        "true_order": alpha,
        "field": "f(x1,x2)=(1,x1)",
        "initial_state": [0, 0],
        "sensor": "C=(epsilon,1)",
        "exact_state": "(t^alpha/Gamma(1+alpha),t^(2alpha)/Gamma(1+2alpha))",
    }


def acquisition():
    rows = []
    alpha, rate = 0.7, 1.2
    # Nested fixed acquisition grids. Every lag uses actual solver samples.
    lags = 2.0 ** (-np.arange(4, 12))
    for dt in 2.0 ** (-np.arange(8, 16)):
        n = int(round(2 * max(lags) / dt))
        states = caputo_product_integrate(
            np.array([1.0]), lambda x: -rate * x, alpha, dt, n
        )
        for h in lags:
            k = int(round(h / dt))
            if k < 1 or abs(k * dt - h) > 1e-12:
                continue
            exact = ml([0, h, 2 * h], alpha, rate)
            truth_est = estimate_alpha_clock(*exact)
            est = estimate_alpha_clock(states[0], states[k], states[2 * k])
            rows.append(
                dict(
                    alpha=alpha,
                    rate=rate,
                    dt=dt,
                    h=h,
                    steps_per_lag=k,
                    estimate=est,
                    exact_estimate=truth_est,
                    integration_effect=abs(est - truth_est),
                    exact_bias=abs(truth_est - alpha),
                )
            )
    write("exp26_fixed_acquisition.csv", rows)
    # Each grid fixes dt while h varies. This is separate from dt=h/m studies.
    return {
        "rows": len(rows),
        "minimum_dt": min(r["dt"] for r in rows),
        "maximum_integration_effect": max(r["integration_effect"] for r in rows),
    }


def diffusive():
    rows = []
    alpha, rmin, rmax = 0.7, 1e-4, 1e4
    hgrid = np.geomspace(1e-8, 1e5, 131)
    for n in (64, 128, 256):
        edges = np.linspace(np.log(rmin), np.log(rmax), n + 1)
        rates = np.exp((edges[:-1] + edges[1:]) / 2)
        weights = (
            np.sin(np.pi * alpha) / np.pi * rates ** (1 - alpha) * (edges[1] - edges[0])
        )
        # Independent finite-dimensional ODE realization z'_k=-r_k z_k+1.
        for h in hgrid:
            d1 = np.sum(weights * (-np.expm1(-rates * h)) / rates)
            d2 = np.sum(weights * (-np.expm1(-rates * 2 * h)) / rates)
            rows.append(
                dict(
                    alpha=alpha,
                    rmin=rmin,
                    rmax=rmax,
                    modes=n,
                    h=h,
                    estimate=np.log2(d2 / d1),
                    relative_response_error=abs(d1 / (h**alpha / gamma(1 + alpha)) - 1),
                )
            )
    write("exp26_diffusive.csv", rows)
    a = [r for r in rows if r["modes"] == 128]
    b = [r for r in rows if r["modes"] == 256]
    return {
        "smallest_lag_estimate": a[0]["estimate"],
        "largest_lag_estimate": a[-1]["estimate"],
        "max_128_256_order_difference": max(
            abs(x["estimate"] - y["estimate"]) for x, y in zip(a, b)
        ),
        "rate_band": [rmin, rmax],
        "time_units": "dimensionless",
    }


def repetition(rng):
    rows = []
    alpha, h = 0.7, 0.02
    amplitude = np.array([1.0, -0.6, 0.3])
    clean = ml([0, h, 2 * h], alpha)[:, None] * amplitude[None, :]
    d = float(np.linalg.norm(clean[1] - clean[0]))
    clean_hat = float(q_batch(clean))
    draws = 2000
    for rho in (0.0, 0.8):
        temporal = rho ** np.abs(np.arange(3)[:, None] - np.arange(3)[None, :])
        chol = np.linalg.cholesky(temporal)
        for fraction in (0.1, 0.4):
            sigma = fraction * d / np.sqrt(3)
            for R in (2, 4, 8, 16, 32, 64):
                errors = (
                    np.einsum("ij,brjc->bric", chol, rng.normal(size=(draws, R, 3, 3)))
                    * sigma
                )
                y = clean[None, None, :, :] + errors
                mean_est = q_batch(y.mean(axis=1))
                d1, d2 = y[:, :, 1] - y[:, :, 0], y[:, :, 2] - y[:, :, 0]
                s1, s2 = d1.sum(axis=1), d2.sum(axis=1)
                den = np.sum(s1 * s1, axis=1) - np.sum(d1 * d1, axis=(1, 2))
                num = np.sum(s1 * s2, axis=1) - np.sum(d1 * d2, axis=(1, 2))
                valid = (den > 0) & (num > 0) & np.isfinite(num) & np.isfinite(den)
                cross = np.full(draws, np.nan)
                cross[valid] = np.log2(num[valid] / den[valid])
                for method, estimates in (
                    ("average", mean_est),
                    ("distinct_pairs", cross),
                ):
                    finite = np.isfinite(estimates)
                    err = np.abs(estimates[finite] - alpha)
                    rows.append(
                        dict(
                            alpha=alpha,
                            h=h,
                            rho=rho,
                            noise_fraction=fraction,
                            repetitions=R,
                            draws=draws,
                            method=method,
                            clean_estimate=clean_hat,
                            invalid_fraction=1 - float(finite.mean()),
                            outside_order_fraction=float(
                                np.mean(
                                    (estimates[finite] <= 0) | (estimates[finite] > 1)
                                )
                            ),
                            median_error=float(np.median(err)),
                            q90_error=float(np.quantile(err, 0.9)),
                            mean_estimate=float(np.mean(estimates[finite])),
                        )
                    )
    write("exp26_repetition.csv", rows)
    return {
        "draws_per_condition": draws,
        "clean_estimate": clean_hat,
        "largest_invalid_fraction": max(r["invalid_fraction"] for r in rows),
    }


def select_lag(observations, lags, sigma, family_probability=0.05):
    """First statistically resolved lag; no field or order is supplied.

    A simultaneous probabilistic radius for each mean observation is delta.
    If the observed displacement exceeds 10 delta, the clean displacement
    exceeds 8 delta, as required by the quotient perturbation proof. A
    Bonferroni radius covers all three samples at every declared lag. This
    controls observation noise, not visibility or nonlinear bias.
    """
    R, _, _, p = observations.shape
    radius = (
        sigma
        / np.sqrt(R)
        * np.sqrt(chi2.ppf(1 - family_probability / (3 * len(lags)), p))
    )
    threshold = (10 * radius) ** 2
    means = observations.mean(axis=0)
    est = q_batch(means)
    energy = np.sum((means[:, 1] - means[:, 0]) ** 2, axis=-1)
    accepted = (energy > threshold) & np.isfinite(est)
    indices = np.flatnonzero(accepted)
    return (int(indices[0]) if len(indices) else None), est, energy, threshold


def output_only(rng):
    lags = np.array([1, 2, 4, 8, 16, 32, 64]) * 0.001
    sigma, R, ncases = 0.004, 16, 400
    rows = []
    for trial in range(ncases):
        alpha = float(rng.uniform(0.35, 0.95))
        rate = float(np.exp(rng.uniform(np.log(0.2), np.log(2.5))))
        amplitude = rng.normal(size=3)
        times = np.unique(np.concatenate(([0.0], lags, 2 * lags)))
        clean = ml(times, alpha, rate)[:, None] * amplitude[None, :]
        y = clean[None, :, :] + rng.normal(scale=sigma, size=(R, len(times), 3))
        observations = np.stack(
            [
                y[:, [0, np.searchsorted(times, h), np.searchsorted(times, 2 * h)], :]
                for h in lags
            ],
            axis=1,
        )
        chosen, est, energy, threshold = select_lag(observations, lags, sigma)
        for k, h in enumerate(lags):
            rows.append(
                dict(
                    trial=trial,
                    alpha=alpha,
                    rate=rate,
                    h=h,
                    repetitions=R,
                    sigma=sigma,
                    estimate=float(est[k]),
                    displacement_energy=float(energy[k]),
                    threshold=float(threshold),
                    selected=chosen == k,
                    all_rejected=chosen is None,
                    finite=bool(np.isfinite(est[k])),
                )
            )
    write("exp26_output_only.csv", rows)
    chosen = [r for r in rows if r["selected"]]
    return {
        "cases": ncases,
        "accepted_cases": len(chosen),
        "rejected_cases": ncases - len(chosen),
        "median_selected_error": float(
            np.median([abs(r["estimate"] - r["alpha"]) for r in chosen])
        ),
        "q90_selected_error": float(
            np.quantile([abs(r["estimate"] - r["alpha"]) for r in chosen], 0.9)
        ),
        "lag_grid": lags.tolist(),
        "repetitions": R,
        "absolute_sigma": sigma,
        "simultaneous_observation_error_probability": 0.05,
        "interpretation": "Detectability gate does not certify Cf(x*) != 0 or small nonlinear bias.",
    }


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary = dict(
        seed=SEED,
        visibility=visibility(),
        fixed_acquisition=acquisition(),
        diffusive=diffusive(),
        repetition=repetition(rng),
        output_only=output_only(rng),
    )
    (OUT / "exp26_validation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
