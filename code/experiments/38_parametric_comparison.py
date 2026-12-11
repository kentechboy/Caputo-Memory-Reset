"""Paired order inference with a supplied nonlinear model and class bounds.

The model-informed method is supplied all six field coefficients, preparations,
memory and sensor parameters. It estimates alpha alone over the declared prior,
using actual nonlinear forward solutions. This is deliberately more information
than the class-bound method. No nuisance-parameter Wilks approximation is used.

Its ideal confidence set is {a: ||W(d-m(a))/sd||^2 <= chi2_.95(2)}. Under the
specified correct forward model and Gaussian observation law this set contains
the true alpha with probability .95. Numerically, nonlinear solutions are
interpolated on a global, truth-independent alpha grid; every component of the
spline residual set is found from polynomial roots. Mid-cell solves, a refined
grid, direct endpoint solves, and tighter solver tolerances assess numerical
error. Those tests do not make the interpolant an interval-certified enclosure.

The class-bound rule receives exactly the same three noisy readings. A second
model-informed calculation omits the cubic term to assess this particular model
misspecification. Empty sets are an explicit model-discrepancy signal; a nonempty
set alone is not a model validation. Historical local-surrogate outputs remain
in data/revision and the old script in experiments/archive, not in this result.
"""

from pathlib import Path
import sys
import os
import math
import time
import importlib.util
import json
import csv
import hashlib
import inspect
import numpy as np
import scipy
from scipy.interpolate import CubicSpline
from scipy.stats import chi2, beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def imp(name, filename):
    s = importlib.util.spec_from_file_location(name, ROOT / "experiments" / filename)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


e = imp("e35", "35_guaranteed_coupled.py")
e36 = imp("e36", "36_remedy_validation.py")
from solver.guaranteed_return import sufficient_repetitions, infer
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

SEED = 2026120503
SIGMA = 1e-4
PRIOR = (0.55, 0.85)
ALPHAS = (0.6037, 0.7051, 0.7962)
# Neither grid endpoint nor spacing depends on the generating order or outputs.
GRID = np.linspace(*PRIOR, 61)
MID = (GRID[:-1] + GRID[1:]) / 2
DRAWS = int(os.environ.get("X38_DRAWS", "500"))
KEYS = ("U", "k", "nu", "b", "lam", "g")
W = np.linalg.inv(np.linalg.cholesky(np.eye(2) + np.ones((2, 2))))
THRESHOLD = float(chi2.ppf(0.95, 2))


def mean_output(alpha, p, case, times, **solver_kwargs):
    rows = []
    C = np.asarray(case["C"])
    for pool in range(5):
        _, s, _ = e.response(
            alpha,
            p,
            case["tau"],
            case["retained"],
            case["restoration"] * e.OFFSETS[pool],
            pool,
            times,
            **solver_kwargs,
        )
        m = case["mismatch"] * (pool - 2) / 2 * np.ones(len(C)) / math.sqrt(len(C))
        rows.append(s @ C.T + np.exp(-times[:, None] / case["tau"]) * m)
    y = np.mean(rows, axis=0)
    return (y[1:] - y[0]).ravel()


def confidence_components(y, sd, spline, threshold=THRESHOLD):
    """All connected components of the *spline* residual set over the whole prior.

    On each alpha cell, the squared whitened residual is degree six. Roots are
    found in a unit-scaled cell, not by thresholding sampled alpha values.
    """
    segments = []
    for i, (lo, hi) in enumerate(zip(spline.x[:-1], spline.x[1:])):
        h = hi - lo
        coef = spline.c[:, i, :][::-1].copy()  # coefficient for powers 0,1,2,3
        coef[0] -= y
        coef *= h ** np.arange(4)[:, None]
        z = coef @ W.T / sd
        q = np.zeros(7)
        for j in range(z.shape[1]):
            term = np.polynomial.polynomial.polymul(z[:, j], z[:, j])
            q[: len(term)] += term
        q[0] -= threshold
        # Polynomial roots include every interpolant threshold crossing in this cell.
        rr = np.polynomial.polynomial.polyroots(
            np.polynomial.polynomial.polytrim(q, tol=1e-13)
        )
        roots = sorted(
            {
                0.0,
                1.0,
                *[
                    float(np.clip(r.real, 0, 1))
                    for r in rr
                    if abs(r.imag) < 1e-7 and -1e-9 < r.real < 1 + 1e-9
                ],
            }
        )
        for a, b in zip(roots[:-1], roots[1:]):
            if np.polynomial.polynomial.polyval((a + b) / 2, q) <= 1e-8:
                seg = [lo + h * a, lo + h * b]
                if segments and abs(segments[-1][1] - seg[0]) < 2e-10:
                    segments[-1][1] = seg[1]
                else:
                    segments.append(seg)
    return segments


def contains(components, alpha):
    return any(lo <= alpha <= hi for lo, hi in components)


def width(components):
    return None if not components else components[-1][1] - components[0][0]


def cp(success, n):
    return [
        0.0 if success == 0 else float(beta.ppf(0.025, success, n - success + 1)),
        1.0 if success == n else float(beta.ppf(0.975, success + 1, n - success)),
    ]


def bank_signature(case, p, times):
    inputs = dict(
        case=case,
        coefficients=p,
        times=times.tolist(),
        grid=GRID.tolist(),
        mean_output_source=inspect.getsource(mean_output),
        source_sha256={
            str(f.relative_to(ROOT.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (
                ROOT / "experiments/35_guaranteed_coupled.py",
                ROOT / "solver/calibrated_window.py",
            )
        },
    )
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def make_bank(case, p, times, label):
    cache = OUT / (f"exp38_nonlinear_bank_{label}.npz")
    signature = bank_signature(case, p, times)
    if cache.exists():
        z = np.load(cache)
        if "input_signature" in z.files and str(z["input_signature"]) == signature:
            assert np.array_equal(z["grid"], GRID)
            return (
                CubicSpline(GRID, z["values"]),
                CubicSpline(z["fine_grid"], z["fine_values"]),
                dict(json.loads(str(z["checks"]))),
            )
        print("REBUILD incompatible cache", label, flush=True)
    t0 = time.perf_counter()
    values = []
    midvalues = []
    for i, a in enumerate(GRID):
        values.append(mean_output(a, p, case, times))
        if i % 15 == 0:
            print(
                "BANK",
                label,
                i,
                "seconds",
                round(time.perf_counter() - t0, 1),
                flush=True,
            )
    coarse = CubicSpline(GRID, np.array(values))
    for i, a in enumerate(MID):
        midvalues.append(mean_output(a, p, case, times))
        if i % 15 == 0:
            print(
                "MID",
                label,
                i,
                "seconds",
                round(time.perf_counter() - t0, 1),
                flush=True,
            )
    err = np.max(np.abs(coarse(MID) - midvalues))
    fg = np.sort(np.r_[GRID, MID])
    fv = np.empty((len(fg), 2))
    fv[::2] = values
    fv[1::2] = midvalues
    fine = CubicSpline(fg, fv)
    checks = dict(
        max_midcell_absolute_response_error=float(err),
        coarse_grid_step=0.005,
        refined_grid_step=0.0025,
        full_forward_responses=len(fg),
        coefficient_linearization=False,
        truth_informed_grid=False,
    )
    np.savez(
        cache,
        input_signature=signature,
        grid=GRID,
        values=np.array(values),
        fine_grid=fg,
        fine_values=fv,
        checks=json.dumps(checks),
    )
    return coarse, fine, checks


def sensitivity_check(case, p, times, alpha):
    base = mean_output(alpha, p, case, times)
    cols = []
    rr = e.ranges(case["strength"])
    for k in KEYS:
        h = 0.01 * (rr[k][1] - rr[k][0])
        up = dict(p)
        down = dict(p)
        up[k] += h
        down[k] -= h
        cols.append(
            (
                mean_output(alpha, up, case, times)
                - mean_output(alpha, down, case, times)
            )
            / (2 * h)
            * (rr[k][1] - rr[k][0])
        )
    J = np.array(cols).T
    sv = np.linalg.svd(W @ J, compute_uv=False)
    h = 1e-4
    ja = (
        W
        @ (
            mean_output(alpha + h, p, case, times)
            - mean_output(alpha - h, p, case, times)
        )
        / (2 * h)
    )
    residual = ja - (W @ J) @ np.linalg.lstsq(W @ J, ja, rcond=None)[0]
    return dict(
        alpha=alpha,
        displacement_observations=2,
        nuisance_coefficients=6,
        scaled_nuisance_singular_values=sv.tolist(),
        nuisance_row_rank=int(np.linalg.matrix_rank(W @ J)),
        alpha_derivative_projection_residual=float(
            np.linalg.norm(residual) / np.linalg.norm(ja)
        ),
        interpretation="Local sensitivity check only. With two displacements the six-nuisance Wilks comparison is not a regular identifiable fit; the new comparator supplies coefficients.",
    )


def main():
    ensure_output_dirs()
    started = time.perf_counter()
    rows = []
    verification = []
    trials = []
    designs = []
    for ci, strength in enumerate([1.0, 2.0]):
        cname = "reference" if strength == 1 else "feedback_2x"
        case = dict(e36.BASE, strength=strength, name=cname)
        _, _, plan = e36.plan_for(case, 0.12, 0.0128, 0.10)
        h = plan["lag"]
        times = np.array([0.0, h, 4 * h])
        Rs = sufficient_repetitions(SIGMA, plan)
        R = 5 * math.ceil(Rs / 5)
        sd = SIGMA / math.sqrt(R)
        p = e.actual_params(strength)
        models = {"correct": p, "no_cubic": dict(p, nu=0.0)}
        banks = {}
        for name, pp in models.items():
            banks[name] = make_bank(case, pp, times, f"{cname}_{name}")
            checks = dict(
                banks[name][2],
                class_=cname,
                model=name,
                noise_sd_of_mean=sd,
                midcell_error_over_sd=banks[name][2][
                    "max_midcell_absolute_response_error"
                ]
                / sd,
            )
            verification.append(checks)
        designs.append(
            dict(
                class_=cname,
                R=R,
                R_sufficient=Rs,
                times=times.tolist(),
                prior=list(PRIOR),
                coefficients=p,
                preparation_and_sensor=case,
                allowance=plan["epsilon"],
                readouts=3 * R,
            )
        )
        verification.append(
            dict(class_=cname, sensitivity=sensitivity_check(case, p, times, 0.7051))
        )
        for ai, alpha in enumerate(ALPHAS):
            truth = mean_output(alpha, p, case, times)
            rng = np.random.default_rng([SEED, ci, ai])
            raw = np.vstack([np.zeros((1, 1)), truth[:, None]])[None] + sd * rng.normal(
                size=(DRAWS, 3, 1)
            )
            y = (raw[:, 1:] - raw[:, :1]).reshape(DRAWS, 2)
            delta = sd * math.sqrt(plan["chi2_quantile"])
            est, lo, hi, ret = infer(raw, delta, plan["epsilon"], PRIOR, 0.10)
            k = int((ret & (lo <= alpha) & (alpha <= hi)).sum())
            nret = int(ret.sum())
            rows.append(
                dict(
                    class_=cname,
                    alpha=alpha,
                    method="class_bound",
                    R=R,
                    readouts=3 * R,
                    draws=DRAWS,
                    returned=nret,
                    covered=k,
                    coverage_all=k / DRAWS,
                    coverage_returned=k / max(nret, 1),
                    empty_fraction=1 - nret / DRAWS,
                    median_hull_width=(
                        float(np.median((hi - lo)[ret])) if nret else None
                    ),
                    coverage_cp95=cp(k, DRAWS),
                )
            )
            for name, pp in models.items():
                coarse, fine, _ = banks[name]
                comps = [confidence_components(yy, sd, fine) for yy in y]
                covered = np.array([contains(c, alpha) for c in comps])
                got = np.array([bool(c) for c in comps])
                ww = [width(c) for c in comps if c]
                k = int(covered.sum())
                nret = int(got.sum())
                maxdiff = 0.0
                toperror = 0.0
                endpointchecks = []
                # Grid refinement compares *the same* observations; no truth-based interval grid.
                for j in range(min(20, DRAWS)):
                    c0 = confidence_components(y[j], sd, coarse)
                    c1 = comps[j]
                    if c0 and c1:
                        maxdiff = max(
                            maxdiff,
                            max(abs(c0[0][0] - c1[0][0]), abs(c0[-1][1] - c1[-1][1])),
                        )
                    elif bool(c0) != bool(c1):
                        maxdiff = float("inf")
                for j in range(min(3, DRAWS)):
                    for a in ([comps[j][0][0], comps[j][-1][1]] if comps[j] else []):
                        exact = mean_output(a, pp, case, times)
                        inter = fine(a)
                        err = float(np.linalg.norm(W @ (exact - inter)) / sd)
                        toperror = max(toperror, err)
                        endpointchecks.append(
                            dict(
                                draw=j,
                                alpha_endpoint=a,
                                whitened_prediction_error=err,
                                exact_residual_stat=float(
                                    np.sum((W @ (y[j] - exact) / sd) ** 2)
                                ),
                            )
                        )
                verification.append(
                    dict(
                        class_=cname,
                        generating_alpha=alpha,
                        model=name,
                        max_grid_refinement_endpoint_change=maxdiff,
                        max_direct_endpoint_prediction_error_in_noise_units=toperror,
                        direct_endpoint_checks=endpointchecks,
                    )
                )
                rows.append(
                    dict(
                        class_=cname,
                        alpha=alpha,
                        method=f"known_model_{name}",
                        R=R,
                        readouts=3 * R,
                        draws=DRAWS,
                        returned=nret,
                        covered=k,
                        coverage_all=k / DRAWS,
                        coverage_returned=k / max(nret, 1),
                        empty_fraction=1 - nret / DRAWS,
                        median_hull_width=float(np.median(ww)) if ww else None,
                        coverage_cp95=cp(k, DRAWS),
                    )
                )
                for j, c in enumerate(comps):
                    trials.append(
                        dict(
                            class_=cname,
                            alpha=alpha,
                            model=name,
                            draw=j,
                            mean_readings_relative_to_noiseless_initial_value=raw[
                                j, :, 0
                            ].tolist(),
                            displacements=y[j].tolist(),
                            components=c,
                            contains_truth=bool(covered[j]),
                            class_rule_return=bool(ret[j]),
                            class_rule_lo=float(lo[j]),
                            class_rule_hi=float(hi[j]),
                        )
                    )
            # Tighter integrator tolerance at non-grid order is an actual numerical check.
            tight = mean_output(alpha, p, case, times, rtol=2e-11, atol=2e-14)
            verification.append(
                dict(
                    class_=cname,
                    generating_alpha=alpha,
                    integrator_error_in_noise_units=float(
                        np.linalg.norm(W @ (truth - tight)) / sd
                    ),
                )
            )
            print(
                "COMPLETE",
                cname,
                alpha,
                "seconds",
                round(time.perf_counter() - started, 1),
                flush=True,
            )
        (OUT / "exp38_repaired_progress.json").write_text(
            json.dumps(
                dict(rows=rows, verification=verification), indent=2, allow_nan=False
            )
        )
    with (OUT / "exp38_repaired_comparison.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    result = dict(
        seed=SEED,
        draws_per_condition=DRAWS,
        sigma=SIGMA,
        generating_orders=list(ALPHAS),
        declared_order_range=list(PRIOR),
        environment=dict(
            python=sys.version, numpy=np.__version__, scipy=scipy.__version__
        ),
        designs=designs,
        statistic="absolute squared whitened displacement residual",
        threshold=THRESHOLD,
        degrees_of_freedom=2,
        model_information="All six coefficients and exact preparation/sensor/memory values supplied; alpha alone unknown.",
        numerical_scope="Confidence sets evaluated through global nonlinear-response splines; all spline interval components resolved. Numerical checks are not interval certification of the nonlinear forward map.",
        solver=dict(
            method="BDF",
            modes=256,
            rate_min=1e-4,
            rate_max=1e8,
            rtol=2e-9,
            atol=2e-12,
            tight_rtol=2e-11,
            tight_atol=2e-14,
        ),
        source_sha256={
            str(f.relative_to(ROOT.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (
                Path(__file__),
                ROOT / "experiments/35_guaranteed_coupled.py",
                ROOT / "experiments/36_remedy_validation.py",
                ROOT / "solver/guaranteed_return.py",
                ROOT / "solver/calibrated_window.py",
            )
        },
        verification=verification,
        elapsed_seconds=time.perf_counter() - started,
    )
    (OUT / "exp38_repaired_validation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    (OUT / "exp38_repaired_trials.json").write_text(json.dumps(trials))
    print("FINISHED", round(time.perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    main()
