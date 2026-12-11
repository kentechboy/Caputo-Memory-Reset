"""Paired interventions branching from one evolved nonlinear prehistory.

This is a deterministic mechanism study, not a certified calibration campaign.
Every branch starts at exactly the same full state. The continuous-sensor
branches also share the same sensor state. Memory clearing changes only the
registers and the compensating coordinate offset in the programmable model.
"""

from pathlib import Path
import sys
import json
import hashlib
import importlib.util
import csv
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "coupled", ROOT / "experiments/35_guaranteed_coupled.py"
)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()
BRANCHES = {
    "uncleared_continuation": (1.0, False),
    "partial_clear_continuous_sensor": (0.03, False),
    "complete_clear_continuous_sensor": (0.0, False),
    "complete_clear_equilibrated_sensor": (0.0, True),
}
LAGS = np.geomspace(1e-6, 3.2e-3, 50)
T = 0.2
H = 0.0128
TIMES = np.unique(np.r_[0.0, LAGS, 4 * LAGS, H])


def integrate(alpha, p, tau, anchor, z0, q0, times, modes=256, rtol=2e-9, atol=2e-12):
    rates, w = c.completed_rates(alpha, modes, 1e-4, 1e8)
    n = len(rates)

    def rhs(t, s):
        z = s[:-2].reshape(n, 2)
        x = anchor + z.sum(axis=0)
        return np.r_[
            (-rates[:, None] * z + w[:, None] * c.field(x, p)).ravel(),
            (x - s[-2:]) / tau,
        ]

    def jac(t, s):
        x = anchor + s[:-2].reshape(n, 2).sum(axis=0)
        j = np.zeros((2 * n + 2, 2 * n + 2))
        j[:-2, :-2] = np.kron(w[:, None] * np.ones((1, n)), c.field_jac(x, p))
        j[np.arange(2 * n), np.arange(2 * n)] -= np.repeat(rates, 2)
        j[-2:, :-2] = np.tile(np.eye(2), (1, n)) / tau
        j[-2:, -2:] = -np.eye(2) / tau
        return j

    sol = solve_ivp(
        rhs,
        (0, float(times[-1])),
        np.r_[z0.ravel(), q0],
        t_eval=times,
        method="BDF",
        jac=jac,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    z = sol.y[:-2].T.reshape(len(times), n, 2)
    x = anchor + z.sum(axis=1)
    q = sol.y[-2:].T
    return x, q, z


def run(alpha, strength, tau, modes=256, rtol=2e-9, atol=2e-12, check_direct=False):
    p = c.actual_params(strength)
    rates, w = c.completed_rates(alpha, modes, 1e-4, 1e8)
    zero = np.zeros((len(rates), 2))
    x, q, z = integrate(
        alpha,
        p,
        tau,
        c.XBAR,
        zero,
        c.XBAR,
        np.r_[0.0, np.geomspace(1e-7, T, 180)],
        modes,
        rtol,
        atol,
    )
    xT, qT, zT = x[-1], q[-1], z[-1]
    branches = {}
    rows = []
    for name, (theta, equilibrate) in BRANCHES.items():
        zp = theta * zT
        anchor = xT - zp.sum(axis=0)
        q0 = xT if equilibrate else qT
        xx, qq, zz = integrate(alpha, p, tau, anchor, zp, q0, TIMES, modes, rtol, atol)
        d = qq[:, 0] - qq[0, 0]
        i1 = np.searchsorted(TIMES, LAGS)
        i4 = np.searchsorted(TIMES, 4 * LAGS)
        exponents = np.full(len(LAGS), np.nan)
        valid = d[i1] * d[i4] > 0
        exponents[valid] = np.log(np.abs(d[i4[valid]] / d[i1[valid]])) / np.log(4)
        # Common diagnostic lag is fixed in advance; it is not a certified design.
        j = int(np.argmin(abs(np.log(LAGS / 1e-3))))
        branches[name] = dict(x=xx, q=qq, exponents=exponents)
        rows.append(
            dict(
                alpha=alpha,
                strength=strength,
                tau=tau,
                branch=name,
                lag=float(LAGS[j]),
                apparent_order=float(exponents[j]),
                order_error=float(exponents[j] - alpha),
                initial_state_jump=float(np.linalg.norm(xx[0] - xT)),
                initial_sensor_jump=float(np.linalg.norm(qq[0] - qT)),
                prehistory_sensor_mismatch=float(np.linalg.norm(qT - xT)),
                initial_x1=float(xT[0]),
                initial_x2=float(xT[1]),
                retention=theta,
            )
        )
    direct_error = None
    if check_direct:
        xt, qt, zt = integrate(
            alpha,
            p,
            tau,
            c.XBAR,
            zero,
            c.XBAR,
            np.r_[0.0, T + TIMES],
            modes,
            rtol,
            atol,
        )
        direct_error = float(
            np.max(np.abs(qt[1:] - branches["uncleared_continuation"]["q"]))
        )
    return branches, rows, direct_error


def main():
    OUT.mkdir(exist_ok=True)
    design = dict(
        prehistory_duration=T,
        monitoring_horizon=H,
        orders=[0.55, 0.70, 0.85],
        strengths=[1.0, 2.0],
        sensor_times=[1e-6, 1e-4],
        branches=BRANCHES,
        lags=LAGS.tolist(),
        initial_state=c.XBAR.tolist(),
        modes=256,
        rate_band=[1e-4, 1e8],
        diagnostic="Clean norm-ratio exponent at a predeclared lag near 1e-3; no certification or noisy estimator comparison.",
        purpose="Evolve common prehistory then compare branch operations without replacing physical state or silently equilibrating the sensor.",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "exp36_design.json").write_text(json.dumps(design, indent=2) + "\n")
    rows = []
    arrays = {"times": TIMES, "lags": LAGS}
    checks = []
    cache = {}
    idx = 0
    for a in design["orders"]:
        for strength in design["strengths"]:
            for tau in design["sensor_times"]:
                b, r, e = run(a, strength, tau, check_direct=True)
                rows += r
                cache[(a, strength, tau)] = b
                checks.append(
                    dict(
                        alpha=a,
                        strength=strength,
                        tau=tau,
                        unsplit_continuation_max_output_difference=e,
                    )
                )
                for name, v in b.items():
                    arrays[f"x_{idx}"] = v["x"]
                    arrays[f"q_{idx}"] = v["q"]
                    arrays[f"exponent_{idx}"] = v["exponents"]
                    idx += 1
                print(
                    "COMPLETED",
                    a,
                    strength,
                    tau,
                    "continuation discrepancy",
                    e,
                    flush=True,
                )
    refinement = []
    for tau in design["sensor_times"]:
        base = cache[(0.7, 2.0, tau)]
        for kind, kw in [
            ("modes", dict(modes=512)),
            ("tolerance", dict(rtol=2e-11, atol=2e-14)),
        ]:
            b, r, _ = run(0.7, 2.0, tau, **kw)
            for name in BRANCHES:
                refinement.append(
                    dict(
                        tau=tau,
                        kind=kind,
                        branch=name,
                        max_output_difference=float(
                            np.max(abs(b[name]["q"] - base[name]["q"]))
                        ),
                        max_exponent_difference=float(
                            np.nanmax(
                                abs(b[name]["exponents"] - base[name]["exponents"])
                            )
                        ),
                    )
                )
            print("REFINED", tau, kind, flush=True)
    for filename, data in [
        ("exp36_results.csv", rows),
        ("exp36_continuation_check.csv", checks),
        ("exp36_refinement.csv", refinement),
    ]:
        with (OUT / filename).open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=data[0])
            wr.writeheader()
            wr.writerows(data)
    np.savez_compressed(OUT / "exp36_trajectories.npz", **arrays)
    summary = dict(
        branches=len(rows),
        initial_state_jump=max(r["initial_state_jump"] for r in rows),
        continuous_sensor_jump=max(
            r["initial_sensor_jump"] for r in rows if "equilibrated" not in r["branch"]
        ),
        continuation_difference=max(
            r["unsplit_continuation_max_output_difference"] for r in checks
        ),
        limitations=[
            "Programmable finite-memory realization, not material memory erasure.",
            "Diagnostic branches at attained states are not a new class-certified campaign.",
            "Deterministic clean responses, not a claim of statistical superiority.",
            "Refinement checks are numerical diagnostics, not rigorous integration enclosures.",
        ],
    )
    (OUT / "exp36_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
