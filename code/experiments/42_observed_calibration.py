"""Finite-sample observation-calibration study for the coupled benchmark.

Confidence limits use chi-square noise calibration, inversion of simultaneous
Gaussian bands for an equilibrated first-order sensor step, continuous-uniform
mismatch support, and continuous-uniform timing support. The sensor step
amplitude is known only within a declared interval. Unknown offset, common
capture noise and nonstationarity are NOT inferred away by repeated readout.
The mismatch measurement assumes separate independent analog conversions of
stable held levels; it is not rereading a single noisy digital word.

Acquisition timing shifts are common to the repetitions at each nominal time.
The numerical dense solution is evaluated at the actual shifted times; no
linearized timing perturbation or Gaussian approximation to a sum of jitter
variables is used. This is admissible because the deterministic timing bound
holds for every bounded shift, including common or dependent shifts.

X42_MATRIX=1 runs the eight calibration configurations on the same hidden
devices while reusing each device's five integrated restored responses.
Otherwise X42_NREAD, X42_NBLANK and X42_MISMATCH=declared select one row.
X42_DEVICES and X42_DRAWS default to 100 and 200. Results have the prefix
exp42_finite and do not overwrite the historical calibration output files.
"""

from pathlib import Path
import sys
import os
import json
import math
import time
import importlib.util
import hashlib
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import chi2
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "e35", ROOT / "experiments" / "35_guaranteed_coupled.py"
)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
from solver.guaranteed_return import Bounds, sufficient_repetitions, infer
from solver.calibrated_window import completed_rates
from solver.finite_calibration import (
    noise_scale_upper,
    sensor_time_upper,
    uniform_mismatch_upper,
    uniform_timing_upper,
    jittered_allowance,
)
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()
SEED = 2026120501
N_DEV = int(os.environ.get("X42_DEVICES", 100))
DRAWS = int(os.environ.get("X42_DRAWS", 200))
WIDTH, ETA, ETA_OBS = 0.10, 0.05, 0.04
ETA_CAL = dict(sigma=0.0025, tau=0.0025, mismatch=0.0025, timing=0.0025)
PRIOR = (0.55, 0.85)
HORIZON = 0.0128
RADIUS = 0.12
LAGS = e.LAGS
BASE = dict(
    strength=1.0, C=[[1.0, 0.0]], restoration=0.0002, retained=0.002, prior=list(PRIOR)
)
HIDDEN = dict(
    alpha=(0.58, 0.82),
    sigma=(5e-5, 2e-4),
    tau=(2e-7, 1e-6),
    mismatch=(2e-8, 1e-7),
    jitter=(2e-8, 2e-7),
    step_amplitude=(1.98e-3, 2.02e-3),
)
N_STEP = 20
STEP_AMP_UPPER = 2.02e-3
STEP_T = np.geomspace(2e-8, 2e-5, 40)
N_SNAP = 20
N_TRIG = 50
CLOCK_RES = 1e-9
HELD_LEVEL_ERROR = 0.0


def configurations():
    if os.environ.get("X42_MATRIX") == "1":
        return [
            dict(nread=n, nblank=k, declared=False)
            for n in (1, 10000, 1000000)
            for k in (30, 300)
        ] + [dict(nread=0, nblank=k, declared=True) for k in (30, 300)]
    declared = os.environ.get("X42_MISMATCH") == "declared"
    return [
        dict(
            nread=0 if declared else int(os.environ.get("X42_NREAD", 10000)),
            nblank=int(os.environ.get("X42_NBLANK", 30)),
            declared=declared,
        )
    ]


def tag(c):
    readout = "declared" if c["declared"] else f"read{c['nread']!s}"
    return f"{readout}_blank{c['nblank']}"


def class_bounds():
    rr = e.ranges(1.0)
    r = RADIUS
    x, y = e.XBAR
    flo = (
        rr["U"][0]
        - rr["k"][1] * (x + r)
        - rr["nu"][1] * (x + r) ** 3
        + rr["b"][0] * (y - r)
    )
    fhi = (
        rr["U"][1]
        - rr["k"][0] * (x - r)
        - rr["nu"][0] * (x - r) ** 3
        + rr["b"][1] * (y + r)
    )
    M = math.hypot(max(abs(flo), abs(fhi)), r * (rr["g"][1] + rr["lam"][1]))
    L = math.sqrt(
        (rr["k"][1] + 3 * rr["nu"][1] * (x + r) ** 2) ** 2
        + rr["b"][1] ** 2
        + rr["g"][1] ** 2
        + rr["lam"][1] ** 2
    )
    a0 = max(0.0, rr["U"][0] - rr["k"][1] * x - rr["nu"][1] * x**3 + rr["b"][0] * y)
    return M, L, a0


M_CL, L_CL, A0_CL = class_bounds()


def design_timed(sensor_time, mismatch, jitter, eta=ETA_OBS):
    b = Bounds(
        PRIOR,
        M_CL,
        L_CL,
        A0_CL,
        1.0,
        radius=RADIUS,
        horizon=HORIZON,
        restoration=BASE["restoration"],
        retained=BASE["retained"],
        sensor_time=sensor_time,
        sensor_mismatch=mismatch,
    )
    h = LAGS[4 * LAGS <= HORIZON * (1 + 1e-12)]
    eps, detail = jittered_allowance(h, b, jitter)
    best = (-1, 0.0)
    for j, lag in enumerate(h):
        if not (np.isfinite(eps[j]) and eps[j] < 1):
            continue
        K = (1 + eps[j]) / (1 - eps[j])
        q = K * K * 4 ** (-WIDTH)
        if q >= 1:
            continue
        B1 = (1 - eps[j]) * A0_CL * lag ** PRIOR[1] / gamma(1 + PRIOR[1])
        B4 = B1 * 4 ** PRIOR[1]
        disc = math.sqrt((B4 - B1) ** 2 + 4 * q * B1 * B4)
        d = (1 - q) * B1 * B4 / (2 * (B1 + B4 + disc))
        if d > best[1]:
            best = (j, d)
    j, d = best
    if j < 0:
        return None
    return dict(
        chosen=j,
        lag=float(h[j]),
        epsilon=float(eps[j]),
        delta_limit=d,
        chi2_quantile=float(chi2.ppf(1 - eta / 3, 1)),
    )


def dense_response(alpha, p, tau, retained, offset, pool, rtol=2e-9, atol=2e-12):
    """Same finite-mode equations as study35, with numerical dense evaluation."""
    rates, w = completed_rates(alpha, 256, 1e-4, 1e8)
    n = len(rates)
    xstar = e.XBAR + offset
    angle = 0.15 * (pool - 2)
    direction = np.array([math.cos(angle), math.sin(angle)])
    profile = 0.75 + 0.2 * np.cos(np.log(rates) + pool * 0.3)
    inherited = (
        retained * w[:, None] / rates[:, None] * profile[:, None] * direction[None, :]
    )

    def rhs(t, state):
        u = state[:-2].reshape(n, 2)
        x = xstar + u.sum(axis=0)
        return np.r_[
            (-rates[:, None] * (u + inherited) + w[:, None] * e.field(x, p)).ravel(),
            (x - state[-2:]) / tau,
        ]

    def jac(t, state):
        x = xstar + state[:-2].reshape(n, 2).sum(axis=0)
        jf = e.field_jac(x, p)
        j = np.zeros((2 * n + 2, 2 * n + 2))
        j[:-2, :-2] = np.kron(w[:, None] * np.ones((1, n)), jf)
        j[np.arange(2 * n), np.arange(2 * n)] -= np.repeat(rates, 2)
        j[-2:, :-2] = np.tile(np.eye(2), (1, n)) / tau
        j[-2:, -2:] = -np.eye(2) / tau
        return j

    sol = solve_ivp(
        rhs,
        (0, HORIZON),
        np.r_[np.zeros(2 * n), xstar],
        dense_output=True,
        method="BDF",
        jac=jac,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def calibrate(rng, hid, c):
    sb = noise_scale_upper(
        hid["sigma"] * rng.normal(size=3 * c["nblank"]), ETA_CAL["sigma"]
    )
    # Each response difference subtracts a shared averaged initial reading.
    # The covariance across times is allowed by the simultaneous union bound.
    step_noise = (
        hid["sigma"] / math.sqrt(N_STEP) * (rng.normal(size=len(STEP_T)) - rng.normal())
    )
    y = hid["step_amplitude"] * (1 - np.exp(-STEP_T / hid["tau"])) + step_noise
    tb = sensor_time_upper(STEP_T, y, sb, N_STEP, STEP_AMP_UPPER, ETA_CAL["tau"])
    if c["declared"]:
        mb = HIDDEN["mismatch"][1]
    else:
        mismatch = rng.uniform(-hid["mismatch"], hid["mismatch"], N_SNAP)
        diffs = mismatch + hid["sigma"] * math.sqrt(2 / c["nread"]) * rng.normal(
            size=N_SNAP
        )
        mb = uniform_mismatch_upper(
            diffs, sb, c["nread"], ETA_CAL["mismatch"], HELD_LEVEL_ERROR
        )
    offsets = rng.uniform(-hid["jitter"], hid["jitter"], N_TRIG)
    jb = uniform_timing_upper(
        np.round(offsets / CLOCK_RES) * CLOCK_RES, CLOCK_RES, ETA_CAL["timing"]
    )
    return sb, tb, mb, jb


def main():
    started = time.perf_counter()
    configs = configurations()
    rows = {tag(c): [] for c in configs}
    rr = e.ranges(1.0)
    protocol = dict(
        seed=SEED,
        devices=N_DEV,
        calibrations_per_device=DRAWS,
        configurations=configs,
        hidden_ranges=HIDDEN,
        prior=PRIOR,
        target_width=WIDTH,
        risk_total=ETA,
        risk_observations=ETA_OBS,
        risk_calibration=ETA_CAL,
        step_repetitions=N_STEP,
        step_readout_model="Each response is differenced against an independently converted initial equilibrium reading; difference variance 2*sigma^2/N_STEP and shared-baseline correlation are included.",
        step_times=STEP_T.tolist(),
        step_amplitude_upper=STEP_AMP_UPPER,
        mismatch_resets=N_SNAP,
        timing_samples=N_TRIG,
        clock_resolution=CLOCK_RES,
        held_level_error=HELD_LEVEL_ERROR,
        measurement_model="Independent analog conversions of stable held levels; no shared digitization error. Timing shifts common to repetitions at each time. Gaussian observation means are sampled exactly.",
        source_sha256={
            str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                ROOT / "solver/finite_calibration.py",
                ROOT / "solver/guaranteed_return.py",
            ]
        },
    )
    (OUT / "exp42_finite_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )
    for dev in range(N_DEV):
        drng = np.random.default_rng([SEED, dev])
        hid = {k: float(drng.uniform(*v)) for k, v in HIDDEN.items()}
        p = {k: float(drng.uniform(*v)) for k, v in rr.items()}
        sols = [
            dense_response(
                hid["alpha"],
                p,
                hid["tau"],
                BASE["retained"],
                BASE["restoration"] * e.OFFSETS[k],
                k,
            )
            for k in range(5)
        ]
        mpool = hid["mismatch"] * (np.arange(5) - 2) / 2
        oracle = design_timed(hid["tau"], hid["mismatch"], hid["jitter"], ETA)
        R_or = sufficient_repetitions(hid["sigma"], oracle) if oracle else None
        for ci, c in enumerate(configs):
            seed_id = (
                6 + (c["nblank"] == 300)
                if c["declared"]
                else 2 * (1, 10000, 1000000).index(c["nread"]) + (c["nblank"] == 300)
            )
            rng = np.random.default_rng([SEED, dev, 100 + seed_id])
            cnt = dict(
                cert=0,
                ret=0,
                cov=0,
                joint=0,
                excl=0,
                sig_ok=0,
                tau_ok=0,
                m_ok=0,
                t_ok=0,
                all_calibration_ok=0,
                event_implication_failures=0,
            )
            Rs = []
            widths = []
            noise_events = 0
            for _ in range(DRAWS):
                sb, tb, mb, jb = calibrate(rng, hid, c)
                flags = (
                    sb >= hid["sigma"],
                    tb >= hid["tau"],
                    mb >= hid["mismatch"],
                    jb >= hid["jitter"],
                )
                for name, flag in zip(("sig_ok", "tau_ok", "m_ok", "t_ok"), flags):
                    cnt[name] += int(flag)
                cnt["all_calibration_ok"] += int(all(flags))
                pl = design_timed(tb, mb, jb) if math.isfinite(tb) else None
                if pl is None:
                    continue
                R = sufficient_repetitions(sb, pl)
                cnt["cert"] += 1
                Rs.append(R)
                h = pl["lag"]
                ts = np.r_[
                    0.0,
                    np.array([h, 4 * h])
                    + rng.uniform(-hid["jitter"], hid["jitter"], 2),
                ]
                clean = np.array(
                    [
                        sol.sol(ts)[-2] + mpool[k] * np.exp(-ts / hid["tau"])
                        for k, sol in enumerate(sols)
                    ]
                )
                counts = R // 5 + (np.arange(5) < R % 5)
                mean = counts @ clean / R
                noise = hid["sigma"] / math.sqrt(R) * rng.normal(size=3)
                meas = mean + noise
                delta = sb / math.sqrt(R) * math.sqrt(pl["chi2_quantile"])
                est, lo, hi, ret = infer(
                    meas[None, :, None], delta, pl["epsilon"], list(PRIOR), WIDTH
                )
                noise_ok = bool(np.all(np.abs(noise) <= delta))
                noise_events += int(noise_ok)
                covered = bool(lo[0] <= hid["alpha"] <= hi[0])
                joint = bool(ret[0] and covered and hi[0] - lo[0] <= WIDTH + 1e-12)
                if all(flags) and noise_ok and not joint:
                    cnt["event_implication_failures"] += 1
                if ret[0]:
                    cnt["ret"] += 1
                    cnt["cov"] += int(covered)
                    cnt["excl"] += int(not covered)
                    cnt["joint"] += int(joint)
                    widths.append(float(hi[0] - lo[0]))
            stat = dict(
                dev=dev,
                **{f"true_{k}": v for k, v in hid.items()},
                oracle_lag=oracle and oracle["lag"],
                oracle_R=R_or,
                **cnt,
                draws=DRAWS,
                noise_event_count=noise_events,
                median_R=float(np.median(Rs)) if Rs else None,
                max_R=int(max(Rs)) if Rs else None,
                R_over_oracle=float(np.median(Rs) / R_or) if Rs and R_or else None,
                median_width=float(np.median(widths)) if widths else None,
            )
            rows[tag(c)].append(stat)
        print(
            "device",
            dev,
            "elapsed",
            round(time.perf_counter() - started, 1),
            flush=True,
        )
    summaries = {}
    for c in configs:
        key = tag(c)
        devrows = rows[key]
        e.write_csv(f"exp42_finite_{key}.csv", devrows)
        tot = {
            k: sum(r[k] for r in devrows)
            for k in (
                "cert",
                "ret",
                "cov",
                "joint",
                "excl",
                "sig_ok",
                "tau_ok",
                "m_ok",
                "t_ok",
                "all_calibration_ok",
                "event_implication_failures",
                "noise_event_count",
            )
        }
        tot.update(
            trials=N_DEV * DRAWS,
            devices=N_DEV,
            mismatch_readings=0 if c["declared"] else 2 * N_SNAP * c["nread"],
            step_readings=N_STEP * (len(STEP_T) + 1),
            blank_readings=3 * c["nblank"],
            timing_readings=N_TRIG,
        )
        ro = [r["R_over_oracle"] for r in devrows if r["R_over_oracle"]]
        tot["R_over_oracle_range"] = [min(ro), max(ro)] if ro else None
        tot["median_R_over_oracle"] = float(np.median(ro)) if ro else None
        summaries[key] = tot
        (OUT / f"exp42_finite_summary_{key}.json").write_text(
            json.dumps(e.clean_json(tot), indent=2) + "\n"
        )
    (OUT / "exp42_finite_summary_all.json").write_text(
        json.dumps(e.clean_json(summaries), indent=2) + "\n"
    )
    print(
        "SUMMARY",
        json.dumps(e.clean_json(summaries)),
        "elapsed",
        time.perf_counter() - started,
        flush=True,
    )


if __name__ == "__main__":
    main()
