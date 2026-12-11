"""End-to-end acquisition from evolved prehistory and separate calibration.

Protocol is saved first. Per-specimen quantized calibration and decisions are
saved before any post-intervention trajectories or noisy observations. The
planner receives neither the generating order nor particular coefficients.
"""

from pathlib import Path
import sys
import os
import json
import hashlib
import csv
import math
import importlib.util
import time
import numpy as np
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs
from solver.evolved_acquisition import quantize, acquisition, prehistory_enclosure
from solver.guaranteed_return import infer

spec = importlib.util.spec_from_file_location(
    "shared", ROOT / "experiments/36_shared_prehistory.py"
)
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
c = s.c
T = 0.2
H = 0.0128
PRIOR = [0.55, 0.85]
SIGMA = 1e-4
WIDTH = 0.1
ETA = 0.05
DRAWS = 750
SEED = 2026112407
LAGS = 1e-5 * 2.0 ** np.arange(9)
OFFSETS = 0.0002 * c.OFFSETS
STATE_STEP = 1e-6
SENSOR_STEP = 1e-6
PREPARED_STEP = 1e-7
BRANCHES = {
    "partial_continuous": (0.002, False),
    "partial_prepared": (0.002, True),
    "poor_clearing_prepared": (0.03, True),
    "uncleared_continuous": (1.0, False),
}
PRE_TIMES = np.r_[0.0, np.geomspace(1e-7, T, 180)]
POST_TIMES = np.unique(np.r_[0.0, np.geomspace(1e-7, H, 120), LAGS, 4 * LAGS, H])


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_json(name, x):
    (OUT / name).write_text(
        json.dumps(c.clean_json(x), indent=2, allow_nan=False) + "\n"
    )


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def prehistory(alpha, params, offset, modes=256, rtol=2e-9, atol=2e-12):
    r, w = c.completed_rates(alpha, modes, 1e-4, 1e8)
    x0 = c.XBAR + offset
    x, q, z = s.integrate(
        alpha, params, 1e-6, x0, np.zeros((len(r), 2)), x0, PRE_TIMES, modes, rtol, atol
    )
    return x, q, z, r, w


def branch(alpha, params, pre, theta, prepared, modes=256, rtol=2e-9, atol=2e-12):
    x, q, z, _, _ = pre
    xT = x[-1]
    zp = theta * z[-1]
    anchor = xT - zp.sum(axis=0)
    q0 = q[-1].copy()
    if prepared:
        q0[0] = quantize(xT[0], PREPARED_STEP)
    return s.integrate(
        alpha, params, 1e-6, anchor, zp, q0, POST_TIMES, modes, rtol, atol
    )


def main():
    ensure_output_dirs()
    if (OUT / "exp37_protocol.json").exists():
        raise RuntimeError("Use a new output directory; existing study retained")
    protocol = dict(
        prehistory_duration=T,
        initial_state=c.XBAR.tolist(),
        initial_offsets=OFFSETS.tolist(),
        prior=PRIOR,
        orders_for_generation_only=[0.55, 0.70, 0.80, 0.85],
        strengths=[1.0, 2.0],
        parameter_cases=["middle", "corner_low", "corner_high"],
        branches=BRANCHES,
        lags=LAGS.tolist(),
        sigma=SIGMA,
        width=WIDTH,
        eta=ETA,
        noise_draws=DRAWS,
        noise_seed=SEED,
        budget_factors=[0.5, 1.0, 2.0],
        state_snapshot_step=STATE_STEP,
        sensor_snapshot_step=SENSOR_STEP,
        prepared_output_step=PREPARED_STEP,
        sensor_time=1e-6,
        post_horizon=H,
        prehistory_radius=0.6,
        local_radius=0.12,
        modes=256,
        rate_band=[1e-4, 1e8],
        calibration="Bounded quantized full-state and scalar sensor snapshots of all five evolved preparations; nominal snapshot sets the common reference. Actual alpha and coefficients are absent from planner inputs.",
        acquisition="R repetitions of the five initial-condition/prehistory preparations in deterministic cyclic order. Each repetition evolves to T, then intervenes at its attained state. Preparation duration T*R and observation duration 4*h*R counted separately.",
        source_sha256={
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                Path(__file__),
                ROOT / "solver/evolved_acquisition.py",
                ROOT / "solver/guaranteed_return.py",
                ROOT / "experiments/36_shared_prehistory.py",
                ROOT / "experiments/35_guaranteed_coupled.py",
            ]
        },
    )
    save_json("exp37_protocol.json", protocol)
    protocol_hash = digest(OUT / "exp37_protocol.json")
    print("PROTOCOL_SAVED", protocol_hash, flush=True)
    rng = np.random.default_rng(SEED)
    meta = []
    decisions = []
    checks = []
    results = []
    trials = []
    observations = []
    refinements = []
    continuations = []
    arrays = {"pre_times": PRE_TIMES, "post_times": POST_TIMES}
    cache = {}
    specimen = 0
    start = time.perf_counter()
    for strength in protocol["strengths"]:
        rr = c.ranges(strength)
        enclosure = prehistory_enclosure(rr, PRIOR)
        for pname in protocol["parameter_cases"]:
            params = c.actual_params(strength, pname)
            for alpha in protocol["orders_for_generation_only"]:
                sid = f"S{specimen:03d}"
                specimen += 1
                # These truths are recorded separately and never passed to acquisition().
                meta.append(
                    dict(
                        specimen=sid,
                        alpha=alpha,
                        strength=strength,
                        parameter_case=pname,
                        actual_parameters=params,
                    )
                )
                pres = [prehistory(alpha, params, offset) for offset in OFFSETS]
                xs = np.array([v[0][-1] for v in pres])
                qs = np.array([v[1][-1, 0] for v in pres])
                snapshot = dict(
                    state=quantize(xs, STATE_STEP).tolist(),
                    sensor=quantize(qs, SENSOR_STEP).tolist(),
                    state_step=STATE_STEP,
                    sensor_step=SENSOR_STEP,
                )
                receipt = dict(
                    specimen=sid,
                    protocol_sha256=protocol_hash,
                    snapshot=snapshot,
                    coefficient_intervals=rr,
                    prior=PRIOR,
                    branches={
                        name: acquisition(
                            snapshot,
                            rr,
                            PRIOR,
                            LAGS,
                            theta,
                            prepared,
                            SIGMA,
                            WIDTH,
                            ETA,
                        )
                        for name, (theta, prepared) in BRANCHES.items()
                    },
                )
                save_json(f"exp37_calibration_{sid}.json", receipt)
                receipt_hash = digest(OUT / f"exp37_calibration_{sid}.json")
                for pool, (xx, qq, zz, r, w) in enumerate(pres):
                    arrays[f"{sid}_pre_x_{pool}"] = xx
                    arrays[f"{sid}_pre_q_{pool}"] = qq
                    arrays[f"{sid}_registers_{pool}"] = zz[-1]
                    arrays[f"{sid}_rates"] = r
                    arrays[f"{sid}_weights"] = w
                for name, (theta, prepared) in BRANCHES.items():
                    entry = receipt["branches"][name]
                    pl = entry["plan"]
                    cal = entry["calibration"]
                    bounds = pl["bounds"]
                    post = [branch(alpha, params, pre, theta, prepared) for pre in pres]
                    clean = np.array([v[1][:, 0] for v in post])[:, :, None]
                    for pool, (xx, qq, zz) in enumerate(post):
                        arrays[f"{sid}_{name}_x_{pool}"] = xx
                        arrays[f"{sid}_{name}_q_{pool}"] = qq[:, 0]
                    minidx = (
                        int(np.argmin(pl["allowances"]))
                        if np.any(np.isfinite(pl["allowances"]))
                        else 0
                    )
                    idx = pl["chosen"] if pl["chosen"] >= 0 else minidx
                    component = {k: v[idx] for k, v in pl["terms"].items()}
                    decisions.append(
                        dict(
                            specimen=sid,
                            branch=name,
                            calibration_sha256=receipt_hash,
                            certified=pl["chosen"] >= 0,
                            reference_x1=cal["reference"][0],
                            reference_x2=cal["reference"][1],
                            M=bounds["M"],
                            L=bounds["L"],
                            a0=bounds["a0"],
                            restoration_bound=bounds["restoration"],
                            mismatch_bound=bounds["sensor_mismatch"],
                            M_pre=bounds["M_pre"],
                            domain_bound=pl["ball"],
                            domain_radius=bounds["radius"],
                            lag=pl["lag"],
                            epsilon=pl["epsilon"],
                            minimum_allowance=min(pl["allowances"]),
                            R_sufficient=entry["R_sufficient"],
                            reason=pl["reason"],
                            decomposition_lag=LAGS[idx],
                            **component,
                        )
                    )
                    reference = np.array(cal["reference"])
                    a = c.field(reference, params)[0] / gamma(1 + alpha)
                    h = pl["lag"]
                    actual_relative = np.nan
                    if h is not None:
                        use = (POST_TIMES >= h * (1 - 1e-12)) & (
                            POST_TIMES <= 4 * h * (1 + 1e-12)
                        )
                        d = clean[:, use, 0] - clean[:, 0, 0, None]
                        actual_relative = float(
                            np.max(
                                abs(d - a * POST_TIMES[use] ** alpha)
                                / (abs(a) * POST_TIMES[use] ** alpha)
                            )
                        )
                    register_ratio = max(
                        float(
                            np.max(
                                np.linalg.norm(v[2], axis=2)
                                * v[3][None, :]
                                / v[4][None, :]
                            )
                        )
                        for v in pres
                    )
                    actual_sensor = max(
                        abs(v[1][0, 0] - pre[0][-1, 0]) for pre, v in zip(pres, post)
                    )
                    row = dict(
                        specimen=sid,
                        branch=name,
                        certified=h is not None,
                        prehistory_max_radius=max(
                            float(np.max(np.linalg.norm(v[0] - c.XBAR, axis=1)))
                            for v in pres
                        ),
                        prehistory_bound=enclosure["first_exit_bound"],
                        prehistory_domain=0.6,
                        maximum_register_scaled_norm=register_ratio,
                        register_bound=enclosure["M_pre"],
                        actual_restoration=float(
                            np.max(np.linalg.norm(xs - reference, axis=1))
                        ),
                        restoration_bound=bounds["restoration"],
                        actual_mismatch=actual_sensor,
                        mismatch_bound=bounds["sensor_mismatch"],
                        maximum_post_radius=max(
                            float(np.max(np.linalg.norm(v[0] - reference, axis=1)))
                            for v in post
                        ),
                        local_radius=bounds["radius"],
                        actual_relative_error=actual_relative,
                        response_allowance=pl["epsilon"],
                        maximum_state_jump=max(
                            float(np.linalg.norm(v[0][0] - pre[0][-1]))
                            for pre, v in zip(pres, post)
                        ),
                        maximum_sensor_jump=max(
                            abs(v[1][0, 0] - pre[1][-1, 0])
                            for pre, v in zip(pres, post)
                        ),
                    )
                    checks.append(row)
                    if (
                        pname == "middle"
                        and alpha in [0.55, 0.70, 0.85]
                        and name in ["partial_continuous", "partial_prepared"]
                    ):
                        cache[(strength, alpha, name)] = (pres[0], post[0], pl, params)
                    if name == "uncleared_continuous":
                        pre = pres[0]
                        r = pre[3]
                        x0 = c.XBAR
                        xx, qq, zz = s.integrate(
                            alpha,
                            params,
                            1e-6,
                            x0,
                            np.zeros((len(r), 2)),
                            x0,
                            np.r_[0.0, T + POST_TIMES],
                        )
                        continuations.append(
                            dict(
                                specimen=sid,
                                max_output_difference=float(
                                    np.max(abs(qq[1:, 0] - clean[0, :, 0]))
                                ),
                            )
                        )
                    if h is None:
                        continue
                    ix = np.searchsorted(POST_TIMES, [0, h, 4 * h])
                    R_suff = entry["R_sufficient"]
                    for factor in protocol["budget_factors"]:
                        R = max(1, int(math.ceil(factor * R_suff)))
                        mean, counts = c.exact_cyclic_mean(clean[:, ix, :], R)
                        delta = SIGMA * math.sqrt(pl["chi2_quantile"] / R)
                        noise = SIGMA / math.sqrt(R) * rng.normal(size=(DRAWS, 3, 1))
                        obs = mean[None] + noise
                        mid, lo, hi, ret = infer(
                            obs, delta, pl["epsilon"], PRIOR, WIDTH
                        )
                        joint = (
                            ret
                            & (lo <= alpha)
                            & (hi >= alpha)
                            & ((hi - lo) <= WIDTH)
                            & (abs(mid - alpha) <= WIDTH / 2)
                        )
                        event = np.all(np.linalg.norm(noise, axis=-1) <= delta, axis=-1)
                        rid = len(results)
                        results.append(
                            dict(
                                specimen=sid,
                                branch=name,
                                budget_factor=factor,
                                R_sufficient=R_suff,
                                R=R,
                                lag=h,
                                draws=DRAWS,
                                returned=int(ret.sum()),
                                joint_success=int(joint.sum()),
                                noise_event_count=int(event.sum()),
                                on_event_failures=(
                                    int((event & ~joint).sum()) if R >= R_suff else None
                                ),
                                exclusions=int(
                                    (ret & ~((lo <= alpha) & (hi >= alpha))).sum()
                                ),
                                median_width=(
                                    float(np.median((hi - lo)[ret]))
                                    if ret.any()
                                    else None
                                ),
                                median_error=(
                                    float(np.median(abs(mid[ret] - alpha)))
                                    if ret.any()
                                    else None
                                ),
                                readouts=3 * R,
                                prehistory_time=T * R,
                                observation_time=4 * h * R,
                                calibration_snapshots=5,
                                cyclic_counts=";".join(map(str, counts)),
                            )
                        )
                        observations.append(obs[:, :, 0])
                        trials.append(
                            np.c_[np.full(DRAWS, rid), mid, lo, hi, ret, joint, event]
                        )
                print(
                    "COMPLETED",
                    sid,
                    strength,
                    pname,
                    alpha,
                    "certified",
                    sum(v["plan"]["chosen"] >= 0 for v in receipt["branches"].values()),
                    "elapsed",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    # Fixed primary plans: refinement is verification, never used to redesign.
    for strength, alpha in [(1.0, 0.55), (1.0, 0.85), (2.0, 0.70)]:
        for kind, kw in [
            ("mode_count", dict(modes=512)),
            ("integrator", dict(rtol=2e-11, atol=2e-14)),
        ]:
            params = c.actual_params(strength)
            pre = prehistory(alpha, params, np.zeros(2), **kw)
            for name in ["partial_continuous", "partial_prepared"]:
                _, base, pl, _ = cache[(strength, alpha, name)]
                theta, prepared = BRANCHES[name]
                now = branch(alpha, params, pre, theta, prepared, **kw)
                oldd = base[1][:, 0] - base[1][0, 0]
                newd = now[1][:, 0] - now[1][0, 0]
                selected = None
                if pl["lag"] is not None:
                    ix = np.searchsorted(POST_TIMES, [pl["lag"], 4 * pl["lag"]])
                    selected = float(np.max(abs(newd[ix] - oldd[ix])))
                refinements.append(
                    dict(
                        strength=strength,
                        alpha=alpha,
                        branch=name,
                        kind=kind,
                        prehistory_state_change=float(
                            np.linalg.norm(
                                pre[0][-1] - cache[(strength, alpha, name)][0][0][-1]
                            )
                        ),
                        max_displacement_change=float(np.max(abs(newd - oldd))),
                        selected_displacement_change=selected,
                    )
                )
            print("REFINED", strength, alpha, kind, flush=True)
    save_json("exp37_truth.json", meta)
    for file, rows in [
        ("exp37_decisions.csv", decisions),
        ("exp37_validation.csv", checks),
        ("exp37_results.csv", results),
        ("exp37_refinement.csv", refinements),
        ("exp37_continuation.csv", continuations),
    ]:
        write_csv(file, rows)
    np.savez_compressed(OUT / "exp37_trajectories.npz", **arrays)
    np.savez_compressed(
        OUT / "exp37_trials.npz",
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
        trials=np.concatenate(trials),
        observations=np.stack(observations),
    )
    certified = [v for v in checks if v["certified"]]
    suff = [r for r in results if r["R"] >= r["R_sufficient"]]
    summary = dict(
        protocol_sha256=protocol_hash,
        specimens=len(meta),
        evolved_prehistories=5 * len(meta),
        branch_designs=len(decisions),
        certified_designs=sum(d["certified"] for d in decisions),
        by_branch={
            name: sum(d["certified"] for d in decisions if d["branch"] == name)
            for name in BRANCHES
        },
        sufficient_budget_trials=sum(v["draws"] for v in suff),
        sufficient_budget_returns=sum(v["returned"] for v in suff),
        sufficient_budget_joint_successes=sum(v["joint_success"] for v in suff),
        noise_event_count=sum(v["noise_event_count"] for v in suff),
        on_event_failures=sum(v["on_event_failures"] for v in suff),
        response_bound_failures=sum(
            v["actual_relative_error"] > v["response_allowance"] + 1e-9
            for v in certified
        ),
        calibration_violations=sum(
            v["actual_restoration"] > v["restoration_bound"] + 1e-12
            or v["actual_mismatch"] > v["mismatch_bound"] + 1e-12
            for v in checks
        ),
        prehistory_domain_violations=sum(
            v["prehistory_max_radius"] >= 0.6 for v in checks
        ),
        register_bound_violations=sum(
            v["maximum_register_scaled_norm"] > v["register_bound"] + 1e-10
            for v in checks
        ),
        certified_post_domain_violations=sum(
            v["maximum_post_radius"] >= v["local_radius"] for v in certified
        ),
        maximum_state_jump=max(v["maximum_state_jump"] for v in checks),
        maximum_continuous_sensor_jump=max(
            v["maximum_sensor_jump"] for v in checks if "continuous" in v["branch"]
        ),
        unsplit_continuation_difference=max(
            v["max_output_difference"] for v in continuations
        ),
        elapsed_seconds=time.perf_counter() - start,
        limits=[
            "Computational finite-mode implementation; no physical erasure or hardware validation.",
            "Full-state and sensor telemetry is additional calibration information, separate from noisy acquisition.",
            "Five deterministic prehistory preparations are reused cyclically; no claim of R separately simulated trajectories.",
            "Noise means are sampled exactly at variance sigma^2/R under the Gaussian model.",
            "Sensor preparation changes q but not x; its finer resolution is an explicit additional programmed operation.",
            "Numerical refinement is not a rigorous floating-point trajectory enclosure.",
        ],
    )
    save_json("exp37_summary.json", summary)
    print(json.dumps(c.clean_json(summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
