"""Local order intervals after complete clearing at calibrated nonlinear states.

The operating points are input data from the archived finite-memory trajectories.
The post-reset design does not use a bound inferred from those trajectories:
retained registers are exactly zero. Thus the local theorem requires no global
prehistory confinement assumption. The supplied local coefficient intervals,
state/sensor restoration tolerances and kernel family remain required.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import csv
import json
import sys
import importlib.util
import math
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def module(name, fn):
    s = importlib.util.spec_from_file_location(name, ROOT / "experiments" / fn)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


v = module("clearing_vdp", "39_vanderpol_cycle.py")
v.RIGOROUS = True
c = module("clearing_chen", "43_chaotic_attractor.py")
from solver.guaranteed_return import Bounds, design, sufficient_repetitions, infer
from solver.calibrated_window import completed_rates
from project_paths import RESULTS_DIR, ensure_output_dirs

ensure_output_dirs()
DATA = ROOT.parent / "data/revision"
SIGMA = 1e-4
DRAWS = 500
SEED = 2026120501


def csvrows(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def writer(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (RESULTS_DIR / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plan(model, x, C, u0=0.0):
    pmod = v if model == "vdp" else c
    best = None
    for rad, H, tau in pmod.MENU:
        if model == "vdp":
            M, L, a0, norm = v.class_bounds(x, rad, C)
            # Directed interval checks cover this outward margin at every selected point.
            a0 = float(np.nextafter(a0 * (1 - 1e-12), 0.0)) if a0 > 0 else 0.0
        else:
            u = (
                c.excite("XYZ"[int(np.argmax(C[0]))], u0)
                if C.shape[0] == 1
                else np.zeros(7)
            )
            M, L = c.ML([c.iv(z, rad) for z in x], u)
            a0 = c.a0_bound(x, C, u)
            norm = 1.0
        if a0 <= 0:
            continue
        b = Bounds(
            pmod.PRIOR,
            M,
            L,
            a0,
            norm,
            radius=rad,
            horizon=H,
            restoration=pmod.EX,
            M_pre=0.0,
            retained=0.0,
            sensor_time=tau,
            sensor_mismatch=pmod.MISMATCH,
        )
        try:
            p = design(pmod.LAGS[4 * pmod.LAGS <= H], b, 0.1, 0.05, C.shape[0])
        except ValueError:
            continue
        if p["chosen"] < 0:
            continue
        R = sufficient_repetitions(SIGMA, p)
        if best is None or R < best[0]:
            best = (R, p)
    return best


def mc(job):
    model, alpha, j, x, C, u0, R, p = job
    pmod = v if model == "vdp" else c
    nstate = len(x)
    nchan = C.shape[0]
    r, w = completed_rates(alpha, 256, 1e-4, 1e8)
    inh = np.zeros((len(r), nstate))
    h = p["lag"]
    tf = np.unique(np.r_[0.0, np.geomspace(h, 4 * h, 25)])
    rng = np.random.default_rng([SEED, int(10000 * alpha), j, nstate, int(u0)])
    settings = [0.95, 1.0, 1.05] if model == "vdp" else list(range(3))
    rows = []
    for qi, q in enumerate(settings):
        coeff = (
            q
            if model == "vdp"
            else (c.K0 + c.excite("XYZ"[int(np.argmax(C[0]))], u0)) * c.CORNERS[q]
        )
        offs = v.EX * v.e.OFFSETS if model == "vdp" else c.OFFS
        lead = (
            C
            @ (v.field(x, coeff) if model == "vdp" else c.field(x, coeff))
            / gamma(1 + alpha)
        )
        ys = []
        worst = 0.0
        maxdist = 0.0
        for k, off in enumerate(offs):
            if model == "vdp":
                xx, y = v.response(
                    alpha, x + off, inh, r, w, p["bounds"]["sensor_time"], tf, coeff
                )
                maxdist = max(maxdist, float(np.linalg.norm(xx - x, axis=1).max()))
            else:
                y = c.response(
                    alpha, x + off, inh, r, w, p["bounds"]["sensor_time"], tf, coeff
                )
            y = y @ C.T + np.exp(
                -tf[:, None] / p["bounds"]["sensor_time"]
            ) * pmod.MISMATCH * (k - 2) / 2 / np.sqrt(nchan)
            rel = np.linalg.norm(
                y[1:] - y[0] - tf[1:, None] ** alpha * lead, axis=1
            ) / (np.linalg.norm(lead) * tf[1:] ** alpha)
            worst = max(worst, float(rel.max()))
            ys.append(y[[0, 1, -1]])
        for frac in [1.0, 0.5]:
            Rf = max(1, math.ceil(R * frac))
            mean, _ = v.e.exact_cyclic_mean(np.array(ys), Rf)
            delta = SIGMA / math.sqrt(Rf) * math.sqrt(p["chi2_quantile"])
            means = mean[None] + SIGMA / math.sqrt(Rf) * rng.normal(
                size=(DRAWS, 3, nchan)
            )
            est, lo, hi, ret = infer(means, delta, p["epsilon"], pmod.PRIOR, 0.1)
            covered = (lo <= alpha) & (hi >= alpha)
            joint = ret & covered & (hi - lo <= 0.1 + 1e-12)
            rows.append(
                dict(
                    model=model,
                    alpha=alpha,
                    point=j,
                    u0=u0,
                    channel=int(np.argmax(C[0])),
                    coefficient_case=qi,
                    fraction=frac,
                    R_suff=R,
                    R=Rf,
                    draws=DRAWS,
                    returned=int(ret.sum()),
                    joint_success=int(joint.sum()),
                    exclusions=int((ret & ~covered).sum()),
                    realized_over_allowance=worst / p["epsilon"],
                    max_state_distance=maxdist if model == "vdp" else "",
                )
            )
    return rows


def main():
    start = time.time()
    rows = []
    jobs = []
    for model, fn in [
        ("vdp", "rev39_vanderpol_points_rigorous.csv"),
        ("chen", "rev43_points.csv"),
    ]:
        unique = {}
        for z in csvrows(fn):
            key = (float(z["alpha"]), int(z["point"]))
            unique[key] = np.array(
                [
                    float(z[k])
                    for k in (["x1", "x2"] if model == "vdp" else ["X", "Y", "Z"])
                ]
            )
        for (alpha, j), x in sorted(unique.items()):
            for u0 in ([0.0] if model == "vdp" else [0.0, 1.0]):
                plans = []
                for k in range(len(x)):
                    C = np.eye(len(x))[[k]]
                    best = plan(model, x, C, u0)
                    row = dict(
                        model=model,
                        alpha=alpha,
                        point=j,
                        u0=u0,
                        channel=k,
                        feasible=best is not None,
                        theta=0.0,
                        M_pre=0.0,
                        **{f"x{i+1}": float(z) for i, z in enumerate(x)},
                    )
                    if best:
                        R, p = best
                        row.update(
                            R_suff=R,
                            lag=p["lag"],
                            epsilon=p["epsilon"],
                            radius=p["bounds"]["radius"],
                            sensor_time=p["bounds"]["sensor_time"],
                            a0=p["bounds"]["a0"],
                            M=p["bounds"]["M"],
                            L=p["bounds"]["L"],
                        )
                        plans.append((R, k, C, p))
                    rows.append(row)
                if plans and j % 15 == 0:
                    R, k, C, p = min(plans, key=lambda z: z[0])
                    jobs.append((model, alpha, j, x, C, u0, R, p))
        print(
            model,
            "designs complete",
            len(rows),
            "jobs",
            len(jobs),
            "seconds",
            time.time() - start,
            flush=True,
        )
    writer("exp44_complete_clearing_points.csv", rows)
    with ProcessPoolExecutor(max_workers=4) as pool:
        checks = [z for rr in pool.map(mc, jobs) for z in rr]
    writer("exp44_complete_clearing_montecarlo.csv", checks)
    summary = []
    for model in ["vdp", "chen"]:
        for a in [0.85, 0.90]:
            for u in ([0.0] if model == "vdp" else [0.0, 1.0]):
                rs = [
                    z
                    for z in rows
                    if z["model"] == model and z["alpha"] == a and z["u0"] == u
                ]
                best = {}
                for z in rs:
                    if z["feasible"]:
                        best[z["point"]] = min(
                            best.get(z["point"], float("inf")), z["R_suff"]
                        )
                summary.append(
                    dict(
                        model=model,
                        alpha=a,
                        u0=u,
                        feasible_points=len(best),
                        total_points=60,
                        median_R=(
                            float(np.median(list(best.values()))) if best else None
                        ),
                        max_R=max(best.values()) if best else None,
                    )
                )
    out = dict(
        design_summary=summary,
        trials=sum(z["draws"] for z in checks),
        returned=sum(z["returned"] for z in checks),
        joint_success=sum(z["joint_success"] for z in checks),
        exclusions=sum(z["exclusions"] for z in checks),
        largest_realized_fraction=max(z["realized_over_allowance"] for z in checks),
        elapsed_seconds=time.time() - start,
    )
    (RESULTS_DIR / "exp44_complete_clearing_summary.json").write_text(
        json.dumps(out, indent=2)
    )
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
