"""Same-history clearing/input designs, with and without known-history age.

Run from Code_and_Data with PYTHONDONTWRITEBYTECODE=1. Output defaults to
 data/revision/exp45_*. Existing outcome files are never overwritten.
All choices below are declared before evaluating outcomes. The first original
receipt S000 is the representative; all 24 original receipts are retained.
"""

from pathlib import Path
import sys
import json
import csv
import hashlib
import argparse
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_paths import REFERENCE_DIR
from solver.intervention_comparison import (
    case_information,
    generic_candidate,
    retained_input_candidate,
    EX,
    MISMATCH,
    GAIN,
    V,
    continuation_enclosure,
)

RADII = (0.04, 0.12, 0.24)
LAGS = 1e-5 * 2.0 ** np.arange(9)
INPUTS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def save(p, x):
    p.write_text(json.dumps(clean(x), indent=2, allow_nan=False) + "\n")


def csvsave(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def representative(rows):
    eligible = [r for r in rows if r["certified"]]
    if eligible:
        return min(eligible, key=lambda r: (r["R"], r["h"], r["radius"], r["input"]))
    usable = [r for r in rows if r["domain_ok"]]
    return min(
        usable or rows,
        key=lambda r: (
            r["epsilon"] if usable else r["domain_value"] / r["radius"],
            r["h"],
            r["radius"],
            r["input"],
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT.parent / "data/revision")
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "exp45_protocol.json").exists():
        raise RuntimeError(
            "Existing exp45 outcome retained; supply a fresh --output directory"
        )
    sources = [
        Path(__file__),
        ROOT / "solver/intervention_comparison.py",
        ROOT / "solver/guaranteed_return.py",
        ROOT / "solver/evolved_acquisition.py",
    ]
    receipts = sorted(REFERENCE_DIR.glob("exp37_calibration_S*.json"))
    protocol = dict(
        representative="S000, first receipt in the original prospective order",
        receipts=[p.name for p in receipts],
        radii=RADII,
        lags=LAGS.tolist(),
        horizon="4h for every candidate",
        inputs=INPUTS,
        input_gain=[GAIN, V],
        gain_scope="Unknown but fixed across repetitions; added only at intervention after the same prehistory.",
        prior=[0.55, 0.85],
        channel=[1.0, 0.0],
        sigma=1e-4,
        width=0.1,
        eta=0.05,
        sensor_time=1e-6,
        restoration=EX,
        sensor_mismatch=MISMATCH,
        calibration_steps=[1e-6, 1e-6],
        initialization="Empty registers at age zero; natural evolved endpoints at T=.2; no instantaneous state change at intervention; sensor remains continuous.",
        methods=[
            "existing arbitrary-register allowance",
            "input-leading refinement using the bounded unforced continuation",
        ],
        analytical_refinement="12 closed bins covering the unchanged prior; added after the initial coarse-prior enclosure to reduce mixing of opposite worst-case endpoints. The coarse results are retained separately. All bins are maximized, with no generating-order input.",
        domain="Strict first-exit bounds, with the same Cartesian radius/lag menu for every method. Noneligible entries are not certified, never impossible.",
        input_range_reason="A logarithmic menu spans drive below, comparable with, and above the original O(1) drive. Continuous domain-boundary calculations additionally cover amplitudes between menu entries. No physical actuator power claim.",
        history_information="The refined retained branch uses known empty-history age and the supplied coefficient/initial-state class; no exact registers, generating order, particular coefficients or sampled derivative extrema.",
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
        receipt_sha256={p.name: digest(p) for p in receipts},
    )
    save(out / "exp45_protocol.json", protocol)
    rows = []
    limits = []
    summaries = []
    case_meta = []
    for path in receipts:
        receipt = json.loads(path.read_text())
        info = case_information(receipt)
        sid = receipt["specimen"]
        case_meta.append(
            dict(
                specimen=sid,
                reference=info["reference"],
                snapshot_gate=info["gate_ok"],
                M_pre=info["M_pre"],
                a00=info["a00"],
                observed_restoration=info["observed_restoration"],
                observed_mismatch=info["observed_mismatch"],
            )
        )
        start = len(rows)
        for radius in RADII:
            for h0 in LAGS:
                h = float(h0)
                for theta in (0.0, 1.0):
                    for u in INPUTS:
                        rows.append(
                            dict(
                                specimen=sid,
                                **generic_candidate(info, radius, h, u, theta),
                            )
                        )
                    atzero = generic_candidate(info, radius, h, 0.0, theta)
                    udom = atzero["input_domain_upper"]
                    if udom > 0:
                        # Evaluate the limiting allowance at the excluded domain boundary.
                        end = generic_candidate(info, radius, h, udom, theta)
                        limits.append(
                            dict(
                                specimen=sid,
                                method="generic",
                                retained=theta,
                                radius=radius,
                                h=h,
                                input_domain_upper=udom,
                                epsilon_infimum=end["epsilon"],
                                monotone=end["epsilon_derivative_numerator"] <= 0,
                                threshold=math.tanh(0.1 * math.log(4) / 4),
                                strict_boundary_excluded=True,
                            )
                        )
                for u in INPUTS[1:]:
                    rows.append(
                        dict(
                            specimen=sid, **retained_input_candidate(info, radius, h, u)
                        )
                    )
                temp = retained_input_candidate(info, radius, h, 1.0)
                udom = temp["input_domain_upper"]
                if udom > 0:
                    end = retained_input_candidate(info, radius, h, udom)
                    limits.append(
                        dict(
                            specimen=sid,
                            method="evolved_continuation",
                            retained=1.0,
                            radius=radius,
                            h=h,
                            input_domain_upper=udom,
                            epsilon_infimum=end["epsilon"],
                            monotone=True,
                            threshold=math.tanh(0.1 * math.log(4) / 4),
                            strict_boundary_excluded=True,
                        )
                    )
        current = rows[start:]
        selectors = [
            ("clear_no_input", "generic", 0.0, 0.0),
            ("retain_no_input", "generic", 1.0, 0.0),
            ("clear_unit_input", "generic", 0.0, 1.0),
            ("retain_unit_input_generic", "generic", 1.0, 1.0),
            ("retain_unit_input_evolved", "evolved_continuation", 1.0, 1.0),
            ("clear_input_menu", "generic", 0.0, None),
            ("retain_input_menu_generic", "generic", 1.0, None),
            ("retain_input_menu_evolved", "evolved_continuation", 1.0, None),
        ]
        for name, method, theta, u in selectors:
            selected = [
                r
                for r in current
                if r["method"] == method
                and r["retained"] == theta
                and (r["input"] == u if u is not None else r["input"] > 0)
            ]
            summaries.append(dict(branch=name, **representative(selected)))
    csvsave(out / "exp45_candidates.csv", rows)
    csvsave(out / "exp45_domain_limits.csv", limits)
    csvsave(out / "exp45_summary.csv", summaries)
    save(out / "exp45_case_information.json", case_meta)
    result = dict(
        candidates=len(rows),
        cases=len(receipts),
        representative=[r for r in summaries if r["specimen"] == "S000"],
        eligible_by_branch={
            name: sum(r["certified"] for r in summaries if r["branch"] == name)
            for name in sorted(set(r["branch"] for r in summaries))
        },
        continuous_limits={
            f"{method}_{theta:g}": dict(
                minimum_epsilon=min(
                    r["epsilon_infimum"]
                    for r in limits
                    if r["method"] == method and r["retained"] == theta
                ),
                candidates_below_threshold=sum(
                    r["epsilon_infimum"] < r["threshold"]
                    for r in limits
                    if r["method"] == method and r["retained"] == theta
                ),
            )
            for method, theta in sorted(
                set((r["method"], r["retained"]) for r in limits)
            )
        },
        snapshot_gate_failures=sum(not r["snapshot_gate"] for r in case_meta),
        statements=[
            "These are sufficient prospective designs, not minimum necessary repetitions.",
            "No nonlinear trajectories or observation noise were simulated in this bound comparison.",
            "Continuous-limit values occur at an excluded first-exit boundary and are not executable designs.",
            "A failed menu or supplied bound does not prove input-only estimation impossible.",
        ],
    )
    save(out / "exp45_summary.json", result)
    print(json.dumps(clean(result), indent=2))


if __name__ == "__main__":
    main()
