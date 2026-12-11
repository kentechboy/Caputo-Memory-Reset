"""Recompute evolved-history designs from saved calibration receipts."""

from pathlib import Path
import sys
import json
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.evolved_acquisition import acquisition
from project_paths import REFERENCE_DIR, RESULTS_DIR, ensure_output_dirs

SETTINGS = {
    "published": {},
    "local": dict(radius=0.04, horizon=0.00256),
    "fast_sensor": dict(tau=1e-7),
    "local_fast_sensor": dict(radius=0.04, horizon=0.00256, tau=1e-7),
}


def main():
    ensure_output_dirs()
    prot = json.loads((REFERENCE_DIR / "exp37_protocol.json").read_text())
    lags = np.array(prot["lags"])
    rows = []
    meta = {}
    for strength in prot["strengths"]:
        for pname in prot["parameter_cases"]:
            for alpha in prot["orders_for_generation_only"]:
                meta[f"S{len(meta):03d}"] = (strength, pname, alpha)
    for sid, (strength, pname, alpha) in meta.items():
        r = json.loads((REFERENCE_DIR / f"exp37_calibration_{sid}.json").read_text())
        for branch in ("partial_continuous", "partial_prepared"):
            theta, prepared = prot["branches"][branch]
            for sname, kw in SETTINGS.items():
                grid = lags[4 * lags <= kw.get("horizon", prot["post_horizon"])]
                a = acquisition(
                    r["snapshot"],
                    r["coefficient_intervals"],
                    r["prior"],
                    grid,
                    theta,
                    prepared,
                    prot["sigma"],
                    prot["width"],
                    prot["eta"],
                    **kw,
                )
                p = a["plan"]
                ok = p["chosen"] >= 0
                rows.append(
                    dict(
                        specimen=sid,
                        strength=strength,
                        parameter_case=pname,
                        alpha_for_scoring_only=alpha,
                        branch=branch,
                        setting=sname,
                        certified=ok,
                        lag=p["lag"] if ok else None,
                        epsilon=p["epsilon"] if ok else None,
                        minimum_allowance=float(min(p["allowances"])),
                        R_sufficient=a["R_sufficient"] if ok else None,
                        reason=p["reason"],
                    )
                )
    with (RESULTS_DIR / "exp40_evolved_remedies.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("rows", len(rows))


if __name__ == "__main__":
    main()
