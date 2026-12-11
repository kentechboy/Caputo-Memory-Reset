"""Check 12-versus-24-bin enclosures of the unchanged order prior."""

from pathlib import Path
import sys
import json
import math
import argparse
import mpmath as mp
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_paths import REFERENCE_DIR
from solver.intervention_comparison import (
    case_information,
    continuation_partition,
    retained_input_candidate,
    kernel_metrics,
    interval_class,
    GAIN,
    V,
    EX,
    MISMATCH,
    up,
    down,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON file; existing evidence is never overwritten",
    )
    out = parser.parse_args().output
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise RuntimeError("Existing refinement evidence retained")
    rows = []
    for path in sorted(REFERENCE_DIR.glob("exp37_calibration_S*.json")):
        rec = json.loads(path.read_text())
        info = case_information(rec)
        for radius in [0.04, 0.12, 0.24]:
            for j in range(9):
                h = 1e-5 * 2**j
                H = 4 * h
                a = retained_input_candidate(info, radius, h, 1.0)
                fine = continuation_partition(
                    info["rr_json"], info["prior"], 0.2, H, 24
                )
                coarse = continuation_partition(
                    info["rr_json"], info["prior"], 0.2, H, 12
                )
                km = kernel_metrics(info["prior"], h, H)
                cb = interval_class(info["rr"], info["reference"], radius)
                q = up(mp.iv.mpf(cb["L"]) * km["kbar"])
                den = down(mp.iv.mpf(1) - q)
                U = (radius - EX - fine["J"] * H) * den / (V * km["kbar"])
                const = a["sensor"] + a["kernel"] + a["curvature"]
                inf_fine = (
                    None
                    if U <= 0
                    else const
                    + (
                        fine["normalized_continuation"]
                        + gamma(1 + info["prior"][1]) * MISMATCH / h ** info["prior"][1]
                    )
                    / (GAIN * U)
                )
                uc = a["input_domain_upper"]
                inf_coarse = (
                    None
                    if uc <= 0
                    else const
                    + (
                        coarse["normalized_continuation"]
                        + gamma(1 + info["prior"][1]) * MISMATCH / h ** info["prior"][1]
                    )
                    / (GAIN * uc)
                )
                rows.append(
                    dict(
                        specimen=rec["specimen"],
                        radius=radius,
                        h=h,
                        J_12=coarse["J"],
                        J_24=fine["J"],
                        P_12=coarse["normalized_continuation"],
                        P_24=fine["normalized_continuation"],
                        limit_12=inf_coarse,
                        limit_24=inf_fine,
                    )
                )
    threshold = math.tanh(0.1 * math.log(4) / 4)
    result = dict(
        check="12 versus24 bins cover the same entire prior; no generating-order input",
        cases=24,
        domain_lag_combinations=len(rows),
        threshold=threshold,
        minimum_limit_12=min(r["limit_12"] for r in rows if r["limit_12"] is not None),
        minimum_limit_24=min(r["limit_24"] for r in rows if r["limit_24"] is not None),
        limit_below_threshold_12=sum(
            r["limit_12"] is not None and r["limit_12"] < threshold for r in rows
        ),
        limit_below_threshold_24=sum(
            r["limit_24"] is not None and r["limit_24"] < threshold for r in rows
        ),
        maximum_relative_J_reduction=max(1 - r["J_24"] / r["J_12"] for r in rows),
        maximum_relative_P_reduction=max(1 - r["P_24"] / r["P_12"] for r in rows),
        all_J_nonincreasing=all(r["J_24"] <= r["J_12"] for r in rows),
        all_P_nonincreasing=all(r["P_24"] <= r["P_12"] for r in rows),
        rows=rows,
    )
    out.write_text(json.dumps(result, indent=2, default=lambda v: v.item()) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "rows"},
            indent=2,
            default=lambda v: v.item(),
        )
    )


if __name__ == "__main__":
    main()
