"""Pooled descriptive results, with per-condition Monte Carlo intervals separate."""

from pathlib import Path
import csv
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()


def main():
    data = np.load(OUT / "exp30_trials.npz")
    with (OUT / "exp30_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    with (OUT / "exp30_method_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    alpha = np.array([float(r["alpha"]) for r in cases])[data["case"]]
    tau = np.array([float(r["tau"]) for r in cases])[data["case"]]
    profile = np.array([r["profile"] for r in cases])[data["case"]]
    band = np.array([r["band"] for r in cases])[data["case"]]
    near = ~np.isin(profile, ["none", "uniform50"])
    groups = dict(
        all=np.ones(len(alpha), bool),
        near_complete=near,
        broad_fast_nominal=near
        & (band == "broad")
        & (tau <= 1e-4)
        & (data["jitter"] == 0),
        broad_fast_jitter=near
        & (band == "broad")
        & (tau <= 1e-4)
        & (data["jitter"] == 1),
        narrow_fast_nominal=near
        & (band == "narrow")
        & (tau <= 1e-4)
        & (data["jitter"] == 0),
        narrow_fast_jitter=near
        & (band == "narrow")
        & (tau <= 1e-4)
        & (data["jitter"] == 1),
        slow=near & (tau == 1e-2),
    )
    result = {}
    for name, mask in groups.items():
        methods = {}
        for j, method in enumerate(data["methods"]):
            accepted = mask & data["accepted"][:, j]
            count = int(accepted.sum())
            error = np.abs(data["estimates"][:, j].astype(float) - alpha)
            good = accepted & (error <= 0.05)
            methods[str(method)] = dict(
                attempts=int(mask.sum()),
                accepted=count,
                acceptance=count / int(mask.sum()),
                successes=int(good.sum()),
                success=int(good.sum()) / int(mask.sum()),
                false_returns=int(np.sum(accepted & ~good)) / int(mask.sum()),
                median=float(np.median(error[accepted])) if count else None,
                q90=float(np.quantile(error[accepted], 0.9)) if count else None,
            )
        result[name] = methods
    calibration = {}
    for group in (
        "all",
        "broad_fast_nominal",
        "broad_fast_jitter",
        "narrow_fast_nominal",
        "narrow_fast_jitter",
    ):

        def include(r):
            if group == "all":
                return True
            bandname = "broad" if group.startswith("broad") else "narrow"
            return (
                r["band"] == bandname
                and float(r["tau"]) <= 1e-4
                and r["jitter"] == str(group.endswith("jitter"))
            )

        selected = [
            r
            for r in rows
            if r["method"] == "projection" and int(r["accepted"]) and include(r)
        ]
        count = sum(int(r["accepted"]) for r in selected)
        calibration[group] = dict(
            accepted=count,
            coverage=sum(
                float(r["interval_coverage"]) * int(r["accepted"]) for r in selected
            )
            / count,
            allowance_holds=sum(
                float(r["scaling_allowance_fraction"]) * int(r["accepted"])
                for r in selected
            )
            / count,
            supported_count=sum(int(r["calibrated_count"]) for r in selected),
            supported_exclusions=sum(int(r["calibrated_exclusions"]) for r in selected),
        )
    with (OUT / "exp30_refinement.csv").open() as f:
        refine = list(csv.DictReader(f))
    report = dict(
        groups=result,
        calibration=calibration,
        max_mode_refinement=max(float(r["max_estimate_128_256"]) for r in refine),
        max_tolerance_refinement=max(
            float(r["max_estimate_tolerance"]) for r in refine
        ),
        invalid_classification_changes=sum(
            int(r["invalid_classification_changes"]) for r in refine
        ),
        pooling="Equal counts per declared grid condition; descriptive, not population acceptance probabilities.",
        confidence="Wilson intervals in exp30_method_summary.csv are per-condition; pooled rates do not assert binomial intervals.",
    )
    (OUT / "exp30_pooled_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
