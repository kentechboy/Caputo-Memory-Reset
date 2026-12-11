#!/usr/bin/env python3
"""Export the numerical manuscript tables from their archived data."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from solver.guaranteed_return import sufficient_repetitions


def load(path):
    return json.loads((ROOT / path).read_text())


def csv_rows(path):
    with (ROOT / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def coupled_rows():
    base = load("data/reference/exp35_design.json")
    plans = {row["case"]["name"]: row["plan"] for row in base["cases"]}
    remedies = load("data/revision/rev36_remedy_design.json")["designs"]
    order = [
        "baseline",
        "feedback_2x",
        "feedback_4x",
        "restoration_poor",
        "calibration_wide",
        "extra_channel",
    ]
    order += [
        "feedback_2x_local",
        "feedback_2x_fast",
        "feedback_4x_local_fast",
        "feedback_4x_w20",
        "feedback_4x_local_w20",
        "calibration_wide_fast",
        "hidden_plus_channel",
        "prior_wide_stage1",
    ]
    rows = []
    for name in order:
        plan = plans[name] if name in plans else remedies[name]["plan"]
        index = plan["chosen"]
        selected = index >= 0
        if not selected:
            index = int(
                np.argmin(
                    [np.inf if value is None else value for value in plan["allowances"]]
                )
            )
        count = sufficient_repetitions(1e-4, plan) if selected else None
        channels = (
            len(
                next(
                    row["case"]["C"]
                    for row in base["cases"]
                    if row["case"]["name"] == name
                )
            )
            if name in plans
            else len(remedies[name]["case"]["C"])
        )
        rows.append(
            {
                "configuration": name,
                "L": plan["bounds"]["L"],
                "lag": plan["lags"][index],
                "epsilon": plan["allowances"][index],
                "R_suff": count,
                "scalar_readouts": 3 * channels * count if selected else None,
            }
        )
    return rows


def tables():
    screening = load("data/reference/exp32_comparison_summary.json")
    comparisons = []
    for group in ("results", "eligible_results"):
        for method in (
            "calibrated_first_resolved",
            "calibrated_first_with_interval",
            "full_screen",
        ):
            row = screening[group][method]
            comparisons.append(
                {
                    "group": group,
                    "method": method,
                    "returned_percent": 100 * row["acceptance"],
                    "successful_percent": 100 * row["success"],
                    "inaccurate_percent": 100 * row["false_returns"],
                }
            )
    calibration = load(
        "data/revision_corrected/calibration/exp42_finite_summary_all.json"
    )
    calibration_rows = [{"protocol": name, **row} for name, row in calibration.items()]
    return {
        "table3_coupled.csv": coupled_rows(),
        "table4_intervention.csv": load("data/revision/exp45_summary.json")[
            "representative"
        ],
        "table5_operating_points.csv": load(
            "data/revision/exp44_complete_clearing_summary.json"
        )["design_summary"],
        "table6_screening.csv": comparisons,
        "table7_model_reference.csv": csv_rows(
            "data/revision/rev38_model_informed_comparison.csv"
        ),
        "table8_kernel.csv": csv_rows(
            "data/revision/rev41_verified_band_placement.csv"
        ),
        "table9_calibration.csv": calibration_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for CSV tables"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    if output == ROOT or any(
        output.is_relative_to(ROOT / name)
        for name in ("code", "scripts", "tests", "docs", "data")
    ):
        parser.error("Choose an output directory outside the source and data folders.")
    output.mkdir(parents=True)
    for name, rows in tables().items():
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
