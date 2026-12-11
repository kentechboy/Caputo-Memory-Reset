#!/usr/bin/env python3
"""Compare fresh study outputs with the manuscript's archived numerical data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_results import compare_array

ROOT = Path(__file__).resolve().parents[1]
METADATA = {
    "source_sha256",
    "script_sha256",
    "helper_sha256",
    "validator_sha256",
    "elapsed_seconds",
    "seconds",
    "environment",
    "input_signature",
    "case_source",
    "mean_output_source",
}
STUDIES = (
    "coupled-remedies",
    "preparation-checks",
    "evolved-remedies",
    "model-reference",
    "kernel",
    "calibration",
    "complete-clearing",
    "intervention",
    "acquisition-cost",
)


def reference_files(study):
    data = ROOT / "data"
    if study == "calibration":
        for path in sorted(
            (data / "revision_corrected/calibration").glob("exp42_finite_*")
        ):
            yield path, path.name
    elif study == "acquisition-cost":
        for path in sorted((data / "revision/exp46_cost").glob("exp46_*")):
            if path.name != "exp46_protocol_clarification.json":
                yield path, path.name
    else:
        prefix, replacement = {
            "coupled-remedies": ("rev36_remedy_", "exp36_"),
            "preparation-checks": ("rev37_", "exp37_"),
            "evolved-remedies": ("rev40_", "exp40_"),
            "model-reference": ("rev38_model_informed_", "exp38_repaired_"),
            "kernel": ("rev41_verified_", "exp41_verified_"),
            "complete-clearing": (
                "exp44_complete_clearing_",
                "exp44_complete_clearing_",
            ),
            "intervention": ("exp45_", "exp45_"),
        }[study]
        for path in sorted((data / "revision").glob(prefix + "*")):
            if path.name == "exp45_cost_interface.json":
                # Frozen input to study 46, checked by check_acquisition_cost.py.
                continue
            name = path.name.replace(prefix, replacement, 1)
            if study == "model-reference" and "_bank_" in path.name:
                name = path.name.replace(
                    "rev38_model_informed_bank_", "exp38_nonlinear_bank_", 1
                )
            yield path, name


def compare_json(expected, actual, label):
    if isinstance(expected, dict):
        keys = set(expected) - METADATA
        if not isinstance(actual, dict) or keys != set(actual) - METADATA:
            raise AssertionError(f"JSON fields differ: {label}")
        for key in sorted(keys):
            compare_json(expected[key], actual[key], f"{label}/{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise AssertionError(f"JSON lengths differ: {label}")
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare_json(left, right, f"{label}/{i}")
    elif isinstance(expected, bool):
        if actual is not expected:
            raise AssertionError(f"JSON logical value differs: {label}")
    elif isinstance(expected, int):
        if type(actual) is not int or actual != expected:
            raise AssertionError(f"JSON count differs: {label}: {expected} vs {actual}")
    elif isinstance(expected, float):
        if not np.isclose(expected, actual, rtol=1e-9, atol=1e-12, equal_nan=True):
            raise AssertionError(f"JSON values differ: {label}: {expected} vs {actual}")
    elif expected != actual:
        raise AssertionError(f"JSON values differ: {label}: {expected!r} vs {actual!r}")


def compare_file(reference, result):
    if not result.is_file():
        raise AssertionError(f"Missing regenerated output: {result}")
    if reference.suffix == ".csv":
        left, right = pd.read_csv(reference), pd.read_csv(result)
        if list(left.columns) != list(right.columns):
            raise AssertionError(f"CSV columns differ: {result.name}")
        for column in left:
            if column == "enclosure_file":
                # Archived kernel results use a different filename prefix.
                left[column] = left[column].str.replace(
                    "rev41_verified_", "exp41_verified_", regex=False
                )
            compare_array(
                left[column].to_numpy(),
                right[column].to_numpy(),
                f"{result.name}/{column}",
            )
    elif reference.suffix == ".npz":
        with (
            np.load(reference, allow_pickle=False) as left,
            np.load(result, allow_pickle=False) as right,
        ):
            if set(left.files) != set(right.files):
                raise AssertionError(f"Array names differ: {result.name}")
            for key in left.files:
                if key in METADATA:
                    continue
                if key == "checks":
                    compare_json(
                        json.loads(str(left[key])),
                        json.loads(str(right[key])),
                        f"{result.name}/{key}",
                    )
                else:
                    compare_array(left[key], right[key], f"{result.name}/{key}")
    elif reference.suffix == ".json":
        expected = json.loads(reference.read_text())
        actual = json.loads(result.read_text())
        compare_json(expected, actual, result.name)
    else:
        raise ValueError(f"Unsupported result format: {reference.suffix}")
    return {
        "reference": str(reference.relative_to(ROOT)),
        "result": result.name,
        "byte_identical": reference.read_bytes() == result.read_bytes(),
        "status": "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, help="Optional new comparison JSON")
    args = parser.parse_args()
    checks = [
        compare_file(reference, args.results / name)
        for reference, name in reference_files(args.study)
    ]
    if not checks:
        raise AssertionError("No archived files selected")
    result = {
        "status": "PASS",
        "study": args.study,
        "rtol": 1e-9,
        "atol": 1e-12,
        "metadata_excluded": sorted(METADATA),
        "files": checks,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
