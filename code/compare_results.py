"""Compare regenerated numeric datasets with immutable reference data.

Metadata containing source hashes, design hashes, and elapsed time changes on
repackaging or rerunning. All other primary JSON content is compared as well.
"""

from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/reference"
RTOL, ATOL = 1e-9, 1e-12
METADATA = {
    "source_sha256",
    "design_sha256_before_simulation",
    "elapsed_seconds",
    "protocol_sha256",
}
# File hashes recorded inside outputs change with last-bit floating-point differences
# and with the platform path separator; the hashed files are themselves compared.
HASH_COLUMN_SUFFIX = "_sha256"
# *_refinement.csv files store differences between two numerical resolutions
# (order 1e-7 to 1e-6). Such differences of nearly equal solutions vary at the
# 1e-11 level across platforms and SciPy builds, so they use a looser absolute
# tolerance. Primary results keep RTOL/ATOL.
REFINEMENT_ATOL = 1e-9


def compare_array(a, b, label, atol=ATOL):
    if a.shape != b.shape:
        raise AssertionError(f"Shape differs: {label}: {a.shape} vs {b.shape}")
    if a.dtype.kind in "biu" and b.dtype.kind in "biu":
        same = np.array_equal(a, b)
    elif a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
        same = np.allclose(a, b, rtol=RTOL, atol=atol, equal_nan=True)
    else:
        same = np.array_equal(a.astype(str), b.astype(str))
    if not same:
        raise AssertionError(f"Values differ: {label}")


def compare_json(a, b, label):
    if isinstance(a, dict):
        ka, kb = set(a) - METADATA, set(b) - METADATA
        if ka != kb:
            raise AssertionError(f"Keys differ: {label}")
        for key in ka:
            compare_json(a[key], b[key], f"{label}/{key}")
    elif isinstance(a, list):
        if len(a) != len(b):
            raise AssertionError(f"List length differs: {label}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare_json(x, y, f"{label}/{i!s}")
    elif isinstance(a, (float, int)) and not isinstance(a, bool):
        if not np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True):
            raise AssertionError(f"Numeric metadata differs: {label}: {a} vs {b}")
    elif a != b:
        raise AssertionError(f"Metadata differs: {label}")


def compare(results, scope):
    records = []
    for ref in sorted(REFERENCE.iterdir()):
        if scope == "main" and not ref.name.startswith(("exp35_", "exp36_", "exp37_")):
            continue
        if ref.suffix not in (".csv", ".npz", ".json"):
            continue
        out = results / ref.name
        if not out.is_file():
            raise AssertionError(f"Missing regenerated file: {out.name}")
        exact = ref.read_bytes() == out.read_bytes()
        record = {"file": ref.name, "byte_identical": exact}
        if ref.suffix == ".csv":
            a, b = pd.read_csv(ref), pd.read_csv(out)
            if list(a.columns) != list(b.columns):
                raise AssertionError(f"Columns differ: {ref.name}")
            for col in a:
                if col.endswith(HASH_COLUMN_SUFFIX):
                    continue
                atol = REFINEMENT_ATOL if ref.name.endswith("_refinement.csv") else ATOL
                compare_array(
                    a[col].to_numpy(), b[col].to_numpy(), f"{ref.name}/{col}", atol
                )
        elif ref.suffix == ".npz":
            with (
                np.load(ref, allow_pickle=False) as a,
                np.load(out, allow_pickle=False) as b,
            ):
                if set(a.files) != set(b.files):
                    raise AssertionError(f"Array keys differ: {ref.name}")
                all_exact = True
                for key in a.files:
                    compare_array(a[key], b[key], f"{ref.name}/{key}")
                    if a[key].dtype.kind in "fc":
                        all_exact &= np.array_equal(a[key], b[key], equal_nan=True)
                    else:
                        all_exact &= np.array_equal(a[key], b[key])
                record["arrays_identical"] = bool(all_exact)
        else:
            compare_json(
                json.loads(ref.read_text()), json.loads(out.read_text()), ref.name
            )
        record["status"] = "PASS"
        records.append(record)
    if not records:
        raise AssertionError("No datasets compared")
    return {
        "status": "PASS",
        "scope": scope,
        "rtol": RTOL,
        "atol": ATOL,
        "refinement_csv_atol": REFINEMENT_ATOL,
        "ignored_json_metadata": sorted(METADATA),
        "files": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--scope", choices=("main", "all"), default="main")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    report = compare(args.results, args.scope)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
