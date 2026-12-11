#!/usr/bin/env python3
"""Run numerical tests, regenerate simulations, or export figures."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = [
    "26_sampling_visibility_repetition.py",
    "29_initialized_observation_window.py",
    "30_practical_selection.py",
    "30b_summarize_selection.py",
    "31_screening_sensitivity.py",
    "32_same_information_comparison.py",
    "33_calibrated_application.py",
    "34_amplitude_diagnostics.py",
    "35_guaranteed_coupled.py",
    "36_shared_prehistory.py",
    "37_evolved_certified_acquisition.py",
]
PLOTS = [
    "plot_guaranteed_results.py",
    "plot_shared_prehistory.py",
    "plot_mechanism_results.py",
    "plot_evolved_acquisition.py",
    "plot_operating_points.py",
    "export_author_figures.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("check", "figures", "main", "all"), default="check"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    if output == ROOT or any(
        output.is_relative_to(ROOT / name) for name in ("code", "data")
    ):
        parser.error("Choose an output directory outside the source and data folders.")
    output.mkdir(parents=True)
    env = dict(
        os.environ,
        CAPUTO_OUTPUT_DIR=str(output),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(output / "matplotlib_cache"),
    )
    env.pop("PYTHONOPTIMIZE", None)

    def run(*arguments):
        print(f"Running {arguments[0]}", flush=True)
        subprocess.run(
            [sys.executable, *map(str, arguments)], cwd=ROOT, env=env, check=True
        )

    if args.mode == "check":
        run("-m", "pytest", "-q", "-p", "no:cacheprovider", ROOT / "code/tests")
        run(ROOT / "code/check_complete_clearing.py")
        run(ROOT / "code/check_excitation_algebra.py")
    else:
        results = output / "results"
        results.mkdir()
        for source in (ROOT / "data/reference").iterdir():
            if args.mode == "all" or (
                args.mode == "main"
                and source.name.startswith(("exp35_", "exp36_", "exp37_"))
            ):
                continue
            if source.is_file():
                shutil.copy2(source, results / source.name)
        if args.mode in ("main", "all"):
            experiments = EXPERIMENTS if args.mode == "all" else EXPERIMENTS[-3:]
            for filename in experiments:
                run(ROOT / "code/experiments" / filename)
        for filename in PLOTS:
            run(ROOT / "code/plotting" / filename)
        if args.mode in ("main", "all"):
            run(ROOT / "code/compare_results.py", results, "--scope", args.mode)
    print(f"Completed: {output}")


if __name__ == "__main__":
    main()
