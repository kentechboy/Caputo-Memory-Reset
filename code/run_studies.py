#!/usr/bin/env python3
"""Regenerate the additional manuscript studies in separate output folders."""

import argparse
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "coupled-remedies": "36_remedy_validation.py",
    "preparation-checks": "37_independent_adversarial.py",
    "evolved-remedies": "40_evolved_remedies.py",
    "model-reference": "38_parametric_comparison.py",
    "kernel": "41_oustaloup_kernel.py",
    "calibration": "42_observed_calibration.py",
    "complete-clearing": "44_complete_clearing.py",
    "intervention": "45_intervention_comparison.py",
    "acquisition-cost": "46_acquisition_cost.py",
}


def commands(study, results):
    command = [sys.executable, str(ROOT / "code/experiments" / STUDIES[study])]
    if study in {"intervention", "acquisition-cost"}:
        command += ["--output", str(results)]
    yield command
    if study == "intervention":
        yield [
            sys.executable,
            str(ROOT / "code/experiments/45_intervention_refinement.py"),
            "--output",
            str(results / "exp45_refinement.json"),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, action="append", required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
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
    status = {
        "status": "FAIL",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "scipy",
                "pandas",
                "matplotlib",
                "mpmath",
                "pymittagleffler",
            )
        },
        "steps": [],
    }
    started = time.perf_counter()
    try:
        for study in dict.fromkeys(args.study):
            folder = output / study
            folder.mkdir()
            results = folder / "results"
            env = dict(
                os.environ,
                CAPUTO_OUTPUT_DIR=str(folder),
                PYTHONDONTWRITEBYTECODE="1",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                MPLBACKEND="Agg",
                MPLCONFIGDIR=str(folder / "matplotlib_cache"),
            )
            env.pop("PYTHONOPTIMIZE", None)
            # Ambient exploratory options must not change the manuscript protocol.
            for key in list(env):
                if key.startswith(("X38_", "X41_", "X42_")):
                    del env[key]
            if study == "calibration":
                env["X42_MATRIX"] = "1"
            for number, command in enumerate(commands(study, results), 1):
                print(f"{study}: {Path(command[1]).name}", flush=True)
                before = time.perf_counter()
                with (folder / f"run_{number}.log").open("w") as log:
                    run = subprocess.run(
                        command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                status["steps"].append(
                    {
                        "study": study,
                        "command": [
                            str(Path(command[1]).relative_to(ROOT)),
                            *command[2:],
                        ],
                        "exit_code": run.returncode,
                        "seconds": time.perf_counter() - before,
                    }
                )
                if run.returncode:
                    raise subprocess.CalledProcessError(run.returncode, command)
        status["status"] = "PASS"
    finally:
        status["elapsed_seconds"] = time.perf_counter() - started
        (output / "run_summary.json").write_text(json.dumps(status, indent=2) + "\n")
    print(f"PASS: {output}")


if __name__ == "__main__":
    main()
