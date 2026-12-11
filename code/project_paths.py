"""Portable locations shared by experiments and plotting entry points."""

from pathlib import Path
import os

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
REFERENCE_DIR = ROOT / "data" / "reference"
OUTPUT_DIR = Path(
    os.environ.get("CAPUTO_OUTPUT_DIR", ROOT / "outputs" / "manual")
).resolve()
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
DIAGNOSTICS_DIR = OUTPUT_DIR / "verification"


def ensure_output_dirs():
    for path in (RESULTS_DIR, FIGURES_DIR, DIAGNOSTICS_DIR):
        path.mkdir(parents=True, exist_ok=True)
