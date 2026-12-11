"""Export the author-supplied vector figures used in the manuscript."""

from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import FIGURES_DIR, ensure_output_dirs

ensure_output_dirs()
for source in sorted((Path(__file__).resolve().parents[2] / "data/figures").glob("fig*.pdf")):
    shutil.copy2(source, FIGURES_DIR / source.name)
    print(source.name)
