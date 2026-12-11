"""Vector panels drawn only from the saved shared-prehistory experiment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from project_paths import RESULTS_DIR as DATA, FIGURES_DIR as REPORT, ensure_output_dirs

ensure_output_dirs()
r = pd.read_csv(DATA / "exp36_results.csv")
z = np.load(DATA / "exp36_trajectories.npz")
plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
styles = [
    ("Uncleared continuation", "#444444", "--", "s"),
    ("Partial clearing", "#b35a19", "-.", "^"),
    ("Complete clearing", "#1b4f72", "-", "o"),
    ("Clearing + sensor equilibration", "#4b6f37", ":", "D"),
]
for panel, tau in zip("AB", [1e-6, 1e-4]):
    fig, ax = plt.subplots(figsize=(3.35, 3.5))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.15, top=0.70)
    ids = r.index[(r.alpha == 0.70) & (r.strength == 2) & (r.tau == tau)]
    for i, (label, color, ls, marker) in zip(ids, styles):
        ax.semilogx(
            z["lags"],
            z[f"exponent_{i}"],
            color=color,
            ls=ls,
            marker=marker,
            markevery=8,
            ms=3,
            lw=1.1,
            label=label,
        )
    ax.axhline(0.7, color="black", ls=(0, (1, 3)), lw=0.8)
    ax.text(
        0.97, 0.06, r"$\alpha=0.70$", transform=ax.transAxes, ha="right", fontsize=8
    )
    ax.set(xlabel="Observation lag h", ylabel="Apparent order", ylim=(0.65, 2.05))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.17, lw=0.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        frameon=False,
        handlelength=2.8,
        labelspacing=0.4,
        borderaxespad=0,
    )
    fig.savefig(REPORT / f"coupled_prehistory_{panel}.pdf")
    fig.savefig(REPORT / f"coupled_prehistory_{panel}.png", dpi=180)
    plt.close(fig)
