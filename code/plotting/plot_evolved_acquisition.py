"""Vector figures from saved evolved-history calibration and acquisition results."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_paths import RESULTS_DIR, FIGURES_DIR, ensure_output_dirs

ensure_output_dirs()
plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)
d = pd.read_csv(RESULTS_DIR / "exp37_decisions.csv")
truth = pd.DataFrame(json.loads((RESULTS_DIR / "exp37_truth.json").read_text())).drop(
    columns="actual_parameters"
)
d = d.merge(truth, on="specimen")
fig, ax = plt.subplots(figsize=(3.65, 2.85))
for name, label, col, ls, marker, offset in [
    ("partial_continuous", "Continuous sensor", "#285f82", "-", "o", -0.003),
    ("partial_prepared", "Prepared sensor", "#b35b22", "--", "s", 0.003),
]:
    q = d[(d.strength == 1) & (d.branch == name)]
    g = q.groupby("alpha").R_sufficient
    alpha = np.array(sorted(g.groups))
    lo = g.min().reindex(alpha).to_numpy()
    hi = g.max().reindex(alpha).to_numpy()
    mid = (
        q[q.parameter_case.eq("middle")]
        .set_index("alpha")
        .loc[alpha]
        .R_sufficient.to_numpy()
    )
    ax.errorbar(
        alpha + offset,
        mid,
        yerr=np.array([mid - lo, hi - mid]),
        color=col,
        linestyle=ls,
        marker=marker,
        ms=3.5,
        lw=1,
        elinewidth=0.65,
        capsize=2.2,
        label=label,
    )
ax.set(
    yscale="log",
    xlabel=r"Imposed order $\alpha$",
    ylabel=r"Sufficient repetitions $R$",
    xticks=[0.55, 0.70, 0.80, 0.85],
    ylim=(700, 1.8e7),
)
ax.grid(axis="y", alpha=0.18, lw=0.4)
ax.legend(
    loc="lower left", bbox_to_anchor=(0, 1.015), frameon=False, ncol=1, borderaxespad=0
)
fig.subplots_adjust(left=0.20, right=0.97, bottom=0.19, top=0.79)
fig.savefig(FIGURES_DIR / "evolved_acquisition_A.pdf")
fig.savefig(FIGURES_DIR / "evolved_acquisition_A.png", dpi=600)
plt.close(fig)
fig, ax = plt.subplots(figsize=(3.85, 2.85))
rows = d[
    (d.parameter_case == "middle")
    & (d.alpha == 0.7)
    & d.branch.isin(["partial_continuous", "partial_prepared"])
].sort_values(["strength", "branch"])
components = [
    ("sensor", "Sensor response", "#a9c3d6", ""),
    ("kernel", "Finite kernel", "#cad9b9", "//"),
    ("retention", "Retained memory", "#e1c48f", ".."),
    ("curvature", "Field variation", "#b3a1c8", "xx"),
    ("restoration", "State restoration", "#aeb9ba", "++"),
    ("mismatch", "Sensor initial state", "#d49a8c", "\\\\"),
]
x = np.arange(len(rows))
bottom = np.zeros(len(rows))
for key, label, col, hatch in components:
    vals = rows[key].to_numpy()
    ax.bar(
        x,
        vals,
        bottom=bottom,
        color=col,
        edgecolor="#48515a",
        linewidth=0.3,
        width=0.64,
        label=label,
        hatch=hatch,
    )
    bottom += vals
threshold = np.tanh(0.1 * np.log(4) / 4)
ax.axhline(threshold, color="black", ls="--", lw=0.8)
ax.text(-0.30, threshold + 0.0015, r"$\varepsilon_w$", ha="left", fontsize=7)
ax.set_xticks(
    x,
    ["Base\ncontinuous", "Base\nprepared", "Doubled\ncontinuous", "Doubled\nprepared"],
)
ax.set(ylabel="Response allowance", ylim=(0, 0.058))
ax.grid(axis="y", alpha=0.18, lw=0.4)
ax.set_axisbelow(True)
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.48, 1.01),
    ncol=2,
    frameon=False,
    columnspacing=0.8,
    handlelength=1.4,
    borderaxespad=0,
)
fig.subplots_adjust(left=0.19, right=0.98, bottom=0.21, top=0.72)
fig.savefig(FIGURES_DIR / "evolved_acquisition_B.pdf")
fig.savefig(FIGURES_DIR / "evolved_acquisition_B.png", dpi=600)
plt.close(fig)
