"""Plot the corrected operating-point data in the author's manuscript style."""

from pathlib import Path
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from project_paths import ensure_output_dirs, FIGURES_DIR

ensure_output_dirs()
DATA = Path(__file__).resolve().parents[2] / "data/revision"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#7B4B8C"
GREY = "#555555"
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.6,
        "axes.edgecolor": "black",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    }
)
fig, axs = plt.subplots(2, 2, figsize=(6, 4.85))
fig.subplots_adjust(
    left=0.085, right=0.985, bottom=0.10, top=0.95, wspace=0.34, hspace=0.52
)
d = pd.read_csv(DATA / "exp44_complete_clearing_points.csv")
ax = axs[0, 0]
q = d[(d.model == "vdp") & (d.alpha == 0.85)]
for ch, col, mark, label in [
    (0, BLUE, "o", "First state"),
    (1, ORANGE, "s", "Second state"),
]:
    z = q[(q.channel == ch) & q.feasible]
    ax.semilogy(
        z.point,
        z.R_suff,
        linestyle="none",
        marker=mark,
        mfc="white",
        mew=0.7,
        ms=3,
        color=col,
        label=label,
    )
ax.set(
    xlabel="Operating-point index",
    ylabel=r"Sufficient repetitions $R_{\rm suff}$",
    ylim=(70, 1e8),
)
ax.legend(
    loc="upper center",
    ncol=2,
    frameon=False,
    handletextpad=0.3,
    columnspacing=0.8,
    labelspacing=0.2,
)
ax = axs[0, 1]
for u, col, mark, label in [
    (0, PURPLE, "^", "No input"),
    (1, GREEN, "D", "Unit input"),
]:
    z = (
        d[(d.model == "chen") & (d.alpha == 0.85) & (d.u0 == u) & d.feasible]
        .groupby("point")
        .R_suff.min()
    )
    ax.semilogy(
        z.index,
        z.values,
        linestyle="none",
        marker=mark,
        mfc="white",
        mew=0.7,
        ms=3,
        color=col,
        label=label,
    )
ax.set(
    xlabel="Operating-point index", ylabel="Smallest sufficient count", ylim=(150, 1e9)
)
ax.legend(
    loc="upper center",
    ncol=2,
    frameon=False,
    handletextpad=0.3,
    columnspacing=0.8,
    labelspacing=0.2,
)
ax = axs[1, 0]
r = pd.read_csv(DATA / "rev43_uncleared_control.csv")
q = r[r.alpha == 0.85]
for i, (theta, u, col, mark) in enumerate(
    [
        (1, 0, GREY, "o"),
        (0.002, 0, BLUE, "s"),
        (1, 1, ORANGE, "^"),
        (0.002, 1, GREEN, "D"),
    ]
):
    z = q[(q.theta == theta) & (q.u0 == u)].apparent_order.to_numpy()
    ax.plot(
        np.linspace(i - 0.18, i + 0.18, len(z)),
        z,
        linestyle="none",
        marker=mark,
        ms=2,
        mfc="none",
        mew=0.55,
        alpha=0.5,
        color=col,
    )
    ax.plot([i - 0.22, i + 0.22], [np.median(z)] * 2, color=col, lw=1.2)
ax.axhline(0.85, ls=":", color=GREY, lw=0.7)
ax.set(
    xticks=range(4),
    xticklabels=["Keep\nno input", "Clear\nno input", "Keep\ninput", "Clear\ninput"],
    ylabel="Apparent order",
    ylim=(0.60, 1.085),
)
ax.text(
    0.98,
    0.97,
    r"$\alpha=0.85$",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=7.5,
    color=GREY,
)
ax.text(
    0.98,
    0.045,
    "Clearing: 0.2% retained",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=7,
    color=GREY,
)
ax = axs[1, 1]
r = pd.read_csv(DATA / "exp44_complete_clearing_montecarlo.csv")
r = r[r.fraction == 1]
for i, (model, u, col, mark) in enumerate(
    [("vdp", 0, BLUE, "o"), ("chen", 0, PURPLE, "^"), ("chen", 1, GREEN, "D")]
):
    z = r[(r.model == model) & (r.u0 == u)].realized_over_allowance.to_numpy()
    ax.plot(
        np.linspace(i - 0.18, i + 0.18, len(z)),
        z,
        linestyle="none",
        marker=mark,
        mfc="none",
        ms=3,
        mew=0.7,
        color=col,
    )
ax.axhline(1, color="black", ls=(0, (4, 3)), lw=0.8)
ax.set(
    xticks=range(3),
    xticklabels=["van der Pol", "Chen\nno input", "Chen\ninput"],
    ylabel="Response error / allowance",
    ylim=(0, 1.08),
    xlim=(-0.45, 2.45),
)
ax.text(
    0.03,
    0.90,
    "Both generating orders",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=7.5,
    color=GREY,
)
for i, ax in enumerate(axs.flat):
    ax.tick_params(which="major", length=3, width=0.6, pad=2)
    ax.tick_params(which="minor", length=1.5, width=0.45)
    ax.text(
        -0.21,
        1.08,
        "(" + chr(97 + i) + ")",
        transform=ax.transAxes,
        weight="bold",
        fontsize=9.5,
        ha="left",
        va="top",
    )
    if i >= 2:
        ax.tick_params(axis="x", labelsize=7.5)
for ax in axs[0]:
    values = np.concatenate(
        [np.asarray(line.get_ydata(), dtype=float) for line in ax.lines]
    )
    ax.set_ylim(float(values.min()) / 1.8, float(values.max()) * 50)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for ax in axs[0]:
    box = ax.get_legend().get_window_extent(renderer).expanded(1.03, 1.03)
    for line in ax.lines:
        xy = np.column_stack([line.get_xdata(), line.get_ydata()])
        pixels = ax.transData.transform(xy)
        assert not any(
            box.contains(*p) for p in pixels
        ), "Legend intersects plotted data"
for name in ["fig6_operating_points", "operating_points"]:
    fig.savefig(FIGURES_DIR / (name + ".pdf"))
fig.savefig(FIGURES_DIR / "fig6_operating_points.png", dpi=600)
plt.close(fig)
sources = {
    name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
    for name in [
        "exp44_complete_clearing_points.csv",
        "rev43_uncleared_control.csv",
        "exp44_complete_clearing_montecarlo.csv",
    ]
}
(FIGURES_DIR / "fig6_source_check.json").write_text(
    json.dumps(
        {
            "source_sha256": sources,
            "style": "author serif and lowercase panels",
            "legend_marker_intersections": 0,
        },
        indent=2,
    )
)
print(FIGURES_DIR / "fig6_operating_points.pdf")
