"""Render coupled-study figures exclusively from the saved prospective run."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sys
import json
import csv
import ast
import importlib.util
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Bbox
from project_paths import (
    CODE_DIR as ROOT,
    RESULTS_DIR as OUT,
    FIGURES_DIR as REPORT,
    ensure_output_dirs,
)

ensure_output_dirs()
PREVIEW = REPORT
PREVIEW.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location(
    "exp35", ROOT / "experiments/35_guaranteed_coupled.py"
)
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)
design = json.loads((OUT / "exp35_design.json").read_text())
plans = {v["case"]["name"]: v for v in design["cases"]}
results = pd.read_csv(OUT / "exp35_results.csv")
validation = pd.read_csv(OUT / "exp35_bound_validation.csv")
latent = np.load(OUT / "exp35_latent_trajectories.npz")
outputs = np.load(OUT / "exp35_clean_outputs.npz")
times = outputs["times"]
colors = ["#1b4f72", "#b35a19", "#4b6f37", "#7b4f86", "#444444"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7.7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18, linewidth=0.55)
    ax.tick_params(direction="out", length=3, width=0.6)


def save(fig, name):
    for ax in fig.axes:
        ax.set_title("")
    fig.canvas.draw()
    fig.savefig(REPORT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(
        PREVIEW / (name + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.035
    )
    fig.canvas.draw()
    boxes = [
        ax.get_tightbbox(fig.canvas.get_renderer())
        .transformed(fig.dpi_scale_trans.inverted())
        .expanded(1.025, 1.025)
        for ax in fig.axes
    ]
    common_y0 = min(b.y0 for b in boxes)
    common_y1 = max(b.y1 for b in boxes)
    for panel, ax, box in zip(("A", "B"), fig.axes, boxes):
        bbox = Bbox.from_extents(box.x0, common_y0, box.x1, common_y1)
        fig.savefig(
            REPORT / (name + "_" + panel + ".pdf"), bbox_inches=bbox, pad_inches=0.02
        )
        fig.savefig(
            PREVIEW / (name + "_" + panel + ".png"),
            dpi=600,
            bbox_inches=bbox,
            pad_inches=0.02,
        )
    plt.close(fig)


def get_output(case, alpha=0.70, parameter="middle"):
    idx = np.flatnonzero(
        (outputs["cases"] == case)
        & (np.isclose(outputs["alpha"], alpha))
        & (outputs["parameters"] == parameter)
    )
    assert len(idx) == 1
    return outputs[f"outputs_{idx[0]}"]


# Figure 1: predictive envelopes and acquisition costs. No ground truth enters curves.
fig, axs = plt.subplots(1, 2, figsize=(6.2, 3.75), layout="constrained")
for i, (name, label, line, marker) in enumerate(
    [
        ("baseline", "Reference class", "-", "o"),
        ("feedback_2x", "Feedback ×2", "--", "s"),
        ("feedback_4x", "Feedback ×4", ":", "^"),
        ("continuous_sensor_restoration", "Sensor carryover", "-.", "D"),
    ]
):
    p = plans[name]["plan"]
    axs[0].loglog(
        p["lags"], p["allowances"], line, marker=marker, color=colors[i], label=label
    )
threshold = np.tanh(0.10 * np.log(4) / 4)
axs[0].axhline(threshold, color="black", lw=1, ls=(0, (5, 3)))
axs[0].set(
    xlabel="Lag h (normalized time)",
    ylabel="Certified response allowance",
    title="Predicted observation windows",
    ylim=(0.008, 10),
)
axs[0].legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    frameon=False,
    ncol=2,
    handlelength=1.5,
    columnspacing=0.6,
    handletextpad=0.4,
    borderaxespad=0.0,
)
for i, (name, label, line, marker) in enumerate(
    [
        ("baseline", "Reference class", "-", "o"),
        ("feedback_2x", "Feedback ×2", "--", "s"),
        ("restoration_poor", "Restoration", ":", "^"),
        ("calibration_wide", "Class bounds", "-.", "D"),
        ("extra_channel", "Added channel", (0, (5, 2, 1, 2)), "v"),
    ]
):
    p = plans[name]["plan"]
    sig = np.array([2e-5, 5e-5, 1e-4])
    rs = [ex.sufficient_repetitions(v, p) for v in sig]
    axs[1].loglog(sig, rs, linestyle=line, marker=marker, color=colors[i], label=label)
axs[1].set(
    xlabel="Observation noise\nstandard deviation",
    ylabel="Sufficient repetitions R",
    title="Prospective acquisition budgets",
    ylim=(4, 50000),
)
axs[1].legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    frameon=False,
    ncol=2,
    handlelength=1.5,
    columnspacing=0.6,
    handletextpad=0.4,
    borderaxespad=0.0,
)
axs[1].set_xticks([2e-5, 5e-5, 1e-4])
axs[1].set_xticklabels([r"$2\times10^{-5}$", r"$5\times10^{-5}$", r"$10^{-4}$"])
axs[1].xaxis.set_minor_locator(NullLocator())
for ax in axs:
    style(ax)
save(fig, "coupled_budget")

# Figure 2: upper-interior width test and the effect of prior intersection.
fig, axs = plt.subplots(1, 2, figsize=(6.2, 3.55), layout="constrained")
for i, (name, label, ls, mark) in enumerate(
    [
        ("baseline", "Reference class", "-", "o"),
        ("feedback_2x", "Feedback ×2", "--", "s"),
    ]
):
    z = results[
        (results["case"] == name)
        & (results.parameters == "middle")
        & (results.alpha == 0.8)
        & (results.sigma == 1e-4)
        & (results.temporal_correlation == 0)
    ].sort_values("budget_factor")
    assert np.all(z.returned == z.joint_success)
    axs[0].plot(
        z.R / z.R_sufficient,
        z.return_fraction,
        ls,
        marker=mark,
        color=colors[i],
        label=label,
    )
    # Per-condition binomial intervals show Monte Carlo uncertainty, not class generalization.
    from scipy.stats import beta

    n = z.draws.to_numpy()
    k = z.returned.to_numpy()
    lo = np.where(k == 0, 0, beta.ppf(0.025, k, n - k + 1))
    hi = np.where(k == n, 1, beta.ppf(0.975, k + 1, n - k))
    axs[0].errorbar(
        z.R / z.R_sufficient,
        z.return_fraction,
        yerr=[z.return_fraction - lo, hi - z.return_fraction],
        fmt="none",
        color=colors[i],
        capsize=2,
        lw=0.8,
    )
axs[0].axvline(1, color=".4", ls=":", lw=0.8)
axs[0].set(
    xlabel="Acquired R / sufficient R",
    ylabel="Return and joint-success fraction",
    title=r"Interior order $\alpha=0.80$",
    ylim=(-0.035, 1.05),
    xscale="log",
    xticks=[0.25, 0.5, 1, 2],
    xticklabels=["0.25", "0.5", "1", "2"],
)
axs[0].legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    frameon=False,
    ncol=2,
    handlelength=1.5,
    columnspacing=0.6,
    handletextpad=0.4,
    borderaxespad=0.0,
)
for i, (alpha, ls, mark) in enumerate(
    [(0.55, "-", "o"), (0.70, "--", "s"), (0.80, "-.", "D"), (0.85, ":", "^")]
):
    z = results[
        (results["case"] == "baseline")
        & (results.parameters == "middle")
        & (results.alpha == alpha)
        & (results.sigma == 1e-4)
        & (results.temporal_correlation == 0)
    ].sort_values("budget_factor")
    axs[1].plot(
        z.R / z.R_sufficient,
        z.median_return_width,
        ls,
        marker=mark,
        color=colors[i],
        label=rf"$\alpha={alpha:.2f}$",
    )
axs[1].axhline(0.1, color="black", ls=(0, (5, 3)), lw=1)
axs[1].set(
    xlabel="Acquired R / sufficient R",
    ylabel="Median returned interval width",
    title="Baseline precision and prior endpoints",
    ylim=(0.03, 0.107),
    xscale="log",
    xticks=[0.25, 0.5, 1, 2],
    xticklabels=["0.25", "0.5", "1", "2"],
)
axs[1].legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.025),
    frameon=False,
    ncol=2,
    borderaxespad=0.0,
)
for ax in axs:
    style(ax)
    ax.xaxis.set_minor_locator(NullLocator())
save(fig, "coupled_return")

# Nonlinear remainder is calculated from saved trajectories, not a new simulation.
diag = []
for j, (key, pool) in enumerate(zip(latent["keys"], latent["pool"])):
    strength, param, alpha, tau, retained, restoration = ast.literal_eval(str(key))
    p = ex.actual_params(strength, param)
    x = latent["states"][j]
    f0 = ex.field(ex.XBAR, p)
    delta = x - ex.XBAR
    j0 = ex.field_jac(ex.XBAR, p)
    ff = np.array([ex.field(xx, p) for xx in x])
    rem = ff - f0 - delta @ j0.T
    diag.append(
        dict(
            strength=strength,
            parameters=param,
            alpha=alpha,
            tau=tau,
            retained=retained,
            restoration=restoration,
            pool=int(pool),
            maximum_relative_field_change=float(
                np.max(np.linalg.norm(ff - f0, axis=1)) / np.linalg.norm(f0)
            ),
            maximum_relative_nonlinear_remainder=float(
                np.max(np.linalg.norm(rem, axis=1)) / np.linalg.norm(f0)
            ),
            maximum_second_state_excursion=float(np.max(np.abs(x[:, 1] - ex.XBAR[1]))),
        )
    )
pd.DataFrame(diag).to_csv(OUT / "exp35_nonlinearity_diagnostics.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(6.2, 3.75), layout="constrained")
i1 = np.searchsorted(times, ex.LAGS)
i4 = np.searchsorted(times, 4 * ex.LAGS)
pool = 1
for i, (name, label, ls, mark) in enumerate(
    [
        ("baseline", "Near-complete clearing", "-", "o"),
        ("no_reset_control", "Uncleared registers", "--", "s"),
        ("continuous_sensor_restoration", "Nominal sensor carryover", "-.", "D"),
    ]
):
    q = get_output(name)[pool]
    d = q - q[:1]
    slopes = np.log(
        np.linalg.norm(d[i4], axis=1) / np.linalg.norm(d[i1], axis=1)
    ) / np.log(4)
    axs[0].semilogx(ex.LAGS, slopes, ls, marker=mark, color=colors[i], label=label)
axs[0].axhline(0.7, color="black", ls=":", lw=0.8)
axs[0].set(
    xlabel="Lag h (normalized time)",
    ylabel="Norm-ratio apparent exponent",
    title=r"Matched programmed states, $\alpha=0.70$",
)
axs[0].legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    frameon=False,
    handlelength=1.5,
    handletextpad=0.4,
    borderaxespad=0.0,
)
df = pd.DataFrame(diag)
xx = np.arange(3)
changes = []
remainders = []
for strength in (1.0, 2.0, 4.0):
    z = df[
        (df.strength == strength)
        & (df.parameters == "middle")
        & (df.tau == 1e-6)
        & (df.retained == 0.002)
        & (df.restoration == 0.0002)
    ]
    changes.append(100 * z.maximum_relative_field_change.max())
    remainders.append(100 * z.maximum_relative_nonlinear_remainder.max())
axs[1].bar(
    xx - 0.16,
    changes,
    width=0.30,
    color=colors[0],
    edgecolor="black",
    linewidth=0.5,
    label="Total field change",
)
axs[1].bar(
    xx + 0.16,
    remainders,
    width=0.30,
    color="white",
    edgecolor=colors[1],
    hatch="///",
    linewidth=0.8,
    label="Nonlinear remainder",
)
axs[1].set(
    xticks=xx,
    xticklabels=["1", "2", "4"],
    xlabel="Feedback multiplier",
    ylabel="Maximum relative magnitude (%)",
    title="Actual nonlinearity over the horizon",
    yscale="log",
    ylim=(0.01, 20),
)
axs[1].legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    frameon=False,
    handlelength=1.5,
    handletextpad=0.4,
    borderaxespad=0.0,
)
for ax in axs:
    style(ax)
save(fig, "coupled_controls")

costs = results[
    [
        "case",
        "parameters",
        "alpha",
        "sigma",
        "R",
        "R_sufficient",
        "budget_factor",
        "temporal_correlation",
        "scalar_observations",
        "lag",
    ]
].copy()
costs["memory_intervention_count"] = costs.R
costs["state_preparation_count"] = costs.R
costs["programmed_sensor_initializations"] = costs.R
costs["serial_observation_duration_without_preparation"] = 4 * costs.lag * costs.R
costs["calibration_cost"] = (
    "analytic supplied class bounds; empirical calibration cost not estimated"
)
costs.to_csv(OUT / "exp35_acquisition_costs.csv", index=False)
print(
    "Wrote three vector PDFs, three PNG previews, nonlinear diagnostics and acquisition-cost records."
)
