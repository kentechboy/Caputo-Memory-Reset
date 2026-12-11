"""Mechanism, finite-band observation window, and solver convergence figures."""

from pathlib import Path
import sys
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plot_style as p
from project_paths import RESULTS_DIR as DATA, FIGURES_DIR, ensure_output_dirs
from solver.fk_inverse import ml_relaxation
from solver.reset_clock import estimate_alpha_clock, caputo_product_integrate

ensure_output_dirs()
p.OUT = FIGURES_DIR
plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    }
)
COLORS = [p.BLUE, p.ORANGE, p.TEAL, p.PURPLE, p.INK]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
MARKERS = ["o", "s", "^", "D", "v"]


def read(name):
    with (DATA / name).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except ValueError:
                pass
    return rows


def line_handle(color, style="-", marker=None):
    return Line2D([], [], color=color, ls=style, marker=marker, mfc="white", lw=1.4)


def finish(fig, name):
    for ax in fig._data_axes:
        p.decorate(ax, "", "")
    p.save(fig, name)


def mechanism():
    fig, axs, legs = p.grid_figure(size=(6.2, 2.95), rows=1, legend_height=0.38)
    hs = np.geomspace(1e-6, 0.2, 100)
    alpha = 0.7
    rate = 1.2
    T = 0.5
    initial = float(ml_relaxation([T], alpha, [rate])[0, 0])
    reset = []
    cont = []
    for h in hs:
        r = initial * ml_relaxation([0, h, 2 * h], alpha, [rate])[0]
        c = ml_relaxation([T, T + h, T + 2 * h], alpha, [rate])[0]
        reset.append(estimate_alpha_clock(*r))
        cont.append(estimate_alpha_clock(*c))
    ax = axs[0, 0]
    ax.semilogx(hs, reset, color=p.BLUE)
    ax.semilogx(hs, cont, color=p.ORANGE, ls="--")
    ax.axhline(alpha, color=p.BLUE, lw=0.8, ls=":")
    ax.axhline(1, color=p.ORANGE, lw=0.8, ls=":")
    ax.set(xlabel="Observation lag $h$", ylabel="Estimated order", ylim=(0.4, 1.08))
    p.legend(
        fig,
        legs[0],
        [line_handle(p.BLUE), line_handle(p.ORANGE, "--")],
        ["Reset", "Continuation"],
        1,
    )
    rows = read("exp26_visibility.csv")
    ax = axs[0, 1]
    for eps, c, style in zip([0, 1e-3, 0.01, 0.1], COLORS, STYLES):
        a = [r for r in rows if r["sensor_epsilon"] == eps]
        ax.semilogx([r["h"] for r in a], [r["estimate"] for r in a], color=c, ls=style)
    ax.axhline(0.35, color=p.GREY, lw=0.8, ls=":")
    ax.axhline(0.7, color=p.GREY, lw=0.8, ls=":")
    ax.set(xlabel="Observation lag $h$", ylabel="Estimated order", ylim=(0.32, 0.75))
    p.legend(
        fig,
        legs[1],
        [line_handle(c, style) for c, style in zip(COLORS[:4], STYLES[:4])],
        [
            r"$\varepsilon=0$",
            r"$\varepsilon=10^{-3}$",
            r"$\varepsilon=0.01$",
            r"$\varepsilon=0.1$",
        ],
        2,
    )
    finish(fig, "memory_reset_mechanism")


def solver():
    fig, axs, legs = p.grid_figure(
        size=(3.1, 2.7), rows=1, columns=1, legend_height=0.15
    )
    ax = axs[0, 0]
    steps = [24, 48, 96, 192, 384]
    errors = []
    for n in steps:
        dt = 0.4 / n
        t = np.arange(n + 1) * dt
        numerical = caputo_product_integrate([1.0], lambda x: -1.2 * x, 0.7, dt, n)[
            :, 0
        ]
        exact = ml_relaxation(t, 0.7, [1.2])[0]
        errors.append(np.max(np.abs(numerical - exact)))
    ax.loglog([0.4 / n for n in steps], errors, color=p.BLUE, marker="o", mfc="white")
    ax.set(xlabel=r"Integration step $\Delta t$", ylabel="Maximum trajectory error")
    finish(fig, "memory_reset_solver")


def handle(c, s="-", m=None):
    return Line2D([], [], color=c, ls=s, marker=m, mfc="white", lw=1.4)


def window():
    fig, axs, legs = p.grid_figure(size=(6.2, 3.20), rows=1, legend_height=0.52)
    a = read("exp29_initialized_sweep.csv")
    ax = axs[0, 0]
    handles = []
    labels = []
    for rho, tau, c, s in [
        (1, 0, p.INK, ":"),
        (1, 1e-4, p.BLUE, "-"),
        (0.5, 1e-4, p.TEAL, "--"),
        (0.1, 1e-4, p.ORANGE, "-."),
    ]:
        b = [
            r
            for r in a
            if r["alpha"] == 0.7
            and r["cleared"] == rho
            and r["tau"] == tau
            and r["modes"] == 256
            and r["h"] <= 10
        ]
        ax.semilogx([r["h"] for r in b], [r["estimate"] for r in b], color=c, ls=s)
        handles.append(handle(c, s))
        labels.append(
            r"$\rho=" + str(rho) + "$" + (", direct" if not tau else ", sensor")
        )
    for value in (0.7, 1, 1.7, 2):
        ax.axhline(value, color=p.GREY, ls=":", lw=0.6, zorder=0)
    ax.set(xlabel="Lag $h/T$", ylabel="Estimated order", ylim=(0.55, 2.08))
    ax.set_xticks([1e-8, 1e-4, 1])
    p.legend(fig, legs[0], handles, labels, 2)
    a = read("exp29_window_summary.csv")
    ax = axs[0, 1]
    rho = sorted({r["cleared"] for r in a})
    tau = sorted({r["tau"] for r in a})

    def matrix(key):
        return np.array(
            [
                [
                    next(r[key] for r in a if r["cleared"] == v and r["tau"] == s)
                    for v in rho
                ]
                for s in tau
            ]
        )

    width = matrix("longest_interval_decades")
    points = matrix("usable_points")
    bound = matrix("continuum_bound_points")
    mesh = ax.pcolormesh(
        rho,
        tau,
        np.ma.masked_where(points == 0, width),
        cmap="viridis",
        shading="nearest",
        vmin=0,
        vmax=5,
        rasterized=False,
    )
    empty = ax.contourf(
        rho,
        tau,
        (points == 0).astype(float),
        levels=[0.5, 1.5],
        colors=["#F1F2F4"],
        hatches=["/"],
    )
    empty.set_edgecolor("#C4CBD3")
    empty.set_linewidth(0.25)
    ax.contour(
        rho,
        tau,
        (bound > 0).astype(float),
        levels=[0.5],
        colors=p.INK,
        linestyles="--",
        linewidths=1,
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel=r"Clearing fraction $\rho$",
        ylabel=r"Sensor time $\tau_s/T$",
    )
    ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    ax.set_yticks([1e-8, 1e-5, 1e-2])
    cax = legs[1].inset_axes([0.12, 0.46, 0.76, 0.18])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.solids.set_rasterized(False)
    cb.set_ticks([0, 2, 4])
    cb.ax.tick_params(labelsize=8, length=2, pad=1)
    cb.set_label("Interval width (decades)", fontsize=8, labelpad=2)
    finish(fig, "memory_reset_window")


if __name__ == "__main__":
    mechanism()
    window()
    solver()
