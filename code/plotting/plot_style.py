"""Vector panels for LaTeX subfigures, with patterns and unchanged numerical data."""

from pathlib import Path
import hashlib
import json
import math
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter
from matplotlib.transforms import Bbox
from matplotlib.colors import to_rgba
from scipy.interpolate import PchipInterpolator

from project_paths import FIGURES_DIR as OUT

BLUE = "#2463A6"
ORANGE = "#D46C32"
TEAL = "#178F82"
PURPLE = "#8156A6"
INK = "#263445"
GREY = "#7D8794"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.labelsize": 9.3,
        "axes.titlesize": 10,
        "xtick.labelsize": 8.7,
        "ytick.labelsize": 8.7,
        "legend.fontsize": 9.0,
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#BAC2CC",
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    }
)
MANIFEST = {}


def tint(color, amount):
    # Opaque tints retain hatch contrast in both PDF and raster backends.
    return tuple(1 - amount * (1 - value) for value in to_rgba(color)[:3])


def decorate(ax, letter, title, grid=True):
    # Panel letters and descriptions are set below the panels by LaTeX.
    ax.set_axisbelow(True)
    ax.tick_params(which="major", length=3, width=0.6, pad=3)
    ax.tick_params(which="minor", length=0)
    if grid:
        ax.grid(axis="y", color="#E8ECF1", linewidth=0.6)
    ax.margins(x=0.045, y=0.09)


def grid_figure(size=(6.8, 4.65), columns=2, rows=2, shared=False, legend_height=0.17):
    fig = plt.figure(figsize=size, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.025, wspace=0.055, hspace=0.02)
    ratios = []
    for _ in range(rows):
        ratios.extend([1.0, legend_height])
    gs = fig.add_gridspec(2 * rows, columns, height_ratios=ratios)
    axes = []
    legends = []
    for r in range(rows):
        for c in range(columns):
            axes.append(fig.add_subplot(gs[2 * r, c]))
        if shared:
            legend_ax = fig.add_subplot(gs[2 * r + 1, :])
            legend_ax.set_axis_off()
            legends.append(legend_ax)
        else:
            for c in range(columns):
                legend_ax = fig.add_subplot(gs[2 * r + 1, c])
                legend_ax.set_axis_off()
                legends.append(legend_ax)
    fig._data_axes = axes
    fig._figure_legends = []
    fig._panel_legend_axes = [None] * len(axes) if shared else legends
    fig._shared_legend_axes = legends if shared else []
    fig._grid_columns = columns
    return fig, np.array(axes).reshape(rows, columns), legends


def legend(fig, legend_ax, handles, labels, columns=2, fontsize=8):
    value = legend_ax.legend(
        handles,
        labels,
        loc="center",
        ncol=columns,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.0,
        handletextpad=0.45,
        fontsize=fontsize,
        borderpad=0,
        labelspacing=0.35,
    )
    fig._figure_legends.append(value)
    return value


def point_handle(color, marker="o", filled=True):
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=marker,
        markersize=4.5,
        markerfacecolor=color if filled else "white",
        markeredgecolor=color,
        markeredgewidth=0.8,
    )


def identity(ax, low=0.3, high=1.0):
    return ax.plot(
        [low, high], [low, high], color=GREY, lw=1, ls=(0, (3, 3)), zorder=1
    )[0]


def scatter(ax, x, y, color, marker="o", size=13, alpha=0.65, filled=True):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    artist = ax.scatter(
        x[finite],
        y[finite],
        s=size,
        alpha=alpha,
        marker=marker,
        facecolors=color if filled else "none",
        edgecolors=color,
        linewidths=0.55,
        zorder=3,
    )
    ax._finite_points = getattr(ax, "_finite_points", 0) + int(finite.sum())
    return artist


def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    failures = []
    for ax in fig._data_axes:
        for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
            boxes = [
                label.get_window_extent(renderer)
                for label in labels
                if label.get_visible() and label.get_text()
            ]
            if any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])):
                failures.append("Adjacent tick labels overlap")
    for item in fig._figure_legends:
        box = item.get_window_extent(renderer)
        for ax in fig._data_axes:
            if box.overlaps(ax.get_window_extent(renderer)):
                failures.append("Legend overlaps a data panel")
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1 or box.y1 > fig.bbox.y1:
            failures.append(
                (
                    "Legend extends outside figure canvas",
                    [t.get_text() for t in item.get_texts()],
                    list(box.bounds),
                )
            )
    assert not failures, (name, failures)
    fig.set_layout_engine("none")
    for suffix in ["pdf", "png"]:
        fig.savefig(
            OUT / (name + "." + suffix), bbox_inches="tight", pad_inches=0.035, dpi=600
        )
    exports = []
    if len(fig._data_axes) > 1:
        axes = fig._data_axes
        legend_axes = getattr(fig, "_panel_legend_axes", [None] * len(axes))
        boxes = []
        for ax, legend_ax in zip(axes, legend_axes):
            parts = [ax.get_tightbbox(renderer)]
            if legend_ax is not None:
                parts.append(legend_ax.get_tightbbox(renderer))
            boxes.append(Bbox.union(parts))
        # Equal plot margins keep neighboring subfigures aligned after scaling.
        left = max(
            ax.get_window_extent(renderer).x0 - box.x0 for ax, box in zip(axes, boxes)
        )
        right = max(
            box.x1 - ax.get_window_extent(renderer).x1 for ax, box in zip(axes, boxes)
        )
        columns = getattr(fig, "_grid_columns", len(axes))
        original_visibility = {ax: ax.get_visible() for ax in fig.axes}
        for i, (ax, legend_ax, box) in enumerate(zip(axes, legend_axes, boxes)):
            row = slice(i // columns * columns, (i // columns + 1) * columns)
            top = max(
                b.y1 - a.get_window_extent(renderer).y1
                for a, b in zip(axes[row], boxes[row])
            )
            bottom = max(
                a.get_window_extent(renderer).y0 - b.y0
                for a, b in zip(axes[row], boxes[row])
            )
            plot_box = ax.get_window_extent(renderer)
            padding = 0.08 * fig.dpi
            crop = Bbox.from_extents(
                plot_box.x0 - left - padding,
                plot_box.y0 - bottom - padding,
                plot_box.x1 + right + padding,
                plot_box.y1 + top + padding,
            )
            for other in fig.axes:
                other.set_visible(other in [ax, legend_ax])
            stem = name + "_" + chr(65 + i)
            for suffix in ["pdf", "png"]:
                fig.savefig(
                    OUT / (stem + "." + suffix),
                    bbox_inches=crop.transformed(fig.dpi_scale_trans.inverted()),
                    pad_inches=0,
                    dpi=600,
                )
            exports.append(stem)
        for legend_ax in getattr(fig, "_shared_legend_axes", []):
            if legend_ax not in fig.axes:
                continue
            artists = [item for item in fig._figure_legends if item.axes is legend_ax]
            if not artists:
                continue
            crop = Bbox.union(
                [item.get_window_extent(renderer) for item in artists]
            ).padded(0.025 * fig.dpi)
            for other in fig.axes:
                other.set_visible(other is legend_ax)
            stem = name + "_legend"
            for suffix in ["pdf", "png"]:
                fig.savefig(
                    OUT / (stem + "." + suffix),
                    bbox_inches=crop.transformed(fig.dpi_scale_trans.inverted()),
                    pad_inches=0,
                )
            exports.append(stem)
        if hasattr(fig, "_colorbar_axis"):
            colorbar_ax = fig._colorbar_axis
            for other in fig.axes:
                other.set_visible(other is colorbar_ax)
            crop = colorbar_ax.get_tightbbox(renderer).padded(0.025 * fig.dpi)
            stem = name + "_colorbar"
            for suffix in ["pdf", "png"]:
                fig.savefig(
                    OUT / (stem + "." + suffix),
                    bbox_inches=crop.transformed(fig.dpi_scale_trans.inverted()),
                    pad_inches=0,
                    dpi=1200,
                )
            exports.append(stem)
        for ax, visible in original_visibility.items():
            ax.set_visible(visible)
    MANIFEST[name] = {
        "canvas_inches": list(fig.get_size_inches()),
        "legend_data_overlaps": 0,
        "adjacent_tick_label_overlaps": 0,
        "finite_scatter_points": sum(
            getattr(ax, "_finite_points", 0) for ax in fig._data_axes
        ),
        "panel_files": exports,
        "raster_preview_dpi": 600,
        "panel_letters_in_latex": True,
    }
    plt.close(fig)
