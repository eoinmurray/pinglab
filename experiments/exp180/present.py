"""Redraw manuscript figures and supporting plots from exp180's retained inputs.

Plot definitions are owned here. They adapt the original panel designs without
importing upstream experiment code or opening upstream rendered figures.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "libraries"))

import argparse
import time
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from experiments import theme
from experiments.exp180 import recipe
from experiments.exp180.analyse import load_coordinates
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from pingstore.library import (
    PingstoreError,
    load_json,
    source_run,
    stage_run,
    write_json_atomic,
)
from snnlab import viz

MODELS = ("coba", "ping")
MODEL_LABELS = {"coba": "Loop off", "ping": "Loop on"}
MODEL_COLORS = {
    "coba": theme.INK_BLACK,
    "ping": theme.DEEP_RED,
    "artificial": "#245dcc",
}
MODEL_MARKERS = {"coba": "s", "ping": "D", "artificial": "^"}
INSET_TEXT_PT = 6.5
TAU_GABA_REFERENCE_MS = 6.0
SHARED_TAU_GRID_MS = list(recipe.TAU_GRID_MS)
FIGURE_WIDTH_IN = theme.FIGURE_WIDTH_IN
PANEL_TITLE_PT = theme.SIZE_TITLE
PANEL_TITLE_WEIGHT = theme.PANEL_TITLE_WEIGHT
SLIDE_HEIGHT_IN = theme.SLIDE_HEIGHT_IN


def standardize_figure(fig):
    """Use one screen-readable type ladder at a common export width."""

    theme.standardize_figure(fig)
    _style_model_keys(fig)
    _style_stream_details(fig)
    for axis in fig.findobj(Axes):
        _style_map_scales(axis)
        _style_curve_inset(axis)
        if axis.get_gid() == "pool-inset":
            for note in axis.findobj(Text):
                note.set_fontsize(INSET_TEXT_PT)
            axis._left_title.set_fontsize(INSET_TEXT_PT)
            axis.tick_params(labelsize=INSET_TEXT_PT, length=1.5, pad=2)
            for line in axis.lines:
                line.set_markersize(2.5)
                line.set_linewidth(0.9)
    _style_loop_axes(fig)
    if fig.get_gid() == "two-grid":
        for axis in fig.axes:
            if axis.get_gid() == "F23":
                axis.tick_params(labelsize=8)
                for note in axis.texts:
                    note.set_fontsize(8)
    _place_rate_targets(fig)


def turnon_points(cfg):
    return [
        ("A", 0, 0),
        ("B", 2, 2),
        ("C", len(cfg["wei_mean"]) - 1, len(cfg["wie_mean"]) - 1),
    ]


SLIDE_PANEL_TITLES = {
    "unified_opening": (
        "Loop off raster",
        "Loop on raster",
        "Artificial I raster",
        "Spectra from A–C (E)",
        "Input response (E)",
        "Input response (I)",
        "Validation learning",
        "Rate-ceiling response",
        "Timestep sensitivity",
    ),
    "onset_super_compound": (
        "Firing rate (E)",
        "Firing rate (I)",
        "Rhythmicity",
        "Loop off",
        "Intermediate coupling",
        "Strong coupling",
        "Hopf crossing",
        "Mean-field amplitude",
        "Frequency comparison",
    ),
    "timescale_decision_grid": (
        "Participation (E)",
        "Rhythmicity",
        "Cycle spike fractions",
        "80% accuracy frontier",
        "Budget and latency",
        "Accuracy over time",
        "Accuracy vs E spikes",
        "Population activity",
        "Pool-size accuracy",
    ),
    "training_perturbation_grid": (
        "Pool compensation",
        "Loop insertion",
        "Training activity",
        "Training performance",
        "Spike deletion",
        "Spike insertion",
        "Independent jitter",
        "Group jitter",
        "Independent jitter",
    ),
    "stream_grid": ("Group jitter", "Continuous stream", "Stream accuracy"),
}


def align_panel_titles(fig, stem):
    """Place every slide-panel heading on the same baseline as its letter."""
    titles = SLIDE_PANEL_TITLES.get(stem)
    if titles is None:
        return
    panels = {
        text.get_text(): axis
        for axis in fig.axes
        for text in axis.texts
        if text.get_zorder() == 100 and text.get_text().isalpha()
    }
    if set(panels) != set("ABCDEFGHI"[: len(titles)]):
        raise ValueError(f"Incomplete panel headings for {stem}")
    for letter, title in zip("ABCDEFGHI", titles, strict=False):
        axis = panels[letter]
        # Clear inherited left/centre/right titles before placing one heading.
        for location in ("left", "center", "right"):
            axis.set_title("", loc=location)
        axis.set_title(
            title,
            loc="left",
            x=0,
            y=1.04,
            pad=0,
            ha="left",
            va="bottom",
            fontsize=PANEL_TITLE_PT,
            fontweight=PANEL_TITLE_WEIGHT,
        )
        axis._left_title.set_gid("panel-title")
        for text in axis.texts:
            if text.get_zorder() == 100 and text.get_text() == letter:
                text.set_position((-0.08, 1.04))
                text.set_verticalalignment("bottom")


def balance_slide_margins(fig, padding_pt=16):
    """Fit full rendered content inside equal physical margins on the 16:9 canvas."""
    from matplotlib.transforms import Bbox

    margin_x = padding_pt / (72 * fig.get_figwidth())
    margin_y = padding_pt / (72 * fig.get_figheight())
    virtual = None
    for iteration in range(4):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
        bounds = bounds.transformed(fig.transFigure.inverted())
        if iteration == 0:
            panels = [
                axis
                for axis in fig.axes
                if (axis.get_gid() or "").startswith("F")
                and (axis.get_gid() or "")[1:].isdigit()
            ]
            # Keep intentionally empty bottom-row cells in the final 2×2 grid.
            if panels and all(
                axis.get_subplotspec().get_topmost_subplotspec().rowspan.start == 0
                for axis in panels
            ):
                grid = (
                    panels[0].get_subplotspec().get_topmost_subplotspec().get_gridspec()
                )
                pitch = (
                    grid[0, 0].get_position(fig).y0 - grid[1, 0].get_position(fig).y0
                )
                virtual = Bbox.from_extents(
                    bounds.x0, bounds.y0 - pitch, bounds.x1, bounds.y1 - pitch
                )
            if panels and all(
                axis.get_subplotspec().get_topmost_subplotspec().colspan.start == 0
                for axis in panels
            ):
                grid = (
                    panels[0].get_subplotspec().get_topmost_subplotspec().get_gridspec()
                )
                pitch = (
                    grid[0, 1].get_position(fig).x0 - grid[0, 0].get_position(fig).x0
                )
                empty_column = Bbox.from_extents(
                    bounds.x0 + pitch, bounds.y0, bounds.x1 + pitch, bounds.y1
                )
                virtual = (
                    Bbox.union([virtual, empty_column])
                    if virtual is not None
                    else empty_column
                )
        if virtual is not None:
            bounds = Bbox.union([bounds, virtual])
        sx = (1 - 2 * margin_x) / bounds.width
        sy = (1 - 2 * margin_y) / bounds.height
        dx, dy = margin_x - sx * bounds.x0, margin_y - sy * bounds.y0
        positions = [(axis, axis.get_position().frozen()) for axis in fig.axes]
        headings = [
            (axis._left_title, axis._left_title.get_position())
            for axis in fig.axes
            if axis._left_title.get_gid() == "panel-title"
        ]
        texts = [
            (note, note.get_position())
            for note in fig.texts
            if note.get_transform() is fig.transFigure
        ]
        for axis, box in positions:
            axis.set_position(
                (dx + sx * box.x0, dy + sy * box.y0, sx * box.width, sy * box.height)
            )
        for note, (x, y) in headings + texts:
            note.set_position((dx + sx * x, dy + sy * y))
        if virtual is not None:
            virtual = Bbox.from_extents(
                dx + sx * virtual.x0,
                dy + sy * virtual.y0,
                dx + sx * virtual.x1,
                dy + sy * virtual.y1,
            )


def save_figure(fig, stem, formats=None):
    """Every manuscript figure has a vector, print and slide export."""
    stem = Path(stem).with_suffix("")
    slide = stem.name in SLIDE_PANEL_TITLES or stem.name in TWO_BY_TWO_FIGURES
    if slide and not getattr(fig, "_grid_prepared", False):
        fig.set_size_inches(FIGURE_WIDTH_IN, SLIDE_HEIGHT_IN)
    if not getattr(fig, "_grid_prepared", False):
        align_panel_titles(fig, stem.name)
        standardize_figure(fig)
        if stem.name in TWO_BY_TWO_FIGURES:
            balance_slide_margins(fig)
    svg_font = "none" if slide else plt.rcParams["svg.fonttype"]
    if stem.name in TWO_BY_TWO_FIGURES:
        # Standalone SVG images cannot use the page's web fonts.
        svg_font = "path"
    for extension in recipe.FORMATS:
        with plt.rc_context({"savefig.bbox": None, "svg.fonttype": svg_font}):
            fig.savefig(
                stem.with_suffix("." + extension),
                dpi=300,
                facecolor="white",
                bbox_inches=None if slide else "tight",
                pad_inches=0.12,
            )


def plot_raster_compound(
    snaps: dict,
    fi: dict,
    out_path: Path,
    titles: dict,
    spectra: dict,
    peaks: dict,
    band_hz: tuple[float, float],
    include_arch: bool = False,
) -> None:
    """Super figure: COBA vs PING side by side.

    Each condition is a column-pair: a single raster (I stacked above E, no gap)
    spans the pair; below it the population-E Welch PSD sits next to the
    free-running f–I curve. Silent I populations are omitted from the raster.

    With include_arch=True a top row carries each column's architecture
    schematic (COBA / PING) directly above its plots.
    """
    theme.apply()
    plt.rcParams["savefig.bbox"] = "standard"
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(240 / 25.4, 140 / 25.4 if include_arch else 115 / 25.4))
    if include_arch:
        outer = GridSpec(
            2,
            1,
            figure=fig,
            height_ratios=[2.5, 7.4],
            hspace=0.1,
            top=0.92,
            bottom=0.13,
            left=0.08,
            right=0.955,
        )
        arch_gs = outer[0].subgridspec(1, 4, wspace=0.5)
        plot_gs = outer[1].subgridspec(
            2, 4, height_ratios=[4.4, 2.6], hspace=0.85, wspace=0.5
        )
    else:
        arch_gs = None
        plot_gs = GridSpec(
            2,
            4,
            figure=fig,
            height_ratios=[4.4, 2.6],
            hspace=0.85,
            wspace=0.5,
            top=0.92,
            bottom=0.13,
            left=0.08,
            right=0.955,
        )
    arch_axes = []
    raster_axes = []
    lower_axes = []
    psd_axes = []
    for col, cell in enumerate(("coba", "ping")):
        c0 = 2 * col
        s = snaps[cell]
        (spk_e, spk_i, dt) = (s["spk_e"], s["spk_i"], s["dt"])
        T = spk_e.shape[0]
        t_ms = np.arange(T) * dt
        has_i = spk_i.size > 0 and spk_i.shape[0] == T and spk_i.any()
        if include_arch:
            assert arch_gs is not None
            ax_arch = fig.add_subplot(arch_gs[0, c0 : c0 + 2])
            arch_axes.append(ax_arch)
            _draw_schematic(ax_arch, cell)
            ax_arch.set_title(
                MODEL_LABELS[cell],
                loc="left",
                fontweight="semibold",
                fontsize=theme.SIZE_LABEL,
            )
        ax_r = fig.add_subplot(plot_gs[0, c0 : c0 + 2])
        ax_psd = fig.add_subplot(
            plot_gs[1, c0], sharey=psd_axes[0] if psd_axes else None
        )
        psd_axes.append(ax_psd)
        ax_fi = fig.add_subplot(plot_gs[1, c0 + 1])
        raster_axes.append(ax_r)
        lower_axes.extend((ax_psd, ax_fi))
        n_e = spk_e.shape[1]
        (e_idx, e_t) = np.where(spk_e.T)
        ax_r.scatter(
            t_ms[e_t], e_idx, s=1.0, c=theme.INK_BLACK, marker=".", linewidths=0.5
        )
        if has_i:
            n_i = spk_i.shape[1]
            (i_idx, i_t) = np.where(spk_i.T)
            ax_r.scatter(
                t_ms[i_t],
                n_e + i_idx,
                s=1.0,
                c=theme.DEEP_RED,
                marker=".",
                linewidths=0.5,
            )
            ax_r.axhline(n_e, color=theme.GREY_MID, lw=0.6, alpha=0.6)
            total = n_e + n_i
            ax_r.set_yticks([n_e / 2, n_e + n_i / 2])
            ax_r.set_yticklabels(["E", "I"])
        else:
            total = n_e
            ax_r.set_yticks([n_e / 2])
            ax_r.set_yticklabels(["E"])
            ax_r.set_title(
                "I silent",
                loc="right",
                fontsize=theme.SIZE_ANNOTATION,
                color=theme.MUTED,
            )
        ax_r.set_ylim(0, total)
        ax_r.set_xlim(0, T * dt)
        ax_r.set_xlabel("Time (ms)")
        if not include_arch:
            ax_r.set_title(titles[cell], loc="left", fontweight="semibold")
        theme.despine(ax_r)
        (freqs, psd) = (spectra[cell]["frequency_hz"], spectra[cell]["density"])
        f_peak = peaks[cell]
        band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
        ax_psd.plot(freqs[band], psd[band], color=theme.INK_BLACK, lw=1.4)
        ax_psd.set_xlim(band_hz)
        ax_psd.set_xlabel("Frequency (Hz)")
        ax_psd.set_ylabel("E PSD (a.u.)")
        theme.despine(ax_psd)
        if has_i and f_peak is not None:
            ax_psd.axvline(f_peak, color=theme.DEEP_RED, lw=0.9, ls="--", alpha=0.8)
            ax_psd.text(
                0.97,
                0.94,
                f"  $f_\\gamma$ = {f_peak:.1f} Hz",
                transform=ax_psd.transAxes,
                ha="right",
                va="top",
                fontsize=theme.SIZE_LABEL - 1,
                color=theme.DEEP_RED,
                fontweight="semibold",
            )
        elif has_i:
            ax_psd.text(
                0.97,
                0.95,
                "no clear peak",
                transform=ax_psd.transAxes,
                ha="right",
                va="top",
                fontsize=theme.SIZE_LABEL - 1,
                color=theme.GREY_MID,
                fontstyle="italic",
            )
        f = fi[cell]
        ax_fi.plot(
            f["in"], f["e"], color=theme.INK_BLACK, marker="o", ms=3, lw=1.3, label="E"
        )
        ax_fi.plot(
            f["in"], f["i"], color=theme.DEEP_RED, marker="s", ms=3, lw=1.3, label="I"
        )
        cell_max = max(f["e"] + f["i"])
        ax_fi.set_ylim(0, max(cell_max * 1.08, 1.0))
        ax_fi.set_xlim(0, max(f["in"]))
        ax_fi.set_xlabel("Input rate (Hz)")
        ax_fi.set_ylabel("Rate (Hz)")
        theme.despine(ax_fi)
        if col == 1:
            ax_fi.legend(frameon=False, fontsize=theme.SIZE_LABEL - 2, loc="upper left")
    psd_max = max(
        float(
            np.max(
                values["density"][
                    (values["frequency_hz"] >= band_hz[0])
                    & (values["frequency_hz"] <= band_hz[1])
                ]
            )
        )
        for values in spectra.values()
    )
    psd_axes[0].set_ylim(0, psd_max * 1.08 if psd_max > 0 else 1.0)
    theme.label_panels((*arch_axes, *raster_axes, *lower_axes))
    save_figure(
        fig, out_path, formats=("svg", "pdf", "png") if include_arch else ("svg", "pdf")
    )
    plt.close(fig)


def overview_diagram(kind):
    """Illustrate the loop condition without claiming sampled historical weights."""
    nodes = (
        viz.DiagramNode("X", "X", "", "", kind="input"),
        viz.DiagramNode("E", "E", "", "", kind="population"),
        viz.DiagramNode("I", "I", "", "", kind="population"),
    )
    edges = (
        viz.DiagramEdge("X", "E", id="X_to_E", role="excitatory"),
        viz.DiagramEdge("E", "I", id="E_to_I", role="excitatory"),
        viz.DiagramEdge("I", "E", id="I_to_E", role="inhibitory"),
    )
    diagram = viz.Diagram(
        name="exp180_" + kind,
        title=" ",
        nodes=nodes,
        edges=edges,
        metadata=dict(view="illustrative loop conditions"),
    )
    layout = viz.DiagramLayout(
        nodes={
            n.id: viz.NodeLayout(
                position=dict(X=(-360, 0), E=(0, 0), I=(360, 0))[n.id],
                label=f"${n.id}$",
                min_size=(180, 110),
                ports=dict(a=(0, 0.25), b=(0, 0.75), c=(1, 0.25), d=(1, 0.75)),
            )
            for n in nodes
        },
        edges={
            e.id: viz.EdgeLayout(
                label=viz.DiagramLabel(
                    f"$W_{{{e.target},{e.source}}}"
                    + ("=0$" if kind == "coba" and e.source != "X" else "$")
                ),
                **dict(source_port="c", target_port="a")
                if e.id == "E_to_I"
                else dict(source_port="b", target_port="d")
                if e.id == "I_to_E"
                else dict(source_port="right", target_port="left"),
            )
            for e in edges
        },
        defaults=viz.LayoutDefaults(
            node=viz.NodeLayout(content_align="center", padding=16), gap=30
        ),
    )
    with matplotlib.rc_context({"savefig.bbox": None}):
        return viz.resolve_diagram(
            diagram, layout=layout, theme=viz.DiagramTheme(secondary_size=13)
        )


def _draw_schematic(ax, kind):
    """Place SNNLab's annotated illustration above the unchanged scientific panels."""
    with TemporaryDirectory(prefix="exp023-diagram-") as temporary:
        path = Path(temporary) / "circuit.png"
        with matplotlib.rc_context({"savefig.bbox": None}):
            viz.render_diagram(overview_diagram(kind), path, scale=2)
        ax.imshow(plt.imread(path))
    ax.axis("off")


def _baseline_raster(axis, recording, title):
    dt = float(recording["dt"])
    n_e, n_i = int(recording["n_e"]), int(recording["n_i"])
    gap = max(8, n_e // 40)
    axis.scatter(
        recording["e_t"] * dt,
        recording["e_cell"],
        s=1.0,
        color=theme.INK_BLACK,
        marker=".",
        linewidths=0,
    )
    if n_i > 0 and recording["i_t"].size:
        axis.scatter(
            recording["i_t"] * dt,
            recording["i_cell"] + n_e + gap,
            s=1.0,
            color=theme.DEEP_RED,
            marker=".",
            linewidths=0,
        )
        axis.set_ylim(-2, n_e + gap + n_i + 2)
        axis.set_yticks([n_e / 2, n_e + gap + n_i / 2], ["E", "I"])
    else:
        axis.set_ylim(-2, n_e + 2)
        axis.set_yticks([n_e / 2], ["E"])
        axis.text(
            0.98,
            0.97,
            "I silent",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=theme.SIZE_ANNOTATION,
            color=theme.MUTED,
        )
    axis.set(xlim=(0, int(recording["T"]) * dt), xlabel="Time (ms)")
    axis.set_title(title, loc="left", fontsize=theme.SIZE_LABEL, fontweight="semibold")
    axis.tick_params(axis="y", length=0)
    theme.despine(axis)


def _artificial_raster(axis, data):
    cfg, recording = data["configuration"], data["raster"]
    n_e = cfg["n_e"]
    gap = max(8, n_e // 40)
    for key, offset, colour in (
        ("E_spikes", 0, theme.INK_BLACK),
        ("artificial_events", n_e + gap, MODEL_COLORS["artificial"]),
    ):
        times, cells = np.nonzero(recording[key])
        axis.scatter(
            times * cfg["dt_ms"],
            cells + offset,
            s=1.0,
            color=colour,
            marker=".",
            linewidths=0,
            rasterized=True,
        )
    axis.set(
        xlim=(0, cfg["duration_ms"]), ylim=(-2, 2 * n_e + gap + 2), xlabel="Time (ms)"
    )
    axis.set_yticks([n_e / 2, n_e + gap + n_e / 2], ["E", "I"])
    selected = data["raster_selection"]
    axis.set_title(
        f"Artificial I ({selected['label']}→{selected['predicted']})",
        loc="left",
        fontsize=theme.SIZE_LABEL,
        fontweight="semibold",
    )
    axis.tick_params(axis="y", length=0)
    theme.despine(axis)


def _learning_comparison(axis, curves, artificial, *, connect_endpoints=False):
    for model in MODELS:
        curve = curves[model]
        axis.plot(
            curve["epochs"],
            curve["acc_mean"],
            marker=MODEL_MARKERS[model],
            ms=3,
            markevery=sorted(
                {*range(0, len(curve["epochs"]), 10), len(curve["epochs"]) - 1}
            )
            if connect_endpoints
            else 10,
            lw=1.3,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
    history = artificial["history"]
    start = artificial["configuration"]["source_checkpoints"]["coba"]["epoch"]
    axis.plot(
        [start + row["epoch"] for row in history],
        [row["accuracy_pct"] for row in history],
        marker="^",
        ms=3,
        lw=1.3,
        color=MODEL_COLORS["artificial"],
        label="Artificial I",
    )
    if connect_endpoints:
        off = curves["coba"]
        axis.plot(
            [off["epochs"][-1], start + history[0]["epoch"]],
            [off["acc_mean"][-1], history[0]["accuracy_pct"]],
            color=theme.GREY_MID,
            lw=0.8,
            ls="--",
            zorder=1,
        )
    else:
        axis.axvline(start, color=theme.GREY_MID, lw=0.7, ls=":")
    axis.set(
        xlabel="Epoch",
        ylabel="Validation accuracy (%)",
        ylim=(0, 100),
    )
    axis.legend(fontsize=theme.SIZE_LEGEND, frameon=False, loc="lower right")
    theme.despine(axis)


def _artificial_frontier(axis, cases, *, annotate_targets=True, colour_targets=False):
    if colour_targets:
        brand = plt.colormaps["pinglab_brand"]
        ceiling_cmap = LinearSegmentedColormap.from_list(
            "rate_ceiling_brand", brand(np.linspace(0.12, 1, 256))
        )
        ceiling_norm = LogNorm(vmin=1, vmax=25)
        styles = {"coba": "-", "ping": "--", "artificial": ":"}
    offsets = {
        "coba": {
            1.0: (-2, -8),
            2.5: (5, -7),
            5.0: (5, -5),
            10.0: (5, -5),
            25.0: (4, -8),
        },
        "ping": {1.0: (-8, -2), 2.5: (-8, 3), 5.0: (-5, 8), 10.0: (0, 9), 25.0: (0, 9)},
        "artificial": {
            1.0: (-7, 5),
            2.5: (-7, 6),
            5.0: (8, -8),
            10.0: (5, 6),
            25.0: (5, -8),
        },
    }
    xmax = 1.0
    for model, label, colour, marker in (
        ("coba", "Loop off", theme.INK_BLACK, "s"),
        ("ping", "Loop on", theme.DEEP_RED, "D"),
        ("artificial", "Artificial I", MODEL_COLORS["artificial"], "^"),
    ):
        points = sorted(
            [
                (
                    case["target_hz"],
                    case["test"] if model == "artificial" else case["controls"][model],
                )
                for case in cases
            ],
            key=lambda item: item[1]["e_rate_hz"],
        )
        xmax = max(xmax, max(point["e_rate_hz"] for _, point in points))
        axis.plot(
            [point["e_rate_hz"] for _, point in points],
            [point["accuracy_pct"] for _, point in points],
            color=theme.GREY_MID if colour_targets else colour,
            marker=None if colour_targets else marker,
            linestyle=styles[model] if colour_targets else "-",
            ms=3.5,
            lw=1.3,
            label=label,
        )
        for target, point in points:
            xy = point["e_rate_hz"], point["accuracy_pct"]
            if target is None:
                axis.scatter(
                    *xy,
                    s=65,
                    marker="*",
                    color="white" if colour_targets else colour,
                    edgecolor=theme.INK_BLACK,
                    linewidths=0.8,
                    zorder=5,
                )
            elif colour_targets:
                axis.scatter(
                    *xy,
                    c=[target],
                    cmap=ceiling_cmap,
                    norm=ceiling_norm,
                    marker=marker,
                    s=30,
                    edgecolors=theme.INK_BLACK,
                    linewidths=0.6,
                    zorder=4,
                )
            elif annotate_targets:
                offset = offsets[model][target]
                axis.annotate(
                    f"{target:g}",
                    xy,
                    xytext=offset,
                    textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left",
                    va="bottom" if offset[1] > 0 else "top",
                    fontsize=theme.SIZE_ANNOTATION,
                    color=colour,
                    arrowprops=dict(arrowstyle="-", color=colour, lw=0.5),
                    gid="rate-target",
                )
    axis.set(
        xlabel="E rate (Hz)",
        ylabel="Test accuracy (%)",
        xlim=(-xmax * 0.03, xmax * 1.12),
        ylim=(40, 100),
    )
    axis.legend(
        fontsize=theme.SIZE_LEGEND,
        frameon=False,
        loc="lower right",
        title="★ unpenalised",
        title_fontsize=theme.SIZE_ANNOTATION,
    )
    if colour_targets:
        axis.set_ylim(60, 95)
        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [],
                [],
                color=theme.GREY_MID,
                ls=styles[kind],
                marker=marker,
                markerfacecolor="white",
                markeredgecolor=theme.INK_BLACK,
                label=label,
            )
            for kind, marker, label in (
                ("coba", "s", "Loop off"),
                ("ping", "D", "Loop on"),
                ("artificial", "^", "Artificial I"),
            )
        ]
        handles.append(
            Line2D(
                [],
                [],
                ls="",
                marker="*",
                markerfacecolor="white",
                markeredgecolor=theme.INK_BLACK,
                markersize=8,
                label="Unpenalised",
            )
        )
        axis.legend(handles=handles, loc="lower right", frameon=False)
        box = axis.get_position()
        axis.set_position((box.x0, box.y0, box.width * 0.86, box.height))
        bar_axis = axis.inset_axes([1.06, 0, 0.045, 1])
        bar = axis.figure.colorbar(
            plt.cm.ScalarMappable(norm=ceiling_norm, cmap=ceiling_cmap),
            cax=bar_axis,
            ticks=[1, 2.5, 5, 10, 25],
        )
        bar.ax.set_yticklabels(["1", "2.5", "5", "10", "25"])
        bar.ax.minorticks_off()
        bar.set_label("E-rate ceiling (Hz)")
    theme.despine(axis)


def _ceiling_response_dual_axis(axis, cases):
    """Six model/outcome traces over categorical ceiling settings."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    rate_axis = axis.twinx()
    ordered = sorted(
        (row for row in cases if row["target_hz"] is not None),
        key=lambda row: row["target_hz"],
    )
    ordered.append(next(row for row in cases if row["target_hz"] is None))
    x = np.arange(len(ordered))
    maximum, handles = 0, []
    for kind, label, marker in (
        ("coba", "Loop off", "s"),
        ("ping", "Loop on", "D"),
        ("artificial", "Artificial I", "^"),
    ):
        colour = MODEL_COLORS[kind]
        points = [
            row["test"] if kind == "artificial" else row["controls"][kind]
            for row in ordered
        ]
        axis.plot(
            x,
            [point["accuracy_pct"] for point in points],
            color=colour,
            marker=marker,
            ls="--",
            lw=1.4,
            ms=4,
            markerfacecolor="white",
        )
        rates = [point["e_rate_hz"] for point in points]
        rate_axis.plot(
            x,
            rates,
            color=colour,
            marker=marker,
            ls="-",
            lw=1.4,
            ms=4,
            markerfacecolor=colour,
            markeredgecolor=colour,
        )
        maximum = max(maximum, max(rates))
        handles.append(Line2D([], [], color=colour, marker=marker, label=label))
    axis.set(
        xlim=(-0.2, len(x) - 0.8),
        ylim=(60, 95),
        xlabel="E-rate ceiling (Hz)",
        ylabel="Test accuracy (%)",
    )
    axis.set_xticks(
        x,
        [
            "None" if row["target_hz"] is None else f"{row['target_hz']:g}"
            for row in ordered
        ],
    )
    rate_axis.set(ylim=(0, maximum * 1.1), ylabel="Mean E rate (Hz)")
    rate_axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.spines["right"].set_visible(False)
    rate_axis.spines["left"].set_visible(False)
    rate_axis.spines["right"].set_visible(True)
    rate_axis.spines["right"].set_linestyle("-")
    axis.spines["left"].set_linestyle("--")
    box = axis.get_position()
    axis.set_position((box.x0, box.y0, box.width, box.height * 0.78))
    rate_axis.set_position(axis.get_position())
    axis.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.03),
        ncol=3,
        frameon=False,
        borderpad=0.3,
        columnspacing=0.5,
        handlelength=1,
        handletextpad=0.3,
    )
    axis.spines["top"].set_visible(False)
    rate_axis.spines["top"].set_visible(False)
    return axis, rate_axis


def fig_results_compound(curves, rasters, artificial, timestep, out_path):
    """Three rasters above learning, rate-penalty and timestep comparisons."""
    theme.apply()
    plt.rcParams["savefig.bbox"] = "standard"
    fig = plt.figure(figsize=(240 / 25.4, 140 / 25.4))
    rows = fig.add_gridspec(
        2,
        1,
        height_ratios=(1.1, 1),
        hspace=0.60,
        top=0.92,
        bottom=0.15,
        left=0.08,
        right=0.95,
    )
    top = rows[0].subgridspec(1, 3, wspace=0.50)
    bottom = rows[1].subgridspec(1, 3, wspace=0.50)
    axes = [fig.add_subplot(top[0, index]) for index in range(3)] + [
        fig.add_subplot(bottom[0, index]) for index in range(3)
    ]
    for axis, model in zip(axes[:2], MODELS, strict=True):
        _baseline_raster(axis, rasters[model], MODEL_LABELS[model])
    _artificial_raster(axes[2], artificial)
    _learning_comparison(axes[3], curves, artificial)
    _artificial_frontier(axes[4], artificial["frontier"])
    plot_dt_sweep(timestep, out_path, axis=axes[5])
    axes[5].set_title("Timestep", loc="left", fontsize=theme.SIZE_LABEL)
    theme.label_panels(axes)
    save_figure(fig, out_path)
    plt.close(fig)


def _opening_circuit_diagram(axis, kind):
    """Compact aligned circuit key; loop off contains only the sensory path."""
    from matplotlib.patches import FancyBboxPatch

    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    source_colour = (
        MODEL_COLORS["artificial"] if kind == "artificial" else theme.DEEP_RED
    )
    nodes = (
        (0.10, 0.16, "X", theme.INK_BLACK),
        (0.42, 0.16, "E", theme.INK_BLACK),
        (
            0.81,
            0.32 if kind == "artificial" else 0.16,
            "Artificial I" if kind == "artificial" else "I",
            source_colour if kind != "coba" else theme.GREY_MID,
        ),
    )
    for x, width, label, colour in nodes:
        if kind == "coba" and label == "I":
            continue
        axis.add_patch(
            FancyBboxPatch(
                (x - width / 2, 0.16),
                width,
                0.68,
                boxstyle="round,pad=0,rounding_size=.055",
                facecolor="white",
                edgecolor=colour,
                linewidth=1.1,
                linestyle="--" if kind == "coba" and label == "I" else "-",
            )
        )
        axis.text(x, 0.50, label, ha="center", va="center", color=colour)
    axis.annotate(
        "",
        xy=(0.34, 0.50),
        xytext=(0.18, 0.50),
        arrowprops=dict(
            arrowstyle="-|>",
            color=theme.INK_BLACK,
            lw=1.25,
            mutation_scale=10,
            shrinkA=3,
            shrinkB=3,
        ),
    )
    if kind == "coba":
        return
    disabled = False
    style = "-"
    if kind != "artificial":
        axis.annotate(
            "",
            xy=(0.73, 0.70),
            xytext=(0.50, 0.70),
            arrowprops=dict(
                arrowstyle="-|>",
                color=theme.GREY_MID if disabled else theme.INK_BLACK,
                lw=1.25,
                linestyle=style,
                mutation_scale=10,
                shrinkA=3,
                shrinkB=3,
            ),
        )
    # A terminal bar distinguishes inhibition from the excitatory arrows.
    start = 0.65 if kind == "artificial" else 0.73
    colour = theme.GREY_MID if disabled else source_colour
    height = 0.50 if kind == "artificial" else 0.30
    axis.plot([start - 0.012, 0.515], [height, height], color=colour, lw=1.25, ls=style)
    axis.plot([0.515, 0.515], [height - 0.10, height + 0.10], color=colour, lw=1.5)


def fig_unified_opening(data, timestep, out_path, *, axes=None, diagram_axes=None):
    """Trained-network architecture, recorded dynamics and classification evidence."""
    theme.set_paper_mode(True)
    theme.apply()
    standalone = axes is None
    if standalone:
        fig = plt.figure(figsize=(240 / 25.4, 170 / 25.4))
        rows = fig.add_gridspec(
            3,
            1,
            height_ratios=(1.65, 1, 1.1),
            left=0.10,
            right=0.93,
            bottom=0.08,
            top=0.94,
            hspace=0.85,
        )
        top = rows[0].subgridspec(2, 3, height_ratios=(0.3, 1), hspace=0.3, wspace=0.55)
        dynamics_grid = rows[1].subgridspec(1, 3, wspace=0.55)
        learning_grid = rows[2].subgridspec(1, 3, wspace=0.55)
    else:
        fig = axes[0].figure
    for column, kind in enumerate((*MODELS, "artificial")):
        icon = fig.add_subplot(top[0, column]) if standalone else diagram_axes[column]
        _opening_circuit_diagram(icon, kind)
    rasters = (
        [fig.add_subplot(top[1, column]) for column in range(3)]
        if standalone
        else axes[:3]
    )
    for axis, kind in zip(rasters[:2], MODELS, strict=True):
        _baseline_raster(axis, data["rasters"][kind], MODEL_LABELS[kind] + " (TR01)")
        axis.set_xticks((0, 100, 200))
    _artificial_raster(rasters[2], data["artificial"])
    rasters[2].set_xticks((0, 100, 200))
    spectrum, rate_e, rate_i = (
        [fig.add_subplot(dynamics_grid[0, column]) for column in range(3)]
        if standalone
        else axes[3:6]
    )
    timestep_axis = fig.add_subplot(learning_grid[0, 2]) if standalone else axes[8]
    dynamics = data["dynamics"]
    response_rates = {
        **dynamics["rates"],
        "artificial": {
            **dynamics["rates"]["artificial"],
            "i": dynamics["rates"]["artificial"]["events"],
        },
    }
    insets = []
    for raster, kind in zip(rasters, (*MODELS, "artificial"), strict=True):
        values = dynamics["spectra"][kind]
        band = (values["frequency_hz"] >= 5) & (values["frequency_hz"] <= 150)
        colour = MODEL_COLORS[kind]
        label = {"coba": "Loop off", "ping": "Loop on", "artificial": "Artificial I"}[
            kind
        ]
        (trace,) = spectrum.plot(
            values["frequency_hz"][band],
            values["band_normalized_density"][band],
            color=colour,
            label=label,
        )
        if not standalone:
            frame = raster.inset_axes(
                [0.695, 0.035, 0.29, 0.455], facecolor="white", gid="loop-psd-frame"
            )
            frame.set(xticks=[], yticks=[])
            inset = frame.inset_axes([0.09, 0.55, 0.80, 0.38], gid="loop-psd-inset")
            inset.fill_between(
                *trace.get_data(), color=theme.GREY_LIGHT, alpha=0.3, linewidth=0
            )
            inset.plot(*trace.get_data(), color=theme.INK_BLACK)
            insets.append(inset)
            inset.set(xlim=(5, 150), xticks=[5, 50, 100, 150], yticks=[])
            inset.set_xlabel("Frequency (Hz)", labelpad=1)
            inset.spines[["left", "right", "top"]].set_visible(False)
        for axis, population in ((rate_e, "e"), (rate_i, "i")):
            if kind == "coba" and population == "i":
                continue
            inhibitory = not standalone and population == "i"
            response_colour = (
                colour
                if standalone
                else (theme.DEEP_RED if inhibitory else theme.INK_BLACK)
            )
            axis.plot(
                dynamics["configuration"]["input_rates_hz"],
                response_rates[kind][population],
                color=response_colour,
                marker=MODEL_MARKERS[kind],
                linestyle="--" if inhibitory else "-",
                markerfacecolor="white" if inhibitory else response_colour,
                label="_nolegend_" if inhibitory else label,
            )
    spectrum.set(
        xlim=(0, 155),
        xscale="linear",
        yscale="linear",
        ylim=(0, None),
        xlabel="Frequency (Hz)",
        ylabel="Normalised PSD\n(Hz⁻¹)",
        title="Spectra from A–C (E)",
    )
    for inset in insets:
        inset.set_ylim(spectrum.get_ylim())
    spectrum.set_xticks(range(0, 151, 25))
    spectrum.legend(
        frameon=False,
        loc="upper right",
        ncol=1,
        handlelength=1,
        columnspacing=0.6,
        handletextpad=0.3,
    )
    max_rate = max(
        max(response_rates[kind][population])
        for kind in (*MODELS, "artificial")
        for population in ("e", "i")
    )
    rate_axes = (
        ((rate_e, "E"), (rate_i, "I"))
        if standalone
        else ((rate_e, "Per-neuron/channel"),)
    )
    for axis, population in rate_axes:
        axis.set(
            xlabel="Max. pixel rate (Hz)" if standalone else "Poisson input rate (Hz)",
            ylabel=population + " rate (Hz)",
            title=f"Input response ({population})",
            ylim=(0 if standalone else -0.05 * max_rate, max_rate * 1.08),
        )
        axis.set_xscale("linear")
        axis.set_xlim(0, 105)
        axis.set_xticks((0, 25, 50, 75, 100))
        if standalone:
            axis.legend(
                frameon=False, loc="upper left", handlelength=1, handletextpad=0.3
            )
        else:
            from matplotlib.lines import Line2D

            models, _ = axis.get_legend_handles_labels()
            keys = [
                Line2D(
                    [],
                    [],
                    color=line.get_color(),
                    marker=line.get_marker(),
                    linestyle="",
                    label=line.get_label(),
                )
                for line in models
            ]
            keys.extend(
                Line2D([], [], color=colour, linestyle=style, label=pop)
                for pop, colour, style in (
                    ("E", theme.INK_BLACK, "-"),
                    ("I", theme.DEEP_RED, "--"),
                )
            )
            axis.legend(
                handles=keys,
                loc="upper left",
                frameon=False,
                ncol=2,
                fontsize=7,
                borderpad=0,
                labelspacing=0.25,
                handlelength=1.8,
                columnspacing=0.6,
                handletextpad=0.3,
            ).set_gid("input-response-legend")
    for axis in (spectrum, rate_e, rate_i):
        theme.despine(axis)
    plot_dt_sweep(timestep, out_path, axis=timestep_axis, accuracy_left=not standalone)
    timestep_axis.set_title("Timestep")
    learning = fig.add_subplot(learning_grid[0, 0]) if standalone else axes[6]
    frontier = fig.add_subplot(learning_grid[0, 1]) if standalone else axes[7]
    _learning_comparison(
        learning,
        data["results"]["plot_data"]["baseline"],
        data["artificial"],
        connect_endpoints=not standalone,
    )
    if not standalone:
        learning.get_legend().set_loc("lower left")
    learning.set_title("Validation learning")
    learning.set_ylabel("Val accuracy (%)")
    if standalone:
        _artificial_frontier(frontier, data["artificial"]["frontier"])
    else:
        _ceiling_response_dual_axis(frontier, data["artificial"]["frontier"])
    frontier.set_title("Test accuracy and activity")
    frontier.set_ylabel("Test accuracy (%)")
    if standalone:
        theme.label_panels(
            (*rasters, spectrum, rate_e, rate_i, learning, frontier, timestep_axis)
        )
        save_figure(fig, out_path)
        plt.close(fig)


def fig_loop_transfer_compound(points, rhythmicity, out_path, run_id, *, axis=None):
    """Accuracy/rhythmicity above E/I rates, sharing the bottom strength axis."""
    theme.apply()
    standalone = axis is None
    if standalone:
        fig, accuracy = plt.subplots(figsize=(180 / 25.4, 3.15))
        fig.subplots_adjust(left=0.12, right=0.86, bottom=0.18, top=0.83)
    else:
        accuracy, fig = axis, axis.figure
    box = accuracy.get_position()
    accuracy.set_position(
        (box.x0, box.y0 + 0.565 * box.height, box.width, 0.435 * box.height)
    )
    strengths = np.asarray([row["ei_strength"] for row in points])
    means = np.asarray([row["acc"] for row in points])
    deviations = np.asarray([row["acc_sd"] for row in points])
    accuracy.plot(
        strengths,
        means,
        marker="s",
        ms=3,
        ls="-",
        lw=0.9,
        markerfacecolor=theme.INK_BLACK,
        color=theme.INK_BLACK,
        label="Accuracy",
        gid="loop-secondary",
    )
    accuracy.fill_between(
        strengths,
        means - deviations,
        means + deviations,
        color=theme.INK_BLACK,
        alpha=0.15,
        linewidth=0,
    )
    accuracy.set(
        xlabel="",
        ylabel="Accuracy (%)",
        ylim=(0, 100),
        xlim=(-0.05, 1.05),
        xticks=[0, 0.3, 0.6, 0.9],
    )
    theme.despine(accuracy)
    accuracy.spines["left"].set_linestyle("-")
    rhythm = accuracy.twinx()
    rhythm.set_position(accuracy.get_position())
    rhythm.plot(
        [row["ei_strength"] for row in rhythmicity],
        [np.nan if row["contrast"] is None else row["contrast"] for row in rhythmicity],
        color=theme.GREY_MID,
        marker="^",
        ms=3,
        ls="-",
        lw=0.9,
        label="Rhythmicity (one image)",
        gid="loop-secondary",
    )
    rhythm.set(ylabel="Rhythmicity", ylim=(0, 1.05))
    rhythm.spines[["left", "top"]].set_visible(False)
    rhythm.spines["right"].set(visible=True, linestyle="-", color=theme.GREY_MID)
    rhythm.tick_params(axis="y", colors=theme.GREY_MID)
    rhythm.yaxis.label.set_color(theme.GREY_MID)
    # The rate plot sits below the shared accuracy/rhythmicity plot.
    accuracy.set_zorder(rhythm.get_zorder() + 1)
    accuracy.patch.set_visible(False)
    rate = accuracy.inset_axes([0, -0.565 / 0.435, 1, 1], gid="loop-rate-inset")
    rate.sharex(accuracy)
    accuracy.tick_params(axis="x", bottom=False, labelbottom=False)
    rhythm.tick_params(axis="x", bottom=False, labelbottom=False)
    rate.set_facecolor("white")
    for key, sd_key, colour, marker, label in (
        ("hid_rate_hz", "hid_rate_hz_sd", theme.INK_BLACK, "o", "E"),
        ("inh_rate_hz", "inh_rate_hz_sd", theme.DEEP_RED, "s", "I"),
    ):
        values = np.asarray([row[key] for row in points])
        sd = np.asarray([row[sd_key] for row in points])
        rate.plot(strengths, values, color=colour, marker=marker, label=label)
        rate.fill_between(
            strengths, values - sd, values + sd, color=colour, alpha=0.15, linewidth=0
        )
    rate.set(
        xlabel="Loop strength",
        ylabel="Rate (Hz)",
        xlim=(-0.05, 1.05),
        ylim=(0, None),
        xticks=[0, 0.5, 1],
        yticks=[0, 40, 80],
    )
    theme.despine(rate)
    rate.legend(
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=9,
        handlelength=1,
        columnspacing=0.7,
        handletextpad=0.3,
    )
    lines = [*accuracy.lines, *rhythm.lines]
    accuracy.legend(
        lines,
        [line.get_label() for line in lines],
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=2,
        handlelength=1.5,
        columnspacing=0.8,
        borderaxespad=0,
    ).set_gid("loop-legend")
    if standalone:
        save_figure(fig, out_path, formats=("svg", "pdf"))
        plt.close(fig)


def fig_training_summary(data, out_path: Path, run_id: str, *, axes=None) -> None:
    """Activity and directly labelled accuracy–rhythmicity means ± SEM."""
    conditions = [
        "frozen_ping",
        "trainable_ping_init",
        "trainable_small_init",
        "trainable_zero_init",
    ]
    x = np.arange(len(conditions))
    theme.set_paper_mode(True)
    theme.apply()
    standalone = axes is None
    if standalone:
        fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 2.8))
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.82, wspace=0.40)
    else:
        fig = axes[0].figure
    for axis, key, offset, color, marker, title, ylabel, label in [
        (
            axes[0],
            "e_rate_hz",
            -0.18,
            theme.INK_BLACK,
            "o",
            "Activity",
            "Rate (Hz)",
            "E",
        ),
        (axes[0], "i_rate_hz", 0.18, theme.DEEP_RED, "s", "Activity", "Rate (Hz)", "I"),
    ]:
        theme.despine(axis)
        axis.set(xlim=(-0.5, 3.5), ylabel=ylabel)
        axis.set_xticks(x, ["Frozen", "Std.", "10%", "Zero"])
        axis.tick_params(axis="x", length=0, labelsize=theme.SIZE_LABEL - 2)
        axis.set_title(title, loc="left", fontsize=theme.SIZE_LABEL)
        means = [data["outcomes"][condition][key]["mean"] for condition in conditions]
        sem = [data["outcomes"][condition][key]["sem"] for condition in conditions]
        for index, condition in enumerate(conditions):
            values = data["outcomes"][condition][key]["values"]
            axis.scatter(
                index + offset + np.linspace(-0.08, 0.08, len(values)),
                values,
                s=10,
                facecolors="none",
                edgecolors=color,
                linewidths=0.7,
                zorder=3,
                clip_on=False,
            )
        axis.errorbar(
            x + offset,
            means,
            yerr=sem,
            fmt=marker,
            linestyle="none",
            color=color,
            markersize=4,
            capsize=2,
            elinewidth=0.8,
            zorder=4,
            clip_on=False,
            label=label,
        )
    axes[0].set_ylim(0, 125)
    axes[0].legend(
        frameon=False,
        loc="upper right",
        fontsize=theme.SIZE_LEGEND - 1,
        handlelength=1,
        handletextpad=0.4,
    )
    performance = axes[1]
    theme.despine(performance)
    performance.set(
        xlim=(-0.08, 1.08),
        ylim=(84, 94),
        xlabel="Rhythmicity",
        ylabel="Test accuracy (%)",
    )
    performance.set_title(
        "Training: performance", loc="left", fontsize=theme.SIZE_LABEL
    )
    for condition, label, marker, offset in zip(
        conditions,
        ("Frozen", "Std.", "10%", "Zero"),
        ("o", "s", "D", "^"),
        ((-8, -15), (10, 0), (10, -8), (10, 13)),
        strict=True,
    ):
        outcome = data["outcomes"][condition]
        contrast, accuracy = outcome["contrast"], outcome["acc"]
        performance.errorbar(
            contrast["mean"],
            accuracy["mean"],
            xerr=contrast["sem"],
            yerr=accuracy["sem"],
            fmt=marker,
            color=theme.INK_BLACK,
            markersize=4,
            capsize=2,
            elinewidth=0.8,
        )
        performance.annotate(
            label,
            (contrast["mean"], accuracy["mean"]),
            xytext=offset,
            textcoords="offset points",
            ha="right" if label == "Frozen" else "left",
            fontsize=theme.SIZE_ANNOTATION,
        )
    if standalone:
        theme.label_panels(axes)
        save_figure(fig, out_path)
        plt.close(fig)


def plot_training_overlay(data, axis):
    """Grouped R/E/I bars with accuracy just above each group’s highest error bar."""
    conditions = (
        "frozen_ping",
        "trainable_ping_init",
        "trainable_small_init",
        "trainable_zero_init",
    )
    x = np.arange(len(conditions))
    rates = axis.twinx()
    theme.despine(axis)
    theme.despine(rates)
    rates.spines["left"].set_visible(False)
    rates.spines["right"].set_visible(True)
    rates.set(ylim=(0, 125), ylabel="Per-neuron rate (Hz)")
    rates.set_zorder(axis.get_zorder())
    axis.set_zorder(rates.get_zorder() + 1)
    axis.patch.set_visible(False)
    from matplotlib.colors import to_rgba

    for key, offset, color, label in (
        ("e_rate_hz", 0, theme.INK_BLACK, "E"),
        ("i_rate_hz", 0.26, theme.DEEP_RED, "I"),
    ):
        summaries = [data["outcomes"][condition][key] for condition in conditions]
        rates.bar(
            x + offset,
            [row["mean"] for row in summaries],
            width=0.23,
            facecolor=to_rgba(color, 0.08),
            edgecolor=to_rgba(color, 0.35),
            label=label,
            linewidth=0.7,
            yerr=[row["sem"] for row in summaries],
            capsize=2,
            error_kw={"ecolor": color, "alpha": 0.3, "elinewidth": 0.7},
        )
    axis.set(
        xlim=(-0.55, 3.55),
        ylim=(0, 1.5),
        xlabel="Training condition",
        ylabel="Rhythmicity",
    )
    axis.set_xticks(x, ["Frozen", "Std.", "10%", "Zero"])
    contrasts = [data["outcomes"][condition]["contrast"] for condition in conditions]
    axis.bar(
        x - 0.26,
        [row["mean"] for row in contrasts],
        width=0.23,
        color=theme.INK_BLACK,
        linewidth=0,
        label="Rhythmicity",
        yerr=[row["sem"] for row in contrasts],
        capsize=2,
        error_kw={"ecolor": theme.INK_BLACK, "elinewidth": 0.8},
    )
    for index, condition in enumerate(conditions):
        outcome = data["outcomes"][condition]
        accuracy = outcome["acc"]
        # Both scales start at zero. Compare their upper endpoints in axes coordinates.
        top = max(
            (outcome[key]["mean"] + outcome[key]["sem"]) / scale.get_ylim()[1]
            for key, scale in (
                ("contrast", axis),
                ("e_rate_hz", rates),
                ("i_rate_hz", rates),
            )
        )
        axis.annotate(
            f"{accuracy['mean']:.1f}±{accuracy['sem']:.1f}%",
            xy=(index, top),
            xycoords=axis.get_xaxis_transform(),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=INSET_TEXT_PT,
            gid="training-accuracy",
        )
    handles, labels = rates.get_legend_handles_labels()
    point_handles, point_labels = axis.get_legend_handles_labels()
    axis.legend(
        point_handles + handles,
        point_labels + labels,
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=3,
        frameon=False,
        columnspacing=0.7,
        handlelength=1,
        handletextpad=0.3,
        fontsize=theme.SIZE_LEGEND - 1,
    )
    return rates


def fig_loop_training_compound(transfer, training, out_path):
    """Post-training loop insertion beside the separate recurrent-training study."""
    theme.set_paper_mode(True)
    theme.apply()
    fig = plt.figure(figsize=(240 / 25.4, 135 / 25.4))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(1.35, 1),
        left=0.17,
        right=0.98,
        bottom=0.13,
        top=0.86,
        wspace=0.65,
        hspace=0.90,
    )
    insertion = fig.add_subplot(grid[:, 0])
    activity = fig.add_subplot(grid[0, 1])
    performance = fig.add_subplot(grid[1, 1])
    fig_loop_transfer_compound(
        transfer["points"],
        transfer["rhythmicity"]["rows"],
        out_path,
        "",
        axis=insertion,
    )
    insertion.set_title(
        "Post-training loop insertion", loc="left", fontsize=theme.SIZE_LABEL, pad=35
    )
    fig_training_summary(training, out_path, "", axes=(activity, performance))
    activity.set_title("Training: activity", loc="left", fontsize=theme.SIZE_LABEL)
    theme.label_panels((insertion, activity, performance))
    save_figure(fig, out_path)
    plt.close(fig)


def plot_perturbation_curves(
    data: dict, out_path: Path, run_id: str, *, axes=None
) -> None:
    """Plot saved across-seed means and sample-SD envelopes."""
    theme.apply()
    standalone = axes is None
    if standalone:
        (fig, axes) = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True)
    fig = axes[0].figure
    use_pct = data["use_pct"]
    ax_drop = axes[0]
    for model in MODELS:
        row = data["panels"]["drop"][model]
        (xs, means, lo, hi) = (row[k] for k in ("x", "mean", "lo", "hi"))
        ax_drop.plot(
            xs,
            means,
            marker=MODEL_MARKERS[model],
            markersize=5,
            linewidth=1.4,
            color=MODEL_COLORS[model],
            label=model.upper(),
            zorder=3 if model == "coba" else 2,
        )
        ax_drop.fill_between(
            xs, lo, hi, color=MODEL_COLORS[model], alpha=0.15, linewidth=0
        )
    ax_drop.set_xlabel("Spike-deletion probability (%)", fontsize=theme.SIZE_LABEL)
    ax_drop.set_title(
        "Drop — Bernoulli deletion", fontsize=theme.SIZE_LABEL, loc="left", pad=4
    )
    ax_drop.set_xlim(-2, 102)
    ax_add = axes[1]
    if use_pct:
        for model in MODELS:
            row = data["panels"]["add"][model]
            (xs, means, lo, hi) = (row[k] for k in ("x", "mean", "lo", "hi"))
            ax_add.plot(
                xs,
                means,
                marker=MODEL_MARKERS[model],
                markersize=5,
                linewidth=1.4,
                color=MODEL_COLORS[model],
                label=model.upper(),
                zorder=3 if model == "coba" else 2,
            )
            ax_add.fill_between(
                xs, lo, hi, color=MODEL_COLORS[model], alpha=0.15, linewidth=0
            )
        ax_add.set_xlabel(
            "Nominal added rate / baseline E rate (%)"
            if data.get("relative_test_baseline")
            else "Nominal added rate / reference E rate (%)",
            fontsize=theme.SIZE_LABEL,
        )
        ax_add.set_title(
            "Add — Bernoulli insertion", fontsize=theme.SIZE_LABEL, loc="left", pad=4
        )
        maximum = max(max(row["x"]) for row in data["panels"]["add"].values())
        margin = max(1.0, 0.03 * maximum)
        ax_add.set_xlim(-margin, maximum + margin)
    else:
        for model in MODELS:
            row = data["panels"]["add"][model]
            (xs, means, lo, hi) = (row[k] for k in ("x", "mean", "lo", "hi"))
            ax_add.plot(
                xs,
                means,
                marker=MODEL_MARKERS[model],
                markersize=5,
                linewidth=1.4,
                color=MODEL_COLORS[model],
                label=model.upper(),
                zorder=3 if model == "coba" else 2,
            )
            ax_add.fill_between(
                xs, lo, hi, color=MODEL_COLORS[model], alpha=0.15, linewidth=0
            )
        ax_add.set_xlabel("Nominal added rate (Hz / neuron)", fontsize=theme.SIZE_LABEL)
        ax_add.set_title(
            "Add — Bernoulli insertion", fontsize=theme.SIZE_LABEL, loc="left", pad=4
        )
    for ax in axes:
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=theme.SIZE_TICK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
        ax.grid(True, axis="y", alpha=0.15, linewidth=0.5)
    ax_drop.set_ylabel("Test accuracy (%)", fontsize=theme.SIZE_LABEL)
    (legend_handles, legend_labels) = ax_add.get_legend_handles_labels()
    legend_handles.append(
        Patch(
            facecolor=theme.INK_BLACK, edgecolor="none", alpha=0.15, label="±1 SD band"
        )
    )
    legend_labels.append("±1 SD band")
    ax_add.legend(
        legend_handles,
        legend_labels,
        loc="upper right",
        fontsize=theme.SIZE_LEGEND,
        frameon=False,
    )
    if standalone:
        theme.label_panels(axes)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path)
        plt.close(fig)


def plot_perturbation_overlay(data, axis):
    """Share percentage coordinates while retaining intervention definitions."""
    if not data["use_pct"] or not data.get("relative_test_baseline"):
        raise ValueError(
            "Merged perturbations require baseline-relative insertion percentages"
        )
    for key, style in (("drop", "-"), ("add", "--")):
        for model in MODELS:
            row = data["panels"][key][model]
            axis.plot(
                row["x"],
                row["mean"],
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                linestyle=style,
                markerfacecolor=MODEL_COLORS[model] if key == "drop" else "white",
                markersize=4,
                linewidth=1.4,
                label=f"{MODEL_LABELS[model]} {'delete' if key == 'drop' else 'insert'}",
            )
            axis.fill_between(
                row["x"],
                row["lo"],
                row["hi"],
                color=MODEL_COLORS[model],
                alpha=0.15,
                linewidth=0,
            )
    axis.set(
        xlabel="Perturbation (%)",
        ylabel="Test accuracy (%)",
        xlim=(-4, 204),
        ylim=(0, 100),
    )
    axis.set_xticks([0, 50, 100, 150, 200])
    axis.yaxis.set_major_locator(mticker.MultipleLocator(20))
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        loc="lower left", frameon=False, fontsize=7, handlelength=1.6, handletextpad=0.4
    ).set_gid("perturbation-legend")


def _compound_raster_panel(ax, s: dict, title: str) -> None:
    """One raster panel — E (black) below, I (red) above."""
    (n_e, n_i, gap) = (s["e"].shape[1], s["i"].shape[1], 6)
    T = s["e"].shape[0]
    t_axis = np.arange(T) * s["dt"]
    (e_t, e_n) = np.where(s["e"])
    (i_t, i_n) = np.where(s["i"])
    ax.scatter(t_axis[e_t], e_n, s=1.5, c=theme.INK_BLACK, marker=".", linewidths=0.4)
    ax.scatter(
        t_axis[i_t],
        i_n + n_e + gap,
        s=1.5,
        c=theme.DEEP_RED,
        marker=".",
        linewidths=0.4,
    )
    ax.set_ylim(-2, n_e + n_i + gap + 2)
    ax.set_yticks([n_e / 2, n_e + gap + n_i / 2])
    ax.set_yticklabels(["E", "I"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, s["t_ms"])
    ax.set_title(title, fontsize=theme.SIZE_LABEL)
    theme.despine(ax)


def _jitter_comparison(rate, accuracy, sweeps):
    """Compare replay protocols at their measured jitter settings through 14 ms."""
    from matplotlib.lines import Line2D

    handles = []
    for key, label, colour, marker in (
        ("cell_jitter_sweep", "Independent", theme.INK_BLACK, "o"),
        ("jitter_sweep", "Grouped", theme.DEEP_RED, "s"),
    ):
        rows = [row for row in sweeps[key] if row["sigma_ms"] <= 14]
        sigma = [row["sigma_ms"] for row in rows]
        rate.plot(
            sigma,
            [row["e_rate_hz"]["mean"] for row in rows],
            color=colour,
            marker=marker,
            ls="--",
            markerfacecolor=colour,
        )
        accuracy.plot(
            sigma,
            [row["acc"]["mean"] for row in rows],
            color=colour,
            marker=marker,
            ls="-",
            markerfacecolor=colour,
        )
        handles.append(Line2D([], [], color=colour, marker=marker, ls="", label=label))
    rate.set(
        xlabel="Jitter σ (ms)",
        ylabel="E rate (Hz)",
        xlim=(-0.35, 14.35),
        xticks=range(0, 15, 2),
        ylim=(-4, 100),
        yticks=range(0, 101, 25),
    )
    accuracy.set(ylabel="Test accuracy (%)", ylim=(0, 100), yticks=range(0, 101, 25))
    rate.spines[["top", "right"]].set_visible(False)
    accuracy.spines[["top", "left", "bottom"]].set_visible(False)
    rate.spines["left"].set_linestyle("--")
    accuracy.spines["right"].set(visible=True, linestyle="-")
    handles.extend(
        Line2D([], [], color=theme.INK_BLACK, ls=style, label=label)
        for style, label in (("-", "Accuracy"), ("--", "E rate"))
    )
    box = rate.get_position()
    rate.set_position((box.x0, box.y0, box.width, box.height * 0.78))
    rate.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.03),
        frameon=False,
        ncol=4,
        handlelength=1.5,
        handletextpad=0.25,
        borderpad=0,
        columnspacing=0.55,
    ).set_gid("jitter-legend")


def _compound_sweep_panel(
    ax,
    rows: list[dict],
    *,
    xlabel: str,
    title: str,
    xlim: tuple[float, float],
    legend_loc: str,
    accuracy_dashed: bool = False,
) -> None:
    """One sweep panel — E (black), I (red), accuracy (grey, twin axis) vs σ."""
    sig = [r["sigma_ms"] for r in rows]
    e_means = [r["e_rate_hz"]["mean"] for r in rows]
    i_means = [r["i_rate_hz"]["mean"] for r in rows]
    a_means = [r["acc"]["mean"] for r in rows]
    ax.plot(
        sig, e_means, marker="o", ms=3, lw=1.4, color=theme.INK_BLACK, label="E rate"
    )
    ax.plot(
        sig,
        i_means,
        marker="s",
        ms=3,
        lw=1.4,
        color=theme.DEEP_RED,
        ls="-",
        label="realised I",
    )
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=theme.SIZE_LABEL)
    ax.set_ylabel("Firing rate (Hz)", color=theme.INK_BLACK, fontsize=theme.SIZE_LABEL)
    ax.tick_params(axis="y", labelcolor=theme.INK_BLACK)
    ax.set_title(title, fontsize=theme.SIZE_LABEL)
    ax_acc = ax.twinx()
    ax_acc.plot(
        sig, a_means, marker="s", ms=3, lw=1.4, color=theme.GREY_MID, label="accuracy"
    )
    ax_acc.set_ylabel(
        "Test accuracy (%)", color=theme.GREY_MID, fontsize=theme.SIZE_LABEL
    )
    ax_acc.tick_params(axis="y", labelcolor=theme.GREY_MID)
    ax_acc.set_ylim(0, 100)
    ax.spines["top"].set_visible(False)
    ax_acc.spines["top"].set_visible(False)
    if accuracy_dashed:
        ax_acc.lines[0].set(
            color=theme.INK_BLACK,
            linestyle="--",
            markerfacecolor="white",
            markeredgecolor=theme.INK_BLACK,
        )
        ax_acc.yaxis.label.set_color(theme.INK_BLACK)
        ax_acc.tick_params(axis="y", colors=theme.INK_BLACK)
        ax.spines["right"].set_visible(False)
        ax_acc.spines["left"].set_visible(False)
        ax_acc.spines["right"].set(color=theme.INK_BLACK, linestyle="--", visible=True)
    (h_rate, l_rate) = ax.get_legend_handles_labels()
    (h_acc, l_acc) = ax_acc.get_legend_handles_labels()
    ax.legend(
        h_rate + h_acc,
        l_rate + l_acc,
        loc=legend_loc,
        frameon=False,
        fontsize=theme.SIZE_ANNOTATION,
    )


def fig_rhythm_compound(
    cyc_rows: list[dict],
    cell_rows: list[dict],
    raster_cyc: dict,
    raster_cell: dict,
    out_path: Path,
) -> None:
    """2×2 compound comparing independent-spike and fixed-window jitter.

    Top row: illustrative single-trial rasters. Bottom row: full sweep means.
    The figure reports realised spike rates without claiming measured synchrony
    or matched postsynaptic conductance.
    """
    theme.apply()
    prev_bbox = plt.rcParams["savefig.bbox"]
    plt.rcParams["savefig.bbox"] = "standard"
    (fig, axes) = plt.subplots(2, 2, figsize=(180 / 25.4, 4.5))
    shared_sweep_xlim = (0.0, 14.0)
    _compound_raster_panel(axes[0, 0], raster_cell, "Independent-spike jitter")
    _compound_raster_panel(axes[0, 1], raster_cyc, "Fixed-window group jitter")
    _compound_sweep_panel(
        axes[1, 0],
        cell_rows,
        xlabel="Jitter σ (ms)",
        title="Independent-spike jitter",
        xlim=shared_sweep_xlim,
        legend_loc="center right",
    )
    _compound_sweep_panel(
        axes[1, 1],
        cyc_rows,
        xlabel="Jitter σ (ms)",
        title="Fixed-window group jitter",
        xlim=shared_sweep_xlim,
        legend_loc="center left",
    )
    (handles, labels) = axes[1, 0].get_legend_handles_labels()
    legend = axes[1, 0].get_legend()
    handles = legend.legend_handles
    labels = [text.get_text() for text in legend.get_texts()]
    for ax in axes[1]:
        ax.get_legend().remove()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.02, 1.0),
        ncol=3,
        frameon=False,
        fontsize=theme.SIZE_BASE,
    )
    for ax in axes[0]:
        ax.set_xlabel("Time (ms)")
    theme.label_panels(axes.flat)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=1.5, w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg",))
    plt.close(fig)
    plt.rcParams["savefig.bbox"] = prev_bbox


def plot_perturbation_compound(perturbation, replay, out_path):
    """Deletion/insertion above the two saved count-preserving jitter comparisons."""
    theme.apply()
    fig, axes = plt.subplots(
        3, 2, figsize=(240 / 25.4, 150 / 25.4), layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.10, hspace=0.12, wspace=0.12)
    plot_perturbation_curves(perturbation, out_path, "", axes=axes[0])
    _compound_raster_panel(
        axes[1, 0], replay["rasters"]["cell"], "Independent-spike jitter"
    )
    _compound_raster_panel(
        axes[1, 1], replay["rasters"]["cycle"], "Fixed-window group jitter"
    )
    for axis in axes[1]:
        axis.set_xlabel("Time (ms)")
    _compound_sweep_panel(
        axes[2, 0],
        replay["results"]["aggregate"]["cell_jitter_sweep"],
        xlabel="Jitter σ (ms)",
        title="Independent-spike jitter",
        xlim=(0.0, 14.0),
        legend_loc="center right",
    )
    _compound_sweep_panel(
        axes[2, 1],
        replay["results"]["aggregate"]["jitter_sweep"],
        xlabel="Jitter σ (ms)",
        title="Fixed-window group jitter",
        xlim=(0.0, 14.0),
        legend_loc="center left",
    )
    theme.label_panels(axes.flat)
    save_figure(fig, out_path)
    plt.close(fig)


def plot_dt_sweep(
    rows: list[dict], out_path: Path, *, axis=None, accuracy_left=False
) -> None:
    """E rate (left axis) and accuracy (right axis) vs Δt (log)."""
    standalone = axis is None
    if standalone:
        theme.apply()
    dts_sorted = [row["dt_ms"] for row in rows]
    e_means = [row["e_rate_hz"]["mean"] for row in rows]
    e_sems = [row["e_rate_hz"]["sem"] for row in rows]
    acc_means = [row["acc"]["mean"] for row in rows]
    acc_sems = [row["acc"]["sem"] for row in rows]
    if standalone:
        fig, ax_rate = plt.subplots(figsize=(5.6, 3.5))
    else:
        ax_rate = axis
        fig = axis.figure
    ax_rate.errorbar(
        dts_sorted,
        e_means,
        yerr=e_sems,
        marker="D",
        markersize=6 if standalone else 3.5,
        lw=1.4,
        color=theme.INK_BLACK,
        capsize=3,
        label="E rate (Hz)",
        linestyle="-",
        markerfacecolor=theme.INK_BLACK,
    )
    ax_rate.set_xscale("log")
    ax_rate.set_xlabel("Δt (ms)", fontsize=theme.SIZE_LABEL)
    ax_rate.set_ylabel(
        "Hidden E rate (Hz)" if standalone else "E rate (Hz)",
        fontsize=theme.SIZE_LABEL,
        color=theme.INK_BLACK,
    )
    ax_rate.tick_params(axis="y", labelcolor=theme.INK_BLACK)
    ax_rate.set_ylim(0, 50)
    ax_rate.set_xticks(dts_sorted)
    ax_rate.set_xticklabels([f"{d:g}" for d in dts_sorted])
    ax_rate.spines["top"].set_visible(False)
    ax_acc = ax_rate.twinx()
    if ax_rate.get_gid() == "timestep-inset":
        ax_acc.set_gid("timestep-inset")
    ax_acc.errorbar(
        dts_sorted,
        acc_means,
        yerr=acc_sems,
        marker="s",
        markersize=6 if standalone else 3.5,
        lw=1.4,
        color=theme.INK_BLACK if accuracy_left else theme.DEEP_RED,
        capsize=3,
        label="Test accuracy (%)",
        linestyle="--",
        markerfacecolor="white",
    )
    ax_acc.set_ylabel(
        "Accuracy (%)"
        if ax_rate.get_gid() == "timestep-inset"
        else "Test accuracy (%)",
        fontsize=theme.SIZE_LABEL,
        color=theme.INK_BLACK if accuracy_left else theme.DEEP_RED,
    )
    ax_acc.tick_params(
        axis="y", labelcolor=theme.INK_BLACK if accuracy_left else theme.DEEP_RED
    )
    ax_acc.set_ylim(0, 100)
    if ax_rate.get_gid() == "timestep-inset":
        ax_acc.set_yticks([0, 50, 100])
        ax_rate.set_yticks([0, 25, 50])
    ax_acc.spines["top"].set_visible(False)
    if accuracy_left:
        ax_rate.yaxis.tick_right()
        ax_rate.yaxis.set_label_position("right")
        ax_rate.spines["left"].set_visible(False)
        ax_rate.spines["right"].set_visible(True)
        ax_rate.spines["right"].set_linestyle("-")
        ax_acc.yaxis.tick_left()
        ax_acc.yaxis.set_label_position("left")
        ax_acc.spines["right"].set_visible(False)
        ax_acc.spines["left"].set_visible(True)
        ax_acc.spines["left"].set_linestyle("--")
    else:
        ax_acc.spines["right"].set_visible(True)
        ax_acc.spines["right"].set_linestyle("--")
    if standalone:
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path)
        plt.close(fig)


def _rate_alpha(rate_hz: float, rates_hz: np.ndarray) -> float:
    """Map the displayed log-rate range onto a visible opacity range."""
    log_rates = np.log(np.asarray(rates_hz, dtype=float))
    if log_rates.max() == log_rates.min():
        return 1.0
    return float(
        0.2
        + 0.8
        * (np.log(rate_hz) - log_rates.min())
        / (log_rates.max() - log_rates.min())
    )


def _draw_stream_example(stream, axes, *, compact=False):
    fig = axes[0].figure
    boundaries = np.asarray(stream["boundaries"]) * stream["dt_ms"]
    rates = np.asarray([condition[1] for condition in stream["conditions"]])
    total_ms = boundaries[-1]
    time_ms = np.arange(len(stream["probabilities"])) * stream["dt_ms"]
    thumbnail_axis = axes[0]
    thumbnail_axis.set(xlim=(0, total_ms), ylim=(0, 1))
    thumbnail_axis.axis("off")
    for index, ((duration, rate), start, stop) in enumerate(
        zip(stream["conditions"], boundaries[:-1], boundaries[1:], strict=True)
    ):
        if not compact:
            thumbnail_axis.add_patch(
                Rectangle(
                    (start, 0),
                    stop - start,
                    0.56,
                    fill=False,
                    edgecolor=theme.INK_BLACK,
                    linewidth=0.6,
                    clip_on=False,
                )
            )
        box = thumbnail_axis.get_position()
        side = min(
            box.height * fig.get_figheight() * (0.9 if compact else 0.5),
            (np.diff(boundaries).min() if compact else stop - start)
            / total_ms
            * box.width
            * fig.get_figwidth()
            * 0.82,
        )
        (width, height) = (side / fig.get_figwidth(), side / fig.get_figheight())
        center = box.x0 + (start + stop) / 2 / total_ms * box.width
        inset = fig.add_axes(
            (
                center - width / 2,
                box.y0 + (box.height - height) / 2
                if compact
                else box.y0 + box.height * 0.03,
                width,
                height,
            )
        )
        inset.imshow(
            np.asarray(stream["pixels"])[index].reshape(28, 28),
            cmap="Greys",
            interpolation="nearest",
            alpha=_rate_alpha(rate, rates),
        )
        inset.axis("off")
        if compact:
            continue
        thumbnail_axis.text(
            (start + stop) / 2,
            1.0,
            f"{duration:g} ms\n{rate:g} Hz",
            ha="center",
            va="top",
            fontsize=7,
            linespacing=1.2,
        )
        thumbnail_axis.text(
            (start + stop) / 2,
            -0.1,
            f"{stream['labels'][index]}→{stream['predictions'][index]}",
            ha="center",
            va="top",
            fontsize=7,
        )
    if compact:
        e_t, e_cell = np.nonzero(stream["spikes_e"])
        i_t, i_cell = np.nonzero(stream["spikes_i"])
        _baseline_raster(
            axes[1],
            {
                "dt": stream["dt_ms"],
                "n_e": stream["spikes_e"].shape[1],
                "n_i": stream["spikes_i"].shape[1],
                "T": len(stream["probabilities"]),
                "e_t": e_t,
                "e_cell": e_cell,
                "i_t": i_t,
                "i_cell": i_cell,
            },
            "",
        )
        axes[1].yaxis.tick_right()
        axes[1].set_xlabel("")
        axes[1].tick_params(axis="x", bottom=False, labelbottom=False)
    for axis, key, count, color, label in (
        ()
        if compact
        else (
            (
                axes[1],
                "spikes_i",
                stream["spikes_i"].shape[1],
                theme.DEEP_RED,
                "I neuron",
            ),
            (
                axes[2],
                "spikes_e",
                stream["spikes_e"].shape[1],
                theme.INK_BLACK,
                "E neuron",
            ),
        )
    ):
        (times, neurons) = np.nonzero(stream[key])
        axis.scatter(
            times * stream["dt_ms"],
            neurons,
            marker=".",
            s=2.5,
            linewidths=0.35,
            color=color,
            rasterized=True,
        )
        axis.set(ylim=(0, count), ylabel=label)
        axis.set_yticks((0, count))
        axis.tick_params(axis="x", bottom=False, labelbottom=False)
    evidence_axis = axes[-1]
    shares = stream["probabilities"]
    for index, (start, stop) in enumerate(
        zip(stream["boundaries"][:-1], stream["boundaries"][1:], strict=True)
    ):
        if compact:
            # Rank native counts to avoid ties introduced by softmax precision.
            counts = np.asarray(stream["spikes_out"])[start:stop].sum(axis=0)
            order = np.argsort(-counts.astype(float), kind="stable")
            runner_up = next(
                label for label in order if label != stream["labels"][index]
            )
            evidence_axis.plot(
                time_ms[start:stop],
                shares[start:stop, runner_up],
                color="0.2",
                lw=0.9,
                gid="stream-count-other",
            )
        else:
            evidence_axis.plot(
                time_ms[start:stop],
                shares[start:stop],
                color=theme.GREY_LIGHT,
                lw=0.45,
                gid="stream-count-other",
            )
        evidence_axis.plot(
            time_ms[start:stop],
            shares[start:stop, stream["labels"][index]],
            color=theme.DEEP_RED,
            lw=0.9 if compact else 1.2,
            gid="stream-count-true",
        )
    evidence_axis.set(xlabel="Time (ms)", ylabel="Softmax count share", ylim=(0, 1.02))
    evidence_axis.set_yticks((0, 0.5, 1), ("0", "0.5", "1"))
    from matplotlib.lines import Line2D

    evidence_axis.legend(
        handles=[
            Line2D([], [], color=theme.DEEP_RED, lw=1.2, label="True class"),
            Line2D([], [], color=theme.GREY_LIGHT, lw=1.2, label="Other classes"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7,
        borderaxespad=0,
    )
    if not compact:
        evidence_axis.axhline(0.5, color=theme.GREY_LIGHT, lw=0.4, ls="--")
    for axis in axes[1:]:
        axis.set_xlim(0, total_ms)
        axis.spines[["top", "right"]].set_visible(False)
        if not compact:
            for boundary in boundaries[1:-1]:
                axis.axvline(boundary, color=theme.GREY_MID, lw=0.45, ls=":")


def _draw_stream_accuracy(rows, map_axis, color_axis, *, cmap="Greys_r"):
    fig = map_axis.figure
    (durations, rates) = (rows["durations"], rows["rates"])
    grid_percent = 100 * np.asarray(rows["grid"])
    image = map_axis.imshow(
        grid_percent, origin="lower", aspect="auto", vmin=0, vmax=100, cmap=cmap
    )
    map_axis.set_xticks(range(len(durations)), [f"{v:g}" for v in durations])
    map_axis.set_yticks(range(len(rates)), [f"{v:g}" for v in rates])
    map_axis.set(xlabel="Duration (ms)", ylabel="Max. input rate (Hz)")
    for (rate_index, duration_index), value in np.ndenumerate(grid_percent):
        map_axis.text(
            duration_index,
            rate_index,
            f"{value:.0f}",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if image.to_rgba(value)[0] < 0.48 else theme.INK_BLACK,
        )
    colorbar = fig.colorbar(image, cax=color_axis, ticks=(0, 50, 100))
    colorbar.ax.set_title("%", fontsize=7, pad=5)


def plot_continuous_stream_compound(
    stream: dict[str, Any], rows: dict[str, Any], output_stem: Path
) -> None:
    """Render saved evidence on one 180 × 120 mm canvas, without image crops."""
    theme.apply()
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "savefig.bbox": None,
        }
    ):
        fig = plt.figure(figsize=(240 / 25.4, 145 / 25.4))
        left = fig.add_gridspec(
            4,
            1,
            left=0.09,
            right=0.61,
            bottom=0.105,
            top=0.94,
            height_ratios=(1.15, 2.2, 1.1, 2.0),
            hspace=0.25,
        )
        axes = [fig.add_subplot(left[i]) for i in range(4)]
        map_axis = fig.add_axes((0.755, 0.105, 0.18, 0.835))
        color_axis = fig.add_axes((0.95, 0.105, 0.01, 0.835))
        _draw_stream_example(stream, axes)
        _draw_stream_accuracy(rows, map_axis, color_axis)
        for axis, label in zip((*axes, map_axis), "ABCDE", strict=True):
            box = axis.get_position()
            fig.text(
                0.022 if axis in axes else 0.68,
                box.y1,
                label,
                fontsize=10,
                weight="bold",
                va="top",
            )
        save_figure(fig, output_stem)
        plt.close(fig)


def schematic_diagrams():
    """Lay out the documented model; these are illustrations, not execution evidence."""
    specifications = [
        {
            "name": "coba",
            "title": "COBA classifier",
            "nodes": [
                ("X", "Poisson spikes", "input", (-360, 0)),
                ("E", "Excitatory neurons", "population", (0, 0)),
                ("R", "Class readout", "population", (360, 0)),
            ],
            "edges": [("X", "E", "excitatory"), ("E", "R", "signal")],
        },
        {
            "name": "ping",
            "title": "PING classifier",
            "nodes": [
                ("X", "Poisson spikes", "input", (-360, 0)),
                ("E", "Excitatory neurons", "population", (0, 0)),
                ("I", "Inhibitory neurons", "population", (0, 300)),
                ("R", "Class readout", "population", (360, 0)),
            ],
            "edges": [
                ("X", "E", "excitatory"),
                ("E", "I", "excitatory"),
                ("I", "E", "inhibitory"),
                ("E", "R", "signal"),
            ],
        },
        {
            "name": "coupled",
            "title": "Reciprocal E/I circuit",
            "nodes": [
                ("X", "Poisson spikes", "input", (-360, 0)),
                ("E", "Excitatory neurons", "population", (0, 0)),
                ("I", "Inhibitory neurons", "population", (0, 300)),
            ],
            "edges": [
                ("X", "E", "excitatory"),
                ("E", "I", "excitatory"),
                ("I", "E", "inhibitory"),
            ],
        },
        {
            "name": "mean-field",
            "title": "Mean-field cross-coupling",
            "nodes": [
                ("E", "Excitatory rate", "population", (0, 0)),
                ("I", "Inhibitory rate", "population", (420, 0)),
            ],
            "edges": [("E", "I", "excitatory"), ("I", "E", "inhibitory")],
        },
    ]
    diagrams = {}
    ports = dict(
        upper_left=(0, 0.3),
        lower_left=(0, 0.7),
        upper_right=(1, 0.3),
        lower_right=(1, 0.7),
        top_left=(0.25, 0),
        top_right=(0.75, 0),
        bottom_left=(0.25, 1),
        bottom_right=(0.75, 1),
    )
    for spec in specifications:
        visual = viz.Diagram(
            name="exp180_" + spec["name"],
            title=spec["title"],
            nodes=tuple(
                viz.DiagramNode(identifier, identifier, detail, "", kind=kind)
                for (identifier, detail, kind, _) in spec["nodes"]
            ),
            edges=tuple(
                viz.DiagramEdge(
                    source,
                    target,
                    id=source + "_to_" + target,
                    role="signal" if role == "average" else role,
                )
                for (source, target, role) in spec["edges"]
            ),
            metadata=dict(
                view="illustrative documented model; no historical bundle reconstructed"
            ),
        )
        positions = {
            identifier: position for (identifier, _, _, position) in spec["nodes"]
        }
        routes = {}
        for source, target, role in spec["edges"]:
            label = (
                "$\\langle V-E_L\\rangle_t$"
                if role == "average"
                else f"$W_{{{target},{source}}}$"
            )
            if spec["name"] == "mean-field":
                route = (
                    dict(source_port="upper_right", target_port="upper_left")
                    if source == "E"
                    else dict(source_port="lower_left", target_port="lower_right")
                )
            elif (source, target) == ("E", "I"):
                route = dict(source_port="bottom_left", target_port="top_left")
            elif (source, target) == ("I", "E"):
                route = dict(source_port="top_right", target_port="bottom_right")
            elif source == "J":
                route = dict(source_port="top", target_port="bottom")
            elif positions[source][0] == positions[target][0]:
                route = dict(source_port="bottom", target_port="top")
            elif positions[source][0] > positions[target][0]:
                route = dict(source_port="left", target_port="right")
            else:
                route = dict(source_port="right", target_port="left")
            routes[source + "_to_" + target] = viz.EdgeLayout(
                label=viz.DiagramLabel(label), **route
            )
        layout = viz.DiagramLayout(
            nodes={
                identifier: viz.NodeLayout(
                    position=position,
                    label=f"${identifier}$",
                    min_size=(240, 160),
                    ports=ports,
                )
                for (identifier, position) in positions.items()
            },
            edges=routes,
            defaults=viz.LayoutDefaults(
                node=viz.NodeLayout(content_align="center", padding=16), gap=30
            ),
        )
        with matplotlib.rc_context({"savefig.bbox": None}):
            diagrams[spec["name"]] = viz.resolve_diagram(
                visual, layout=layout, theme=viz.DiagramTheme(secondary_size=13)
            )
    return diagrams


def _label_panel(axis, label, *, y=1.04):
    return theme.label_panel(axis, label, x=-0.08, y=y)


def build_onset_super_compound(
    grid, results, hopf, sweep, mf, meas, out_path, cfg, *, axes=None
):
    """Combine the exp054 coupling map with its retained onset comparison."""
    previous_paper_mode = theme.PAPER_MODE
    theme.set_paper_mode(True)
    theme.apply()
    plt.rcParams["savefig.bbox"] = "standard"
    standalone = axes is None
    if standalone:
        fig = plt.figure(figsize=(240 / 25.4, 160 / 25.4), dpi=150)
        gs = GridSpec(
            3,
            3,
            figure=fig,
            height_ratios=[1.25, 0.92, 1.05],
            hspace=0.65,
            wspace=0.6,
            top=0.95,
            bottom=0.06,
            left=0.07,
            right=0.9,
        )
    else:
        fig = axes[0].figure

    def subplot(row, column):
        return (
            fig.add_subplot(gs[row, column]) if standalone else axes[row * 3 + column]
        )

    _draw_onset_maps_and_rasters(subplot, grid, cfg, standalone)
    eigen_axis = subplot(2, 0)
    drives = np.array([row["I_ext"] for row in results])
    eigen_real = np.array([[value[0] for value in row["eigs"]] for row in results])
    eigen_imag = np.array([[value[1] for value in row["eigs"]] for row in results])
    scatter = None
    for index in range(eigen_real.shape[1]):
        scatter = eigen_axis.scatter(
            eigen_real[:, index],
            eigen_imag[:, index],
            c=drives,
            cmap="magma",
            s=4,
            linewidths=0,
        )
    if hopf:
        omega = hopf["omega_star"]
        eigen_axis.scatter(
            [0, 0],
            [omega, -omega],
            facecolors="none",
            edgecolors=theme.ELECTRIC_CYAN,
            s=60,
            lw=1.4,
            zorder=5,
        )
    assert scatter is not None
    compact_colorbar = fig.get_gid() == "two-grid"
    feature_center = float(eigen_real.min() + eigen_real.max()) / 2
    colorbar_left = (feature_center + 0.72) / 1.67 - 0.14
    color_bounds = (
        (colorbar_left, 0.94, 0.28, 0.035)
        if compact_colorbar
        else (0.27, 0.82, 0.43, 0.04)
        if standalone
        else (1.04, 0, 0.045, 1)
    )
    color_axis = eigen_axis.inset_axes(
        color_bounds, gid="hopf-drive-colorbar" if compact_colorbar else None
    )
    colorbar = eigen_axis.figure.colorbar(
        scatter,
        cax=color_axis,
        orientation="horizontal" if standalone or compact_colorbar else "vertical",
        ticks=(0, 2, 4),
    )
    colorbar.set_label("$I_\\text{ext}$ (nA)", fontsize=theme.SIZE_TICK, labelpad=2)
    colorbar.ax.tick_params(labelsize=theme.SIZE_TICK)
    if standalone or compact_colorbar:
        colorbar.ax.xaxis.set_label_position("top")
    eigen_axis.set_xlabel("Re$(\\lambda)$ (ms$^{-1}$)", fontsize=theme.SIZE_LABEL)
    eigen_axis.set_ylabel("Im$(\\lambda)$ (ms$^{-1}$)", fontsize=theme.SIZE_LABEL)
    eigen_axis.set_title(
        "Hopf crossing", loc="left", fontsize=theme.SIZE_LABEL, fontweight="semibold"
    )
    if standalone:
        _label_panel(eigen_axis, "G")
    theme.despine(eigen_axis)
    amplitude_axis = subplot(2, 1)
    inset = amplitude_axis.get_gid() == "amplitude-inset"
    scale = 1000 if inset else 1  # Convert inverse milliseconds to Hz in the inset.
    amplitude_axis.plot(
        [row["I_ext"] for row in sweep["up"]],
        [scale * row["amp"] for row in sweep["up"]],
        "o-",
        color=theme.INK_BLACK,
        lw=1.2,
        ms=4,
        label="drive ↑",
    )
    amplitude_axis.plot(
        [row["I_ext"] for row in sweep["down"]],
        [scale * row["amp"] for row in sweep["down"]],
        "s--",
        color=theme.DEEP_RED,
        lw=1.0,
        ms=4,
        markerfacecolor="none",
        label="drive ↓",
    )
    if standalone:
        amplitude_axis.axvline(hopf["I_ext_star"], color=theme.AMBER, lw=0.6, ls=":")
    if inset:
        # Both curves retain every sample. Stagger symbols where the sweeps coincide.
        amplitude_axis.lines[0].set_markevery((0, 4))
        amplitude_axis.lines[1].set_markevery((2, 4))
        amplitude_axis.set(xticks=[0.5, 0.8, 1.1], yticks=[0, 4, 8])
        amplitude_axis.set_xlabel("Drive (nA)", labelpad=0)
        amplitude_axis.set_ylabel("E amp. (Hz)", labelpad=0)
    else:
        amplitude_axis.set_xlabel("$I_\\text{ext}$ (nA)", fontsize=theme.SIZE_LABEL)
        amplitude_axis.set_ylabel("E amplitude (ms$^{-1}$)", fontsize=theme.SIZE_LABEL)
        amplitude_axis.set_title(
            "Mean-field amplitude",
            loc="left",
            fontsize=theme.SIZE_LABEL,
            fontweight="semibold",
        )
        amplitude_axis.legend(
            fontsize=theme.SIZE_LEGEND, frameon=False, loc="lower right"
        )
    if standalone:
        _label_panel(amplitude_axis, "H")
    theme.despine(amplitude_axis)
    frequency_axis = subplot(2, 2)
    decay = [row["tau_gaba_ms"] for row in mf if row["f_star_Hz"] is not None]
    frequency = [row["f_star_Hz"] for row in mf if row["f_star_Hz"] is not None]
    frequency_axis.plot(
        decay, frequency, "o-", color=theme.INK_BLACK, lw=1.4, label="mean-field"
    )
    if meas:
        measured_decay = sorted(meas)
        frequency_axis.plot(
            measured_decay,
            [meas[value] for value in measured_decay],
            "s--",
            color=theme.INK_BLACK if not standalone else theme.DEEP_RED,
            lw=1.3,
            label="Spiking simulation",
        )
    frequency_axis.set_xlabel("$\\tau_\\text{GABA}$ (ms)", fontsize=theme.SIZE_LABEL)
    frequency_axis.set_ylabel("Frequency (Hz)", fontsize=theme.SIZE_LABEL)
    frequency_axis.set_title(
        "Frequency comparison",
        loc="left",
        fontsize=theme.SIZE_LABEL,
        fontweight="semibold",
    )
    frequency_axis.legend(fontsize=theme.SIZE_LEGEND, frameon=False, loc="upper right")
    if standalone:
        _label_panel(frequency_axis, "I")
    theme.despine(frequency_axis)
    if standalone:
        save_figure(fig, out_path, formats=("svg", "pdf"))
        plt.close(fig)
    theme.set_paper_mode(previous_paper_mode)
    theme.apply()


def _adapt_exp117_figure2(
    coordinates: dict,
) -> tuple[list[dict], dict, dict, list[dict]]:
    """Map exp117 analysis fields to exp110's established Figure 2 contract."""
    rows = coordinates.get("rows")
    hopf_source = coordinates.get("hopf")
    criticality = coordinates.get("criticality")
    frequency_rows = coordinates.get("frequency_vs_tau_GABA")
    if (
        not isinstance(rows, list)
        or not rows
        or (not isinstance(hopf_source, dict))
        or (not isinstance(criticality, dict))
        or (not isinstance(frequency_rows, list))
    ):
        raise PingstoreError("incomplete exp117 Figure 2 coordinates")
    results = []
    for row in rows:
        drive = row.get("I_ext_nA")
        eigenvalues = row.get("eigenvalues_per_ms")
        if (
            not np.isfinite(drive)
            or not isinstance(eigenvalues, list)
            or len(eigenvalues) != 4
            or any(
                not isinstance(value, list)
                or len(value) != 2
                or (not np.isfinite(value).all())
                for value in eigenvalues
            )
        ):
            raise PingstoreError("invalid exp117 eigenvalue coordinates")
        results.append({"I_ext": float(drive), "eigs": eigenvalues})
    hopf = {
        "I_ext_star": hopf_source.get("I_ext_star_nA"),
        "omega_star": hopf_source.get("omega_Hopf_rad_per_ms"),
    }
    if not all(np.isfinite(value) for value in hopf.values()):
        raise PingstoreError("invalid exp117 Hopf coordinates")
    relative_drive = criticality.get("relative_drive_nA")
    amplitude_up = criticality.get("amplitude_up_Hz")
    amplitude_down = criticality.get("amplitude_down_Hz")
    if (
        not all(
            isinstance(values, list)
            for values in (relative_drive, amplitude_up, amplitude_down)
        )
        or len(relative_drive) == 0
        or len({len(relative_drive), len(amplitude_up), len(amplitude_down)}) != 1
        or (
            not all(
                np.isfinite(value)
                for values in (relative_drive, amplitude_up, amplitude_down)
                for value in values
            )
        )
    ):
        raise PingstoreError("invalid exp117 criticality coordinates")
    absolute_drive = [hopf["I_ext_star"] + value for value in relative_drive]
    sweep = {
        "up": [
            {"I_ext": drive, "amp": amplitude / 1000}
            for (drive, amplitude) in zip(absolute_drive, amplitude_up, strict=True)
        ],
        "down": [
            {"I_ext": drive, "amp": amplitude / 1000}
            for (drive, amplitude) in zip(absolute_drive, amplitude_down, strict=True)
        ],
    }
    frequency_by_tau = {}
    for row in frequency_rows:
        tau = row.get("tau_GABA_ms")
        frequency = row.get("f_Hopf_Hz")
        if (
            not np.isfinite(tau)
            or not np.isfinite(frequency)
            or tau in frequency_by_tau
        ):
            raise PingstoreError("invalid exp117 frequency coordinates")
        frequency_by_tau[float(tau)] = float(frequency)
    if set(frequency_by_tau) != set(SHARED_TAU_GRID_MS):
        raise PingstoreError("exp180 requires the exact shared inhibitory-decay grid")
    mean_field = [
        {"tau_gaba_ms": tau, "f_star_Hz": frequency_by_tau[tau]}
        for tau in SHARED_TAU_GRID_MS
    ]
    return (results, hopf, sweep, mean_field)


def _spiking_frequency_medians(
    document: dict, tau_grid: list[float]
) -> dict[float, float]:
    if document.get("schema") != "exp041.analysis/v1":
        raise PingstoreError("unsupported exp041 frequency analysis")
    rows = document.get("results", [])
    expected = {(tau, seed) for tau in tau_grid for seed in (42, 43, 44)}
    observed = [(row.get("tau_gaba_ms"), row.get("seed")) for row in rows]
    if len(observed) != len(expected) or set(observed) != expected:
        raise PingstoreError("exp180 requires all 18 exp041 frequency rows")
    if any(
        not np.isfinite(row.get("f_gamma_hz", np.nan)) or row["f_gamma_hz"] <= 0
        for row in rows
    ):
        raise PingstoreError("invalid exp041 frequencies")
    return {
        tau: float(
            np.median([row["f_gamma_hz"] for row in rows if row["tau_gaba_ms"] == tau])
        )
        for tau in tau_grid
    }


def build_cycle_participation_compound(
    rates: dict, cycles: dict, output_stem: Path
) -> None:
    """Redraw saved measurements as two equal-width panels above six distributions."""
    if (
        rates.get("schema") != "exp041.analysis/v1"
        or cycles.get("schema") != "exp046.analysis/v2"
        or len(cycles.get("per_tau_equal_network", {})) != 6
    ):
        raise PingstoreError("unsupported cycle-participation analysis summaries")
    previous_paper_mode = theme.PAPER_MODE
    theme.set_paper_mode(True)
    theme.apply()
    fig = plt.figure(figsize=(180 / 25.4, 3.8))
    try:
        rows = fig.add_gridspec(2, 1, height_ratios=(1.5, 1), hspace=0.68)
        top = rows[0].subgridspec(1, 2, wspace=0.36)
        bottom = rows[1].subgridspec(1, 6, wspace=0.22)
        top_axes = [fig.add_subplot(top[0, i]) for i in range(2)]
        bottom_axes = [fig.add_subplot(bottom[0, 0])]
        bottom_axes.extend(
            fig.add_subplot(bottom[0, i], sharey=bottom_axes[0]) for i in range(1, 6)
        )
        plot_quantitative_law(
            rates["aggregate"], rates["fit"], output_stem, axes=top_axes
        )
        for axis in top_axes:
            axis.set_xlabel(
                "Spectral $f_\\mathrm{peak}$ (Hz)", fontsize=theme.SIZE_LABEL
            )
        rate_labels = sorted(
            (text for text in top_axes[0].texts if text.get_text().endswith(" ms")),
            key=lambda text: text.xy[0],
        )
        for index, text in enumerate(rate_labels):
            text.set_ha("right" if index % 2 else "left")
            text.set_position((-5, 3) if index % 2 else (5, -3))
        plot_equal_network_distribution(
            cycles["per_tau_equal_network"],
            output_stem,
            axes=bottom_axes,
            panel_labels="CDEFGH",
        )
        for ax in bottom_axes:
            ax.tick_params(axis="y", labelleft=ax is bottom_axes[0])
        bottom_axes[0].set_ylabel(
            "Equal-network\nmean fraction", fontsize=theme.SIZE_LABEL, color="black"
        )
        fig.text(
            0.54,
            0.045,
            "Spikes per neuron–cycle",
            ha="center",
            fontsize=theme.SIZE_LABEL,
            color="black",
        )
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.14, top=0.94)
        save_figure(fig, output_stem, formats=("svg", "pdf"))
    finally:
        plt.close(fig)
        theme.set_paper_mode(previous_paper_mode)
        theme.apply()


def plot_quantitative_law(
    rows: list[dict], fit: dict, out_path: Path, *, axes=None
) -> None:
    """Seed-mean E rate and accuracy versus gamma frequency, with the saved affine fit."""
    theme.apply()
    standalone = axes is None
    if standalone:
        (fig, axes) = plt.subplots(
            2,
            1,
            figsize=(6.5, 4.2),
            sharex=True,
            gridspec_kw={"hspace": 0.12, "height_ratios": [1.6, 1.0]},
        )
    (ax_rate, ax_acc) = axes
    fig = ax_rate.figure
    f_gammas: list[float] = []
    for row in rows:
        tau = row["tau_gaba_ms"]
        (fg_mu, fg_se) = (row["f_gamma_hz"]["mean"], row["f_gamma_hz"]["sem"])
        (er_mu, er_se) = (row["e_rate_hz"]["mean"], row["e_rate_hz"]["sem"])
        (ac_mu, ac_se) = (row["acc"]["mean"], row["acc"]["sem"])
        f_gammas.append(fg_mu)
        ax_rate.errorbar(
            fg_mu,
            er_mu,
            xerr=fg_se,
            yerr=er_se,
            fmt="o",
            markersize=6 if standalone else 3,
            color=theme.INK_BLACK,
            capsize=3 if standalone else 2,
            label=f"τ_GABA = {tau:g} ms"
            if standalone and tau == TAU_GABA_REFERENCE_MS
            else None,
        )
        ax_rate.annotate(
            f" {tau:g} ms",
            (fg_mu, er_mu),
            fontsize=theme.SIZE_ANNOTATION,
            color=theme.MUTED,
            xytext=(9 if standalone else 4, -3),
            textcoords="offset points",
            va="center",
        )
        ax_acc.errorbar(
            fg_mu,
            ac_mu,
            xerr=fg_se,
            yerr=ac_se,
            fmt="o",
            markersize=6 if standalone else 3,
            color=theme.INK_BLACK,
            capsize=3 if standalone else 2,
        )
    fg_arr = np.array(f_gammas)
    (p_fit, a_fit, r2) = (fit["p_affine"], fit["a_affine"], fit["r2_affine"])
    if p_fit is not None:
        xs = np.linspace(0, fg_arr.max() * 1.1, 200)
        ax_rate.plot(
            xs,
            p_fit * xs + a_fit,
            color=theme.DEEP_RED,
            lw=1.2,
            ls="--",
            label="$r_E = a + p · f_γ$"
            + ("  " if standalone else "\n")
            + f"(a = {a_fit:.2f} Hz, p = {p_fit:.3f},"
            + (" " if standalone else "\n")
            + f"R² = {r2:.3f})",
        )
    ax_rate.set_ylabel("Hidden E rate (Hz)", fontsize=theme.SIZE_LABEL)
    ax_acc.set_ylabel("Test accuracy (%)", fontsize=theme.SIZE_LABEL)
    if standalone:
        ax_acc.set_xlabel(
            "Measured $f_γ$ (Hz) — peak of trained-network population PSD",
            fontsize=theme.SIZE_LABEL,
        )
    else:
        for ax in axes:
            ax.set_xlabel("Measured $f_γ$ (Hz)", fontsize=theme.SIZE_LABEL)
    ax_acc.set_ylim(0, 100)
    ax_acc.axhline(10.0, color=theme.GREY_MID, lw=0.5, ls=":", alpha=0.6)
    for ax in (ax_rate, ax_acc):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=theme.SIZE_TICK)
    if not standalone:
        ax_rate.margins(x=0.15, y=0.35)
        ax_acc.set_xlim(ax_rate.get_xlim())
    if not standalone:
        ax_rate.set_ylim(bottom=0)
        for line in ax_rate.lines:
            if line.get_label().startswith("$r_E"):
                line.set_label("Affine fit")
    ax_rate.legend(fontsize=theme.SIZE_LEGEND, frameon=False, loc="upper left")
    theme.label_panels((ax_rate, ax_acc))
    if standalone:
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path)
        plt.close(fig)


def plot_equal_network_distribution(
    per_tau: dict, out_path: Path, *, axes=None, panel_labels=None
) -> None:
    """Plot equal-network means in one monochrome row."""
    theme.apply()
    taus_sorted = sorted(float(k.removeprefix("tau_")) for k in per_tau)
    standalone = axes is None
    if standalone:
        (fig, grid) = plt.subplots(
            1,
            len(taus_sorted),
            figsize=(6.9, 2.15),
            sharey=True,
            squeeze=False,
            layout="constrained",
        )
        axes = grid.ravel()
    axes = list(axes)
    labels_for_panels = (
        list(panel_labels)
        if panel_labels is not None
        else [chr(ord("A") + i) for i in range(len(taus_sorted))]
    )
    if len(axes) != len(taus_sorted) or len(labels_for_panels) != len(taus_sorted):
        raise ValueError("one axis and panel label are required per decay condition")
    fig = axes[0].figure
    labels = ["0", "1", "2", "≥3"]
    keys = ("frac_zero", "frac_one", "frac_two", "frac_three_plus")
    for i, tau in enumerate(taus_sorted):
        ax = axes[i]
        means = [per_tau[f"tau_{tau:g}"][key] for key in keys]
        ax.bar(labels, means, color="black", edgecolor="black", lw=0.5)
        ax.set_title(
            "$\\tau_{\\mathrm{GABA}}$\n" + f"{tau:g} ms",
            fontsize=theme.SIZE_TITLE,
            color="black",
            loc="center",
            pad=8,
        )
        ax.text(
            0.03,
            0.97,
            labels_for_panels[i],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=theme.SIZE_PANEL,
            fontweight="bold",
            color="black",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_color("black")
        ax.tick_params(colors="black", labelsize=theme.SIZE_LABEL)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.grid(False)
    if standalone:
        fig.supxlabel(
            "Spikes per neuron–cycle", fontsize=theme.SIZE_LABEL, color="black"
        )
        fig.supylabel(
            "Equal-network\nmean fraction", fontsize=theme.SIZE_LABEL, color="black"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path)
        plt.close(fig)


def turnon_map_panels(grid):
    """The three scalar-map specs (E rate, I rate edge-clipped, contrast) for the
    turn-on grid: (values 2-D array, title, colour vmax, cell-label fmt, mark A/B/C).
    Single source of truth so exp054 Fig 1 and the onset super-compound agree."""
    e = np.array([[c["rate_hz"] for c in row] for row in grid])
    i = np.array([[c["rate_i_hz"] for c in row] for row in grid])
    ct = np.array([[c["contrast"] for c in row] for row in grid])
    i_fin = i[np.isfinite(i)]
    i_cap = float(np.nanpercentile(i_fin, 92)) if i_fin.size else None
    e_max = float(np.nanmax(e)) if np.isfinite(e).any() else 1.0
    return [
        (e, "Firing rate (Hz; E)", e_max, "{:.0f}", False),
        (i, "Firing rate (Hz; edge clipped; I)", i_cap, "{:.0f}", False),
        (ct, "lobe–trough contrast", 1.0, "{:.2f}", True),
    ]


def draw_turnon_map(
    ax,
    vals,
    *,
    title,
    vmax_color,
    fmt,
    mark=False,
    show_y=True,
    mark_labels=None,
    cell_fontsize=4.5,
    cfg,
):
    """Draw one W_EI × W_IE scalar heatmap into ax (per-cell value labels + optional
    sample-point markers). Shared by exp054 Figure 1 and the onset super-compound —
    restyle here and both figures update. mark_labels overrides the circle letters
    (the super-compound relabels them D/E/F to match its raster panel letters).
    cell_fontsize scales the per-cell value labels down for the small super-compound
    panels, where the default (tuned for Figure 1's wider maps) would overlap."""
    ax.imshow(
        vals, origin="lower", aspect="equal", cmap="Greys", vmin=0.0, vmax=vmax_color
    )
    xt = range(0, len(cfg["wei_mean"]), 2)
    ax.set_xticks(list(xt))
    ax.set_xticklabels(
        [f"{cfg['wei_mean'][t]:.1f}" for t in xt], fontsize=theme.SIZE_TICK - 1
    )
    if show_y:
        yt = range(0, len(cfg["wie_mean"]), 2)
        ax.set_yticks(list(yt))
        ax.set_yticklabels(
            [f"{cfg['wie_mean'][t]:.1f}" for t in yt], fontsize=theme.SIZE_TICK - 1
        )
        ax.set_ylabel("W_IE mean (μS)", fontsize=theme.SIZE_LABEL)
    else:
        ax.set_yticks([])
    ax.set_xlabel("W_EI mean (μS)", fontsize=theme.SIZE_LABEL)
    ax.set_title(
        title, loc="center", fontsize=theme.SIZE_LABEL - 1, fontweight="semibold"
    )
    for iy in range(vals.shape[0]):
        for ix in range(vals.shape[1]):
            v = vals[iy, ix]
            if np.isfinite(v):
                frac = v / vmax_color if vmax_color else 0.0
                ax.text(
                    ix,
                    iy,
                    fmt.format(v),
                    ha="center",
                    va="center",
                    fontsize=cell_fontsize,
                    color="white" if frac > 0.55 else theme.INK_BLACK,
                )
    if mark:
        labels = (
            mark_labels
            if mark_labels is not None
            else [p[0] for p in turnon_points(cfg)]
        )
        for (_, wei_i, wie_i), disp in zip(turnon_points(cfg), labels, strict=True):
            ax.text(
                wei_i,
                wie_i,
                disp,
                ha="center",
                va="center",
                zorder=6,
                fontsize=theme.SIZE_TICK,
                fontweight="bold",
                color=theme.INK_BLACK,
                clip_on=False,
                bbox={
                    "boxstyle": "circle,pad=0.3",
                    "facecolor": "white",
                    "edgecolor": theme.INK_BLACK,
                    "linewidth": 1.2,
                },
            )


def draw_turnon_raster(ax, cell, *, label, wei_i, wie_i, show_label=True, cfg):
    """Draw one representative sample-point raster into ax (E black below, I red
    above). Shared by exp054 Figure 1 and the onset super-compound. show_label=False
    drops the leading letter from the title (the super-compound identifies each
    raster by its prominent panel letter instead)."""
    e_ = cell["e"]
    n_e = e_.shape[1]
    T = e_.shape[0]
    t_ms = np.arange(T) * cfg["dt_ms"]
    (e_idx, e_t) = np.where(e_.T)
    ax.scatter(t_ms[e_t], e_idx, s=0.5, c=theme.INK_BLACK, marker=".", linewidths=0.35)
    total = n_e
    if cell["i"] is not None:
        ii = cell["i"]
        n_i = ii.shape[1]
        (i_idx, i_t) = np.where(ii.T)
        ax.scatter(
            t_ms[i_t], n_e + i_idx, s=0.5, c=theme.DEEP_RED, marker=".", linewidths=0.35
        )
        ax.axhline(n_e, color=theme.GREY_MID, lw=0.5, alpha=0.6)
        total = n_e + n_i
    ax.set_ylim(0, total)
    ax.set_xlim(0, cfg["display_window_ms"])
    ax.set_yticks([])
    prefix = f"{label}   " if show_label else ""
    ax.set_title(
        f"{prefix}W_EI={cfg['wei_mean'][wei_i]:.1f}, W_IE={cfg['wie_mean'][wie_i]:.1f}   contrast={cell['contrast']:.2f}",
        loc="left",
        fontsize=theme.SIZE_TICK - 1,
    )
    ax.set_xlabel("Time (ms)", fontsize=theme.SIZE_LABEL)
    theme.despine(ax)


def plot_inhibitory_pool_summary(numbers, out_path, *, axes=None):
    """Redraw exp173 Figure 2 from its saved counts and accuracy summaries."""
    standalone = axes is None
    if standalone:
        theme.apply()
    cfg, rows = numbers["configuration"], numbers["rates"]
    sizes = cfg["pool_sizes"]
    if standalone:
        fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 3.0), sharex=True)
    else:
        fig = axes[0].figure
    population_rates = {
        population: [
            row[population]["total_spikes"]
            / (
                row[population]["images"]
                * row[population]["draws"]
                * cfg["duration_ms"]
                / 1000
            )
            for row in rows
        ]
        for population in ("E", "I")
    }
    population_rates["E+I"] = [
        e + i for e, i in zip(population_rates["E"], population_rates["I"], strict=True)
    ]
    for label, colour in (
        ("E", theme.INK_BLACK),
        ("I", theme.DEEP_RED),
        ("E+I", theme.GREY_MID),
    ):
        axes[0].plot(
            sizes, population_rates[label], "o-", color=colour, ms=3, label=label
        )
    axes[0].set(
        ylabel="Population spike rate\n(spikes/s)", ylim=(0, None), title="Firing rates"
    )
    axes[0].legend(frameon=False, loc="upper left", fontsize=theme.SIZE_LEGEND)
    accuracy = [row["test_accuracy"]["percent"] for row in rows]
    axes[1].plot(sizes, accuracy, "o-", color=theme.INK_BLACK, ms=3)
    axes[1].set(ylabel="Test accuracy (%)", ylim=(0, 100), title="Accuracy")
    for index, (size, percent) in enumerate(zip(sizes, accuracy, strict=True)):
        axes[1].annotate(
            f"{percent:g}%",
            (size, percent),
            xytext=(0, -16 if index % 2 else 6),
            textcoords="offset points",
            ha="left" if index == 0 else "center",
            fontsize=theme.SIZE_ANNOTATION,
        )
    for key, label, colour in (
        ("ei_multiplier", "E→I", theme.INK_BLACK),
        ("ie_multiplier", "I→E", theme.DEEP_RED),
    ):
        axes[2].plot(
            sizes, [row[key] for row in rows], "o-", color=colour, ms=3, label=label
        )
    gains = sorted(
        {row[key] for row in rows for key in ("ei_multiplier", "ie_multiplier")}
    )
    axes[2].set(
        ylabel="Weight multiplier (×)",
        ylim=(0.75, max(gains) * 1.25),
        title="Connectivity gains",
    )
    axes[2].set_yscale("log", base=2)
    axes[2].set_yticks(gains, [f"{value:g}" for value in gains])
    axes[2].legend(frameon=False, loc="upper right", fontsize=theme.SIZE_LEGEND)
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set(xlabel="I-pool size (neurons)")
        axis.set_xticks(sizes, [str(size) for size in sizes])
        axis.tick_params(axis="x", labelsize=theme.SIZE_TICK - 1)
        theme.despine(axis)
    if standalone:
        theme.label_panels(axes)
        fig.tight_layout(w_pad=1.5)
        save_figure(fig, out_path)
        plt.close(fig)


def plot_decision_budget(data, out_path, *, axes=None, show_threshold_values=False):
    """Redraw exp174 Figure 1 from saved temporal accuracy and E-spike curves."""
    standalone = axes is None
    if standalone:
        theme.apply()
    numbers, curves = data["numbers"], data["curves"]
    if standalone:
        fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 3.1))
    else:
        fig = axes[0].figure
    budget, temporal, efficiency = axes
    for row, colour, marker in zip(
        numbers["conditions"],
        tuple(MODEL_COLORS[kind] for kind in ("coba", "ping", "artificial")),
        tuple(MODEL_MARKERS[kind] for kind in ("coba", "ping", "artificial")),
        strict=True,
    ):
        kind, label = row["kind"], row["label"]
        times = curves["time_ms"]
        accuracy = 100 * curves[kind + "_accuracy"]
        spikes = curves[kind + "_e_spikes"]
        if show_threshold_values:
            label = {
                "coba": "Loop off",
                "ping": "Loop on",
                "artificial": "Artificial I",
            }[kind]
        temporal.plot(times, accuracy, color=colour, label=label, lw=1.2)
        efficiency.plot(spikes, accuracy, color=colour, label=label, lw=1.2)
        if row["latency_ms"] is None:
            budget.plot(
                [],
                [],
                marker=marker,
                color=colour,
                linestyle="none",
                label=label + ": 80% unreached",
            )
            continue
        time, count = row["latency_ms"], row["e_spikes_at_threshold"]
        budget.scatter(count, time, color=colour, marker=marker, s=28, zorder=4)
        budget.annotate(
            label,
            (count, time),
            xytext=(5, 6),
            textcoords="offset points",
            color=colour,
            fontsize=theme.SIZE_ANNOTATION,
        )
        index = int(round(time / numbers["configuration"]["dt_ms"])) - 1
        temporal.scatter(
            time, accuracy[index], color=colour, marker=marker, s=20, zorder=5
        )
        efficiency.scatter(
            count, accuracy[index], color=colour, marker=marker, s=20, zorder=5
        )
        if show_threshold_values:
            # Separate the nearly coincident thresholds with colour-matched leaders.
            latency_xy, spikes_xy = {
                "coba": ((0.09, 0.94), (0.68, 0.64)),
                "ping": ((0.32, 0.62), (0.24, 0.16)),
                "artificial": ((0.19, 0.48), (0.47, 0.39)),
            }[kind]
            for axis, x, value, position in (
                (temporal, time, f"{time:g} ms", latency_xy),
                (efficiency, count, f"{count:,.0f}", spikes_xy),
            ):
                axis.annotate(
                    value,
                    (x, accuracy[index]),
                    xytext=position,
                    textcoords="axes fraction",
                    ha="center",
                    va="center",
                    color=colour,
                    gid="decision-value",
                    zorder=6,
                    arrowprops=dict(arrowstyle="-", color=colour, lw=0.6),
                )
    reached = [row for row in numbers["conditions"] if row["latency_ms"] is not None]
    budget.set(
        xlabel="Mean cumulative E spikes\nper image",
        ylabel="Latency to sustained\n80% accuracy (ms)",
        title="Spike budget and latency",
        xlim=(
            0,
            max((row["e_spikes_at_threshold"] for row in reached), default=1) * 1.6,
        ),
        ylim=(0, max((row["latency_ms"] for row in reached), default=200) * 1.2),
    )
    for axis in (temporal, efficiency):
        axis.axhline(
            80,
            color=theme.GREY_LIGHT,
            ls="--",
            lw=0.5,
            alpha=0.55,
            gid="decision-threshold",
        )
        axis.set(ylim=(0, 102), ylabel="Test accuracy (%)")
    temporal.set(
        xlabel="Elapsed stimulus time (ms)",
        xlim=(0, numbers["configuration"]["duration_ms"]),
        title="Accuracy over time",
    )
    efficiency.set(
        xlabel="Mean cumulative E spikes\nper image",
        xlim=(0, None),
        title="Accuracy per E spike budget",
    )
    if show_threshold_values:
        temporal.legend(
            loc="lower left",
            bbox_to_anchor=(0.085, 0.035),
            frameon=False,
            handlelength=1,
            handletextpad=0.4,
            labelspacing=0.3,
            borderpad=0,
        ).set_gid("decision-legend")
    else:
        temporal.legend(loc="lower right", frameon=False, fontsize=theme.SIZE_LEGEND)
    if len(reached) != len(numbers["conditions"]):
        budget.legend(frameon=False, fontsize=theme.SIZE_LEGEND)
    for axis in axes:
        theme.despine(axis)
    if standalone:
        theme.label_panels(axes)
        fig.tight_layout(w_pad=1.5)
        save_figure(fig, out_path)
        plt.close(fig)


def plot_decision_pool_compound(budget, pool, out_path):
    """Decision-budget panels A–C above inhibitory-pool panels D–F."""
    theme.apply()
    fig, axes = plt.subplots(
        2, 3, figsize=(240 / 25.4, 140 / 25.4), layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.07, h_pad=0.10, hspace=0.15, wspace=0.10)
    plot_decision_budget(budget, out_path, axes=axes[0])
    plot_inhibitory_pool_summary(pool, out_path, axes=axes[1])
    theme.label_panels(axes.flat)
    save_figure(fig, out_path)
    plt.close(fig)


def cycle_fraction_matrix(cycles):
    """Return the six saved equal-network distributions without reweighting."""
    distributions = cycles["per_tau_equal_network"]
    taus = sorted(float(key.removeprefix("tau_")) for key in distributions)
    keys = ("frac_zero", "frac_one", "frac_two", "frac_three_plus")
    matrix = np.asarray(
        [[distributions[f"tau_{tau:g}"][key] for key in keys] for tau in taus]
    )
    if (
        len(taus) != 6
        or not np.isfinite(matrix).all()
        or np.any(matrix < 0)
        or not np.allclose(matrix.sum(axis=1), 1, atol=1e-12)
    ):
        raise PingstoreError("Invalid equal-network cycle fractions")
    return taus, matrix


def plot_timescale_participation_cost(data, cycles, out_path, *, axes=None):
    """Compact participation and contrast, a cycle-count heatmap, and the saved cost frontier."""
    theme.apply()
    dynamics, target = data["dynamics"], data["target"]
    standalone = axes is None
    if standalone:
        fig = plt.figure(figsize=(220 / 25.4, 110 / 25.4), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06)
        groups = fig.add_gridspec(1, 2, width_ratios=(1.4, 1.6), wspace=0.05)
        left = groups[0].subgridspec(
            2, 2, hspace=0.12, wspace=0.10, height_ratios=(1, 1.1)
        )
        metrics = [fig.add_subplot(left[0, col]) for col in range(2)]
    else:
        fig = axes[0].figure
        metrics = axes[:2]
    rows = dynamics["summaries"]
    taus = [row["axis_value"] for row in rows]
    for axis, key, title, ylabel, divisor in zip(
        metrics,
        (
            "participation_e_pct",
            "rhythmicity_contrast",
        ),
        ("Active E", "Contrast"),
        (
            "E participation (%)",
            "Rhythmicity",
        ),
        (1, 1),
        strict=True,
    ):
        axis.plot(
            taus,
            [row[key] / divisor for row in rows],
            "o-",
            color=theme.INK_BLACK,
            lw=1.2,
            ms=2.5,
        )
        if standalone or key != "participation_e_pct":
            axis.axvline(6.0, color=theme.FAINT, ls="--", lw=0.7)
        axis.set(
            xscale="log", xlabel="Inhibitory decay (ms)", ylabel=ylabel, title=title
        )
        axis.set_xticks([3, 6, 10, 30], ["3", "6", "10", "30"])
        axis.set_title(title, fontsize=theme.SIZE_LABEL - 1)
        axis.minorticks_off()
        if standalone:
            axis.set_box_aspect(1)
        if key == "participation_e_pct":
            axis.set_ylim(0, 30)
        elif key == "rhythmicity_contrast":
            axis.set_ylim(0, 1.05)
        theme.despine(axis)
    heatmap = fig.add_subplot(left[1, :]) if standalone else axes[2]
    cycle_taus, fractions = cycle_fraction_matrix(cycles)
    if standalone:
        heatmap.imshow(
            fractions,
            origin="lower",
            aspect="auto",
            cmap="Greys",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        heatmap.set_xticks(range(4), ["0", "1", "2", "≥3"])
        heatmap.set_yticks(range(len(cycle_taus)), [f"{tau:g}" for tau in cycle_taus])
        heatmap.set(
            xlabel="Spikes per E neuron–cycle",
            ylabel="Inhibitory decay (ms)",
            title="Equal-network mean fraction",
        )
        for (row, column), fraction in np.ndenumerate(fractions):
            heatmap.text(
                column,
                row,
                f"{fraction:.3f}",
                ha="center",
                va="center",
                color="white" if fraction > 0.55 else theme.INK_BLACK,
                fontsize=theme.SIZE_ANNOTATION,
            )
    else:
        for column, label, colour, marker in (
            (0, "0 spikes", theme.INK_BLACK, "o"),
            (1, "1 spike", theme.GREY_DARK, "s"),
            (2, "2 spikes", theme.GREY_MID, "^"),
            (3, "≥3 spikes", theme.GREY_LIGHT, "D"),
        ):
            heatmap.plot(
                cycle_taus,
                100 * fractions[:, column],
                color=colour,
                marker=marker,
                lw=1.4,
                ms=4,
                label=label,
            )
        heatmap.set(
            xscale="linear",
            xlim=(cycle_taus[0], cycle_taus[-1]),
            ylim=(0, 100),
            xlabel="Inhibitory decay (ms)",
            ylabel="Mean fraction (%)",
        )
        heatmap.set_xticks(
            [4.5, 9, 13.5, 18, 22.5, 27], ["4.5", "9", "13.5", "18", "22.5", "27"]
        )
        heatmap.set_xlim(cycle_taus[0], cycle_taus[-1])
        heatmap.set_yticks([0, 25, 50, 75, 100])
        box = heatmap.get_position()
        heatmap.set_position((box.x0, box.y0, box.width, box.height * 0.78))
        heatmap.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.03),
            ncol=4,
            frameon=False,
            borderpad=0.3,
            columnspacing=0.5,
            handlelength=0.8,
            handletextpad=0.3,
        )
        theme.despine(heatmap)
    if standalone:
        right = groups[1].subgridspec(1, 3, width_ratios=(1, 0.035, 0.035), wspace=0.05)
        tradeoff = fig.add_subplot(right[0, 0])
        frequency_axis = fig.add_subplot(right[0, 1])
        tau_axis = fig.add_subplot(right[0, 2])
    else:
        tradeoff = axes[3]
        frequency_axis = tradeoff.inset_axes(
            [0.61, 0.56, 0.025, 0.32], gid="frontier-colorbar"
        )
        tau_axis = tradeoff.inset_axes(
            [0.88, 0.56, 0.025, 0.32], gid="frontier-colorbar"
        )
    settings = target["frequency_by_setting"]
    frequencies = {row["tau_gaba_ms"]: row["mean_frequency_hz"] for row in settings}
    values = np.asarray(list(frequencies.values()))
    norm = Normalize(float(values.min()), float(values.max()))
    brand = plt.colormaps["pinglab_brand"]
    cmap = LinearSegmentedColormap.from_list(
        "decay_tradeoff_brand", brand(np.linspace(0.12, 1, 256))
    )
    if not standalone:
        cmap = LinearSegmentedColormap.from_list(
            "decay_tradeoff_greys", plt.colormaps["Greys"](np.linspace(0.25, 1, 256))
        )
    points = target["frontier"]
    costs = [row["mean_network_spikes"] / 1000 for row in points]
    deadlines = [row["deadline_ms"] for row in points]
    x_values, y_values = (costs, deadlines) if standalone else (deadlines, costs)
    tradeoff.plot(x_values, y_values, color=theme.INK_BLACK, lw=1.2, zorder=2)
    tradeoff.scatter(
        x_values,
        y_values,
        c=[row["mean_frequency_hz"] for row in points],
        cmap=cmap,
        norm=norm,
        s=36,
        edgecolors=theme.INK_BLACK,
        linewidths=0.7,
        zorder=3,
    )
    tradeoff.set(
        title=f"First reach {target['target_accuracy_pct']:g}% accuracy",
        xlabel="Mean network spikes needed (×10³)"
        if standalone
        else "Time to 80% (ms)",
        ylabel="Time to target accuracy (ms)"
        if standalone
        else "Network spikes (×10³)",
    )
    tradeoff.margins(x=0.08, y=0.12)
    theme.despine(tradeoff)
    if not standalone:
        fig = tradeoff.figure
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    frequency_bar = fig.colorbar(mappable, cax=frequency_axis, orientation="vertical")
    frequency_bar.set_label("Mean I-volley Frequency (Hz)")
    frequency_bar.set_ticks([20, 40, 60, 80, 100])
    tau_bar = fig.colorbar(mappable, cax=tau_axis, orientation="vertical")
    anchor_taus = [tau for tau in (30.0, 12.0, 6.0, 3.0) if tau in frequencies]
    tau_bar.set_ticks(
        [frequencies[tau] for tau in anchor_taus],
        labels=[f"{tau:g}" for tau in anchor_taus],
    )
    tau_bar.set_label(r"GABA decay, $\tau_{\mathrm{GABA}}$ (ms)")
    if not standalone:
        frequency_bar.set_ticks([20, 60, 100])
        frequency_bar.set_label("")
        tau_bar.set_label("")
        frequency_axis.set_title("Frequency (Hz)", loc="center", pad=4)
        tau_axis.set_title("Decay (ms)", loc="center", pad=4)
    if standalone:
        theme.label_panels([*metrics, heatmap, tradeoff])
        save_figure(fig, out_path)
        plt.close(fig)


PACKED_FIGURES = (
    "timescale_decision_grid",
    "training_perturbation_grid",
    "stream_grid",
)


def plot_packed_grids(data, output_dir, *, external_axes=None):
    """Preserve row-major plot order across three nine-cell canvases."""
    theme.apply()
    standalone = external_axes is None
    if standalone:
        figures, grids, panels = [], [], []
        for count in (9, 9, 3):
            fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 190 / 25.4))
            grid = fig.add_gridspec(
                3,
                3,
                left=0.10,
                right=0.93,
                bottom=0.08,
                top=0.94,
                wspace=0.85,
                hspace=1.15,
            )
            fig.set_gid("packed-grid")
            figures.append(fig)
            grids.append(grid)
            panels.append([fig.add_subplot(grid[i // 3, i % 3]) for i in range(count)])
    else:
        panels = (external_axes[:9], external_axes[9:18], external_axes[18:])
        figures = [panels[0][0].figure, panels[1][1].figure, panels[2][1].figure]
    first, second, last = panels
    plot_timescale_participation_cost(
        data["decay_tradeoff"], data["figure06"]["cycles"], output_dir, axes=first[:4]
    )
    plot_decision_budget(
        data["decision_budget"],
        output_dir,
        axes=first[4:7],
        show_threshold_values=external_axes is not None,
    )
    plot_inhibitory_pool_summary(
        data["pool_reduction"], output_dir, axes=(first[7], first[8], second[0])
    )
    transfer = data["figure04"]
    fig_loop_transfer_compound(
        transfer["points"],
        transfer["rhythmicity"]["rows"],
        output_dir,
        "",
        axis=second[1],
    )
    fig_training_summary(data["figure05"], output_dir, "", axes=second[2:4])
    plot_perturbation_curves(data["figure07"], output_dir, "", axes=second[4:6])
    replay = data["figure08"]
    for axis, key, title in (
        (second[6], "cell", "Independent-spike jitter"),
        (second[7], "cycle", "Fixed-window group jitter"),
    ):
        _compound_raster_panel(axis, replay["rasters"][key], title)
        axis.set_xlabel("Time (ms)")
    sweeps = replay["results"]["aggregate"]
    if standalone:
        for axis, key, title in (
            (second[8], "cell_jitter_sweep", "Independent-spike jitter"),
            (last[0], "jitter_sweep", "Fixed-window group jitter"),
        ):
            _compound_sweep_panel(
                axis,
                sweeps[key],
                xlabel="Jitter σ (ms)",
                title=title,
                xlim=(0.0, 14.0),
                legend_loc="center right",
            )
    else:
        _jitter_comparison(second[8], last[0], sweeps)
    _draw_packed_stream(last, figures, data, standalone)
    _label_packed_axes(first, second, last, figures, standalone)
    if standalone:
        for fig, axes, name in zip(figures, panels, PACKED_FIGURES, strict=True):
            theme.label_panels(axes)
            save_figure(fig, output_dir / name)
            plt.close(fig)


TWO_BY_TWO_FIGURES = tuple(
    name for name in recipe.FIGURES if name.startswith("figure_grid_")
)

# Width / height of each complete plotting cell.
# The shorter axes reserve space for circuit diagrams, legends or colour scales.
GRID_ASPECTS = (2.1502, 1.9947, 2.0529, 1.9881, 1.9944)
KEY_ABOVE = {"F8", "F12", "F14", "F15", "F18", "F19", "F21"}


def slide_grid(fig, aspect, rows=2):
    """Keep the original proportions while reserving physical space for text."""
    width, height = fig.get_size_inches() * 72
    plot_height = 103
    top = 49
    pitch = 186
    plot_width = plot_height * aspect
    gutter = 96
    margin = (width - 2 * plot_width - gutter) / 2
    return fig.add_gridspec(
        rows,
        2,
        left=margin / width,
        right=1 - margin / width,
        top=1 - top / height,
        bottom=1 - (top + (rows - 1) * pitch + plot_height) / height,
        wspace=gutter / plot_width,
        hspace=(pitch - plot_height) / plot_height,
    )


def match_grid_geometry(panels):
    """Only panels with an external key need shorter data axes."""
    for panel in panels:
        if panel.get_gid() in KEY_ABOVE - {"F18"}:
            cell = panel.get_subplotspec().get_position(panel.figure)
            panel.set_position((cell.x0, cell.y0, cell.width, 0.78 * cell.height))


def standardize_grid_panels(fig, panels):
    """Set padding in points and limit tick density on the slide axes."""
    from matplotlib.ticker import AutoLocator, MaxNLocator

    for axis in fig.axes:
        axis.xaxis.labelpad = 4
        axis.yaxis.labelpad = 4
        axis.xaxis.label.set_fontweight("normal")
        axis.yaxis.label.set_fontweight("normal")
        axis.tick_params(axis="both", which="major", direction="out", pad=3)
        for coordinate in (axis.xaxis, axis.yaxis):
            if isinstance(coordinate.get_major_locator(), AutoLocator):
                coordinate.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        legend = axis.get_legend()
        if legend is not None:
            legend.set_frame_on(False)
            legend.borderaxespad = 0.4
            for note in legend.get_texts():
                note.set_fontweight("normal")
    for axis in panels:
        if axis.images:
            axis.set_aspect("auto")


def grid_typography(fig):
    """Apply the slide hierarchy after the manuscript and inset defaults."""
    from matplotlib import font_manager

    for font in Path(__file__).with_name("fonts").glob("*.ttf"):
        if not any(
            item.fname == str(font) for item in font_manager.fontManager.ttflist
        ):
            font_manager.fontManager.addfont(font)

    for axis in fig.findobj(Axes):
        name = axis.get_gid() or ""
        detail = name.endswith(("-inset", "-colorbar")) and name != "loop-rate-inset"
        size = INSET_TEXT_PT if detail else 8
        axis.tick_params(labelsize=size)
        _style_grid_marks(axis, name)
        for tick in axis.get_xticklabels() + axis.get_yticklabels():
            tick.set_family("JetBrains Mono")
        for label in (axis.xaxis.label, axis.yaxis.label, axis.title):
            label.set_family("IBM Plex Sans")
            label.set_fontsize(INSET_TEXT_PT if detail else 8.5)
            label.set_weight("normal")
        for note in axis.texts:
            note.set_family(
                "JetBrains Mono"
                if any(c.isdigit() for c in note.get_text())
                else "IBM Plex Sans"
            )
            if detail:
                note.set_fontsize(INSET_TEXT_PT)
        legend = axis.get_legend()
        if legend is None:
            continue
        if name in KEY_ABOVE:
            # Use the same single-line key above each main plotting area.
            old = legend
            cell = axis.get_subplotspec().get_topmost_subplotspec().get_position(fig)
            legend = axis.legend(
                old.legend_handles,
                [t.get_text() for t in old.get_texts()],
                loc="upper left",
                bbox_to_anchor=(cell.x0, cell.y1),
                bbox_transform=fig.transFigure,
                frameon=False,
                borderpad=0,
                borderaxespad=0,
                ncol=len(old.get_texts()),
                columnspacing=0.95,
                handletextpad=0.35,
                handlelength=1.6,
                fontsize=7.5,
            )
            legend.set_gid(old.get_gid())
        for note in legend.get_texts():
            note.set_family("IBM Plex Sans")
            note.set_fontsize(INSET_TEXT_PT if detail else 7.5)


def grid_panel_labels(fig, panels, number):
    """Label the figure and its panels in reading order."""
    offset = 8 / (fig.get_figheight() * 72)
    first = panels[0].get_subplotspec().get_topmost_subplotspec().get_position(fig)
    fig.text(
        first.x0,
        1 - 8 / (fig.get_figheight() * 72),
        f"Figure {number}",
        family="IBM Plex Sans",
        fontsize=12,
        weight="bold",
        color=theme.INK_BLACK,
        ha="left",
        va="top",
        gid="figure-number",
    )
    for index, axis in enumerate(panels):
        cell = axis.get_subplotspec().get_topmost_subplotspec().get_position(fig)
        if axis.get_gid() == "F23":
            fig.canvas.draw()
            cell = axis.get_position()
            key_top = max(
                key.get_tightbbox(fig.canvas.get_renderer()).y1
                for key in axis.child_axes
            )
            cell = cell.frozen()
            cell.y1 = max(
                cell.y1, fig.transFigure.inverted().transform((0, key_top))[1]
            )
        fig.text(
            cell.x0,
            cell.y1 + offset,
            chr(ord("A") + index),
            family="IBM Plex Sans",
            fontsize=PANEL_TITLE_PT,
            weight=PANEL_TITLE_WEIGHT,
            color=theme.INK_BLACK,
            ha="left",
            va="bottom",
            gid="panel-id",
        )


def stack_ceiling_outcomes(axis):
    """Give accuracy and rate separate left axes over the same ceiling settings."""
    rate = next(
        other
        for other in axis.figure.axes
        if other is not axis
        and other.get_shared_x_axes().joined(axis, other)
        and other.get_ylabel() == "Mean E rate (Hz)"
    )
    traces = (list(axis.lines), list(rate.lines))
    limits = (axis.get_ylim(), rate.get_ylim())
    ticks = axis.get_xticks()
    tick_labels = [tick.get_text() for tick in axis.get_xticklabels()]
    xlim = axis.get_xlim()
    rate.remove()
    axis.clear()
    axis.set_axis_off()
    outcomes = []
    for index, (bottom, ylabel, ylim, curves) in enumerate(
        (
            (0.60, "Test accuracy (%)", limits[0], traces[0]),
            (0, "Mean E rate (Hz)", limits[1], traces[1]),
        )
    ):
        outcome = axis.inset_axes(
            [0, bottom, 1, 0.40],
            gid="ceiling-accuracy" if index == 0 else "ceiling-rate",
        )
        if outcomes:
            outcome.sharex(outcomes[0])
        for trace in curves:
            outcome.plot(
                *trace.get_data(),
                color=trace.get_color(),
                marker=trace.get_marker(),
                linestyle="-",
                markerfacecolor=trace.get_color(),
                linewidth=1.2,
                markersize=3.5,
            )
        outcome.set(xlim=xlim, ylim=ylim, ylabel=ylabel, xticks=ticks)
        outcome.set_xticklabels(tick_labels)
        outcome.set_yticks([60, 75, 90] if index == 0 else [0, 40, 80])
        outcome.tick_params(labelsize=8, direction="out", pad=3)
        if index == 0:
            outcome.tick_params(axis="x", labelbottom=False)
        else:
            outcome.set_xlabel("E-rate ceiling (Hz)", fontsize=8.5, labelpad=4)
        outcome.yaxis.label.set(fontfamily="IBM Plex Sans", fontsize=8.5)
        for tick in outcome.get_xticklabels() + outcome.get_yticklabels():
            tick.set_family("JetBrains Mono")
        theme.despine(outcome)
        outcomes.append(outcome)
    return outcomes


def clean_training_figure(fig, axes, decision_numbers):
    """Share model keys and simplify the narrow efficiency and decision panels."""
    training, ceiling, pool, frontier, temporal = axes
    legend = training.get_legend()
    handles, labels = legend.legend_handles, [t.get_text() for t in legend.get_texts()]
    training.get_legend().remove()
    ceiling.get_legend().remove()
    temporal.get_legend().remove()
    for axis in (training, ceiling):
        axis.set_position(axis.get_subplotspec().get_position(fig))
    stack_ceiling_outcomes(ceiling)
    pool_legend = pool.get_legend()
    population_styles = {
        "E": (theme.INK_BLACK, "o"),
        "I": (theme.GREY_MID, "^"),
        "E+I": (theme.GREY_LIGHT, "s"),
    }
    for line in [*pool.lines, *pool_legend.legend_handles]:
        if line.get_label() in population_styles:
            colour, marker = population_styles[line.get_label()]
            line.set(
                color=colour,
                marker=marker,
                markerfacecolor=colour,
                markeredgecolor=colour,
            )
    pool.legend(
        pool_legend.legend_handles,
        [t.get_text() for t in pool_legend.get_texts()],
        loc="upper left",
        bbox_to_anchor=(0, 1.28),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        borderaxespad=0,
        handlelength=1,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 1 - 23 / (fig.get_figheight() * 72)),
        ncol=3,
        frameon=False,
        fontsize=7.5,
        borderaxespad=0,
    ).set_gid("shared-model-legend")
    old_keys = [
        key for key in frontier.child_axes if key.get_gid() == "frontier-colorbar"
    ]
    decay_ticks = old_keys[1]._colorbar.get_ticks()
    decay_labels = [tick.get_text() for tick in old_keys[1].get_yticklabels()]
    for key in old_keys:
        key.remove()
    key = frontier.inset_axes([0.49, 0.87, 0.47, 0.035], gid="frontier-frequency-key")
    bar = fig.colorbar(
        frontier.collections[0], cax=key, orientation="horizontal", ticks=[20, 60, 100]
    )
    key.set_title("Frequency (Hz)", fontsize=6, pad=3)
    bar.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    decay_key = frontier.inset_axes([0.49, 0.66, 0.47, 0.035], gid="frontier-decay-key")
    decay_bar = fig.colorbar(
        frontier.collections[0], cax=decay_key, orientation="horizontal"
    )
    decay_bar.set_ticks(decay_ticks, labels=decay_labels)
    decay_key.set_title("I decay (ms)", fontsize=6, pad=3)
    decay_bar.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    frontier.set_xlabel("Time to 80% (ms)")
    frontier.set_ylabel("Spikes (×10³)", labelpad=5)
    frontier.yaxis.set_label_position("left")
    frontier.tick_params(labelsize=7)
    pool.set_xticks([1, 16, 256], ["1", "16", "256"])
    pool.tick_params(axis="x", labelrotation=0)
    pool.set_ylabel("Spikes/s")
    gains = next(child for child in pool.child_axes if child.get_gid() == "pool-inset")
    gains.set_position([0.16, 0.59, 0.238, 0.212])
    gains.set(xlabel="", ylabel="", xticks=[], yticks=[])
    gains.minorticks_off()
    gains.spines[:].set_visible(False)
    gains.patch.set_alpha(0)
    for note in list(gains.texts):
        note.remove()
    for index, line in enumerate(gains.lines):
        colour = theme.INK_BLACK if index == 0 else theme.GREY_MID
        line.set(
            linewidth=0.6,
            markersize=1.8,
            color=colour,
            markerfacecolor=colour,
            markeredgecolor=colour,
        )
    for x, y, label, colour, ha in (
        (0.61, 0.58, "I→E", theme.GREY_MID, "left"),
        (0.05, -0.22, "E→I", theme.INK_BLACK, "left"),
        (0.035, 0.82, "256×", theme.GREY_MID, "right"),
        (1.05, 0.05, "1×", theme.INK_BLACK, "left"),
    ):
        gains.text(
            x,
            y,
            label,
            transform=gains.transAxes,
            ha=ha,
            va="bottom",
            color=colour,
            fontsize=5.5,
            family="IBM Plex Sans",
        )
    cost = next(
        child for child in temporal.child_axes if child.get_gid() == "decision-inset"
    )
    cost.clear()
    cost.set_axes_locator(None)
    box = temporal.get_position()
    cost.set_position(
        [
            box.x0 + 0.54 * box.width,
            box.y0 + 0.18 * box.height,
            0.44 * box.width,
            0.48 * box.height,
        ]
    )
    cost.set(
        xlim=(20, 80),
        ylim=(900, 2700),
        xticks=[30, 60],
        yticks=[1000, 2000],
        xlabel="Latency (ms)",
        ylabel="E spikes",
    )
    cost.set_yticks([1000, 2000], ["1k", "2k"])
    for row in decision_numbers["conditions"]:
        kind = row["kind"]
        if row["latency_ms"] is None:
            continue
        label = {"coba": "Loop off", "ping": "Loop on", "artificial": "Artificial I"}[
            kind
        ]
        colour = MODEL_COLORS[kind]
        x, y = row["latency_ms"], row["e_spikes_at_threshold"]
        cost.scatter(x, y, color=colour, marker=MODEL_MARKERS[kind], s=12, zorder=3)
        dx, dy, ha = (4, -10, "left") if kind == "coba" else (-4, 5, "right")
        cost.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            color=colour,
            fontsize=5.5,
            ha=ha,
            va="bottom",
            family="IBM Plex Sans",
        )
    cost.tick_params(labelsize=5.5, direction="out", length=2, pad=2)
    for label in (cost.xaxis.label, cost.yaxis.label):
        label.set(fontsize=6, fontfamily="IBM Plex Sans")
    cost.xaxis.labelpad = cost.yaxis.labelpad = 2
    for tick in cost.get_xticklabels() + cost.get_yticklabels():
        tick.set_family("JetBrains Mono")
    theme.despine(cost)


def clean_stream_figure(fig, panels):
    """Emphasise the continuous stream and keep the accuracy grid secondary."""
    from matplotlib.lines import Line2D

    stream, heatmap = panels
    for axis in fig.axes:
        if axis.get_gid() != "stream-detail":
            continue
        for line in axis.lines:
            if line.get_gid() == "stream-grid":
                line.set(color=theme.GREY_LIGHT, linewidth=0.35, alpha=0.45)
            elif line.get_gid() == "stream-count-other":
                line.set(color="#888888", linewidth=0.65)
            elif line.get_gid() == "stream-count-true":
                line.set(color=theme.DEEP_RED, linewidth=1.2)
        axis.spines[:].set_visible(False)
        axis.spines["left"].set(visible=True, linewidth=0.8, edgecolor=theme.INK_BLACK)
        axis.tick_params(axis="both", which="both", width=0.8)
        if axis.get_ylabel() == "Softmax":
            axis.set_ylabel("Count share")
            axis.spines["left"].set(visible=True, linewidth=0.8)
            box = axis.get_position()
            gap = 10 / (fig.get_figheight() * 72)
            axis.set_position([box.x0, box.y0 + gap, box.width, box.height - gap])
            for line in axis.lines:
                if line.get_gid() == "stream-grid":
                    line.set_ydata([-gap / (box.height - gap), 1])
                    line.set_clip_on(False)
            axis.add_line(
                Line2D(
                    [0, 0],
                    [-gap / (box.height - gap), 0],
                    transform=axis.transAxes,
                    clip_on=False,
                    color=theme.INK_BLACK,
                    linewidth=0.8,
                    gid="stream-gap-border",
                )
            )
        elif axis.get_xlabel() == "Time (ms)":
            axis.spines["bottom"].set(visible=True, linewidth=0.8)
        elif axis.collections:
            for points in axis.collections:
                points.set_sizes([0.55])
                points.set_linewidths([0])
            axis.yaxis.tick_left()
            axis.tick_params(axis="y", left=False, pad=4)
    fig.legend(
        handles=[
            Line2D([], [], color=theme.DEEP_RED, lw=1.2, label="True class"),
            Line2D([], [], color="#888888", lw=0.65, label="Runner-up"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.34, 0.94),
        ncol=2,
        frameon=False,
        prop={"family": "IBM Plex Sans", "size": 7.5},
    )
    heatmap.set_box_aspect(1)
    heatmap.set_anchor("C")
    heatmap.set_ylabel("Input rate (Hz)")
    heatmap.tick_params(labelsize=7, length=2, pad=3)
    heatmap.spines[:].set_visible(False)
    for note in heatmap.texts:
        note.set(fontsize=6.5, family="JetBrains Mono")
    for key in list(heatmap.child_axes):
        key.remove()
    key = heatmap.inset_axes([0.10, 1.10, 0.80, 0.045], gid="stream-accuracy-key")
    bar = fig.colorbar(
        heatmap.images[0], cax=key, orientation="horizontal", ticks=[0, 50, 100]
    )
    bar.set_label("Accuracy (%)", fontsize=7, labelpad=3, family="IBM Plex Sans")
    bar.ax.xaxis.set_label_position("top")
    bar.ax.tick_params(labelsize=6.5, length=2, pad=2)
    bar.outline.set_linewidth(0.5)


def neutral_grid_axes(fig):
    """Use neutral axes; legends identify the measurements and trace styles."""
    from matplotlib.lines import Line2D

    for axis in fig.findobj(Axes):
        for spine in axis.spines.values():
            spine.set(edgecolor=theme.INK_BLACK, linestyle="-")
        axis.tick_params(axis="both", which="both", colors=theme.INK_BLACK)
        axis.xaxis.label.set_color(theme.INK_BLACK)
        axis.yaxis.label.set_color(theme.INK_BLACK)
        axis.xaxis.get_offset_text().set_color(theme.INK_BLACK)
        axis.yaxis.get_offset_text().set_color(theme.INK_BLACK)
        if axis.get_gid() == "amplitude-inset":
            axis.legend(
                axis.lines[:2],
                ["Increasing", "Decreasing"],
                loc="lower left",
                bbox_to_anchor=(0, 1.10),
                ncol=2,
                frameon=False,
                handlelength=1.2,
                borderaxespad=0,
                borderpad=0,
                handletextpad=0.3,
                prop={"family": "IBM Plex Sans", "size": 5},
            )
        if axis.get_gid() == "timestep-inset":
            axis.legend(
                handles=[
                    Line2D(
                        [],
                        [],
                        color=theme.INK_BLACK,
                        ls="--",
                        marker="s",
                        markerfacecolor="white",
                        label="Accuracy",
                    ),
                    Line2D(
                        [],
                        [],
                        color=theme.INK_BLACK,
                        ls="-",
                        marker="D",
                        label="E rate",
                    ),
                ],
                loc="lower left",
                bbox_to_anchor=(0, 1.04),
                ncol=2,
                frameon=False,
                borderpad=0,
                borderaxespad=0,
                columnspacing=0.5,
                handlelength=1,
                handletextpad=0.3,
                prop={"family": "IBM Plex Sans", "size": 5.5},
            )


def polish_training_bars(axis):
    """Align accuracy summaries and strengthen rate-bar outlines and errors."""
    from matplotlib.colors import to_rgba

    rates = next(
        other
        for other in axis.figure.axes
        if other is not axis and other.get_shared_x_axes().joined(axis, other)
    )
    for note in axis.texts:
        if note.get_gid() == "training-accuracy":
            note.xy = (note.xy[0], 0.92)
            note.set_position((0, 0))
    axis.text(
        0.5,
        1.03,
        "Accuracy (%)",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.5,
        family="IBM Plex Sans",
        gid="accuracy-heading",
    )
    for index, bar in enumerate(rates.patches):
        colour = theme.INK_BLACK if index < 4 else theme.DEEP_RED
        bar.set(edgecolor=to_rgba(colour, 0.85), linewidth=0.9)
    for container in rates.containers:
        if not hasattr(container, "errorbar") or container.errorbar is None:
            continue
        for caps in container.errorbar.lines[1:]:
            for item in caps:
                item.set_alpha(1)
                item.set_linewidth(0.8)


def polish_hopf_pair(axis):
    """Identify the highlighted eigenvalue pair without a separate accent colour."""
    from matplotlib.colors import to_rgba

    for points in axis.collections:
        colours = points.get_edgecolors()
        if len(colours) and np.allclose(colours[0], to_rgba(theme.ELECTRIC_CYAN)):
            points.set_edgecolor(theme.INK_BLACK)
            points.set_sizes([28])
            points.set_linewidths([0.8])
            x, y = max(points.get_offsets(), key=lambda point: point[1])
            axis.annotate(
                "Hopf pair",
                (x, y),
                xytext=(-10, 0),
                textcoords="offset points",
                fontsize=6.5,
                family="IBM Plex Sans",
                ha="right",
                va="center",
            )


def polish_axis_typography(axis):
    for label in (
        axis.xaxis.label,
        axis.yaxis.label,
        axis.title,
        axis._left_title,
        axis._right_title,
    ):
        label.set_family("IBM Plex Sans")
    for note in axis.texts:
        note.set_family("IBM Plex Sans")
    legend = axis.get_legend()
    if legend is not None:
        for note in legend.get_texts():
            note.set_family("IBM Plex Sans")


def polish_grid_style(fig):
    """Use sans-serif labels and consistent main/inset visual weights."""
    for axis in fig.findobj(Axes):
        polish_axis_typography(axis)
        name = axis.get_gid() or ""
        if name.startswith("F") and name[1:].isdigit() and name != "F20":
            for line in axis.lines:
                line.set(linewidth=1.1, markersize=3)
        if name in ("F1", "F2", "F3"):
            for points in axis.collections:
                points.set_sizes([0.55])
            for note in axis.texts:
                if note.get_text() == "I silent":
                    note.set(
                        position=(0.98, 1.03),
                        va="bottom",
                        fontsize=7,
                        color=theme.INK_BLACK,
                    )
        if name == "F16":
            axis.collections[0].set_sizes([12])
            axis.collections[0].set_linewidths([0.6])
        if name == "F10":
            polish_hopf_pair(axis)
        if name == "F19":
            polish_training_bars(axis)
    for legend in fig.legends:
        for note in legend.get_texts():
            note.set_family("IBM Plex Sans")


def center_stream_panels(fig, panels):
    """Balance complete panel bounds, including the key, labels and colour scale."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pt = renderer.points_to_pixels(1)
    heading = next(text for text in fig.texts if text.get_gid() == "figure-number")
    target = (18 * pt + heading.get_window_extent(renderer).y0 - 12 * pt) / 2
    tags = [text for text in fig.texts if text.get_gid() == "panel-id"]
    stream_axes = [
        panels[0],
        *[axis for axis in fig.axes if axis.get_gid() == "stream-detail"],
    ]
    for index, group in enumerate((stream_axes, [panels[1]])):
        boxes = [axis.get_tightbbox(renderer) for axis in group]
        boxes.append(tags[index].get_window_extent(renderer))
        if index == 0:
            boxes.append(fig.legends[0].get_window_extent(renderer))
        bounds = Bbox.union([box for box in boxes if box is not None])
        delta = (target - (bounds.y0 + bounds.y1) / 2) / fig.bbox.height
        for axis in group:
            box = axis.get_position()
            axis.set_position([box.x0, box.y0 + delta, box.width, box.height])
        x, y = tags[index].get_position()
        tags[index].set_position((x, y + delta))
        if index == 0:
            anchor = (
                fig.legends[0]
                .get_bbox_to_anchor()
                .transformed(fig.transFigure.inverted())
            )
            fig.legends[0].set_bbox_to_anchor(
                anchor.translated(0, delta), transform=fig.transFigure
            )
    fig.canvas.draw()


def split_input_response(axis):
    """Separate the three matched conditions on one shared firing-rate scale."""
    traces = list(axis.lines)
    limits = axis.get_ylim()
    axis.clear()
    axis.set_axis_off()
    response_axes = []
    for index, (label, selected) in enumerate(
        (
            ("Loop off", traces[:1]),
            ("Loop on", traces[1:3]),
            ("Artificial I", traces[3:]),
        )
    ):
        response = axis.inset_axes(
            [index * 0.365, 0, 0.27, 0.78], gid="input-response-condition"
        )
        if response_axes:
            response.sharey(response_axes[0])
        for trace in selected:
            response.plot(
                *trace.get_data(),
                color=trace.get_color(),
                marker="o",
                linestyle="-",
                markerfacecolor=trace.get_color(),
                label="I" if trace.get_linestyle() == "--" else "E",
            )
        response.set(
            xlim=(0, 105), ylim=limits, xticks=[0, 50, 100], yticks=[0, 300, 600, 900]
        )
        response.text(
            0.5,
            1.17,
            label,
            transform=response.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
        if index == 0:
            from matplotlib.lines import Line2D

            response.legend(
                handles=[
                    Line2D(
                        [],
                        [],
                        color=colour,
                        marker="o",
                        linestyle="-",
                        label=population,
                    )
                    for population, colour in (
                        ("E", theme.INK_BLACK),
                        ("I", theme.DEEP_RED),
                    )
                ],
                loc="upper left",
                frameon=False,
                fontsize=7.5,
                handlelength=1,
                handletextpad=0.3,
                borderaxespad=0,
            )
        theme.despine(response)
        if index:
            response.tick_params(axis="y", left=False, labelleft=False)
            response.spines["left"].set_visible(False)
        else:
            response.set_ylabel("Rate (Hz)")
        if index == 1:
            response.set_xlabel("Poisson input rate (Hz)")
        response_axes.append(response)
    return response_axes


def plot_two_by_two(data, output_dir):
    """Compose grouped figures, numbering plots and insets in reading order."""
    theme.apply()
    figures, panels = [], []
    omitted_slots = (3, 12, 13, 14, 22, 30, 32, 33, 34)
    numbered_insets = {6: (8,), 9: (10, 11), 15: (17,), 18: (20,)}
    groups = (
        (0, 1, 2, 4),
        (9, None, 18, 15),
        (6, 7, 25, 21, 23),
        (28, 29, 31, 35),
        (37, 38),
    )
    retained = [slot for group in groups for slot in group if slot is not None]
    numbered_slots = [
        slot
        for source_index in retained
        for slot in (source_index, *numbered_insets.get(source_index, ()))
    ]
    for number, group in enumerate(groups):
        rows = 2
        height = (
            160 / 25.4
            if number == 2
            else (120 / 25.4 if number == 4 else SLIDE_HEIGHT_IN)
        )
        fig = plt.figure(figsize=(FIGURE_WIDTH_IN, height))
        fig.set_gid("two-grid")
        grid = slide_grid(fig, GRID_ASPECTS[number], rows)
        if number == 2:
            height_pt = height * 72
            grid = fig.add_gridspec(
                2,
                1000,
                left=0.10,
                right=0.94,
                top=1 - 58 / height_pt,
                bottom=1 - 380.5 / height_pt,
                height_ratios=(125, 112.5),
                hspace=85 / 118.75,
                wspace=0,
            )
        if number == 4:
            height_pt = height * 72
            grid = fig.add_gridspec(
                1,
                1000,
                left=0.09,
                right=0.93,
                top=1 - 49 / height_pt,
                bottom=1 - 244 / height_pt,
                wspace=0,
            )
        figures.append(fig)
        if number == 4:
            panels.append(
                [fig.add_subplot(grid[0, :600]), fig.add_subplot(grid[0, 740:])]
            )
        elif number == 2:
            cells = (
                grid[0, :450],
                grid[0, 550:],
                grid[1, :216],
                grid[1, 380:560],
                grid[1, 676:],
            )
            panels.append([fig.add_subplot(cell) for cell in cells])
        else:
            panels.append(
                [
                    fig.add_subplot(
                        grid[0, :] if number == 1 and i == 0 else grid[i // 2, i % 2]
                    )
                    for i, slot in enumerate(group)
                    if slot is not None
                ]
            )
    visible_axes = [axis for group in panels for axis in group]
    # The source compositor still draws omitted plots on a disposable canvas.
    omitted = plt.figure()
    source_axes = dict(zip(retained, visible_axes, strict=True))
    for row, slot in enumerate(omitted_slots, 1):
        source_axes[slot] = omitted.add_subplot(len(omitted_slots), 1, row)
    maps = source_axes[9]
    maps.set_axis_off()
    for index in range(3):
        source_axes[9 + index] = maps.inset_axes(
            [index * 0.365, 0, 0.27, 0.78], gid="coupling-heatmap"
        )
        if index:
            source_axes[9 + index].sharey(source_axes[9])
    source_axes[5] = source_axes[4]
    source_axes[8] = source_axes[6].inset_axes(
        [0.23, 0.29, 0.371, 0.42], gid="timestep-inset"
    )
    source_axes[16] = source_axes[15].inset_axes(
        [0.66, 0.67, 0.30, 0.27], gid="amplitude-inset"
    )
    source_axes[17] = source_axes[15].inset_axes(
        [0.66, 0.24, 0.30, 0.27], gid="frequency-inset"
    )
    source_axes[36] = source_axes[35].twinx()
    source_axes[19] = source_axes[18].twinx()
    source_axes[20] = source_axes[18].inset_axes(
        [0.14, 0.22, 0.26, 0.32], gid="cycle-fractions-inset"
    )
    source_axes[24] = source_axes[23].inset_axes(
        [0.46, 0.225, 0.52, 0.47], gid="decision-inset"
    )
    source_axes[26] = source_axes[25].twinx()
    source_axes[27] = source_axes[25].inset_axes([0.16, 0.54, 0.33, 0.295])
    all_axes = [source_axes[i] for i in range(39)]
    diagrams = []
    for i in range(3):
        axis = all_axes[i]
        spec = axis.get_subplotspec().subgridspec(
            2, 1, height_ratios=(0.3, 1), hspace=0.30
        )
        axis.remove()
        diagrams.append(figures[0].add_subplot(spec[0]))
        all_axes[i] = figures[0].add_subplot(spec[1])
        panels[0][i] = all_axes[i]
    fig_unified_opening(
        data["figure03"],
        data["figure09"],
        output_dir,
        axes=all_axes[:9],
        diagram_axes=diagrams,
    )
    f = data["figure02"]
    rows, hopf, sweep, mean_field = _adapt_exp117_figure2(f["theory"])
    build_onset_super_compound(
        f["grid"],
        rows,
        hopf,
        sweep,
        mean_field,
        _spiking_frequency_medians(f["frequencies"], SHARED_TAU_GRID_MS),
        output_dir,
        cfg=f["configuration"],
        axes=all_axes[9:18],
    )
    plot_packed_grids(data, output_dir, external_axes=all_axes[18:])
    _style_decision_and_pool(all_axes)
    _style_loop_and_coupling(all_axes)
    all_axes[29].set_xlabel("Training condition")
    # Merge training into one cell; later plots fill the gap in row-major order.
    training = all_axes[29]
    training.clear()
    plot_training_overlay(data["figure05"], training)
    all_axes[31].clear()
    plot_perturbation_overlay(data["figure07"], all_axes[31])
    _show_grid_labels(all_axes)
    _style_grid_insets(all_axes)
    split_input_response(all_axes[4])
    panel_number = 0
    for fig, axes in zip(figures, panels, strict=True):
        for axis in axes:
            for location in ("left", "center", "right"):
                axis.set_title("", loc=location)
            source_index = retained[panel_number]
            panel_number += 1
            label = f"F{numbered_slots.index(source_index) + 1}"
            axis.set_gid(label)
        match_grid_geometry(axes)
        standardize_grid_panels(fig, axes)
        standardize_figure(fig)
        grid_typography(fig)
        cleanup = {
            figures[2]: lambda fig, axes: clean_training_figure(
                fig, axes, data["decision_budget"]["numbers"]
            ),
            figures[4]: clean_stream_figure,
        }.get(fig)
        if cleanup is not None:
            cleanup(fig, axes)
        neutral_grid_axes(fig)
        polish_grid_style(fig)
        grid_panel_labels(fig, axes, figures.index(fig) + 1)
    center_stream_panels(figures[4], panels[4])
    for fig, name in zip(figures, TWO_BY_TWO_FIGURES, strict=True):
        fig._grid_prepared = True
        save_figure(fig, output_dir / name)
        plt.close(fig)
    plt.close(omitted)


def present(identity, *, run_id=None):
    started = time.monotonic()
    analysis = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="analyse"
    )
    source_cfg = analysis.details["execution"]["configuration"]
    cfg = recipe.configuration(sources=source_cfg.get("sources"))
    # The earlier analysis retained six slide exports; its scientific inputs are identical.
    legacy_cfg = {**cfg, "figures": [*cfg["figures"], "figure_grid_6"]}
    if source_cfg not in (cfg, legacy_cfg):
        raise PingstoreError("Unsupported exp180 source configuration")
    data = load_coordinates(analysis.export)
    if data.get("schema") != "exp180.coordinates/v1" or set(data) != {
        "schema",
        "pool_reduction",
        "decision_budget",
        "decay_tradeoff",
        *[f"figure{i:02d}" for i in range(1, 11)],
    }:
        raise PingstoreError("Incomplete manuscript figure coordinates")
    numbers = load_json(analysis.file("numbers.json"))
    if numbers.get("schema") != "exp180.presentation/v1" or numbers.get("sources") != {
        key: {"run_id": value} for key, value in cfg["sources"].items()
    }:
        raise PingstoreError("Manuscript source manifest differs from configuration")
    with stage_run(
        REPO,
        recipe.SLUG,
        "present",
        inputs={"analysis": analysis},
        configuration=cfg,
        run_id=run_id,
    ) as run:
        previous = theme.PAPER_MODE
        theme.set_paper_mode(True)
        theme.apply()
        timings = {}
        try:

            def draw(name, function, *args, **kwargs):
                before = time.monotonic()
                with plt.rc_context():
                    function(*args, run.export / name, **kwargs)
                timings[name] = time.monotonic() - before

            f = data["figure01"]
            draw(
                "overview_compound",
                plot_raster_compound,
                f["recordings"],
                f["results"]["fi_curves"],
                titles=MODEL_LABELS,
                spectra=f["spectra"],
                peaks=f["results"]["f_gamma_hz"],
                band_hz=f["results"]["measurement"]["frequency_band_hz"],
                include_arch=True,
            )
            f = data["figure02"]
            rows, hopf, sweep, mean_field = _adapt_exp117_figure2(f["theory"])
            measured = _spiking_frequency_medians(f["frequencies"], SHARED_TAU_GRID_MS)
            draw(
                "onset_super_compound",
                build_onset_super_compound,
                f["grid"],
                rows,
                hopf,
                sweep,
                mean_field,
                measured,
                cfg=f["configuration"],
            )
            f = data["figure03"]
            draw("unified_opening", fig_unified_opening, f, data["figure09"])
            draw(
                "results_compound",
                fig_results_compound,
                f["results"]["plot_data"]["baseline"],
                f["rasters"],
                f["artificial"],
                data["figure09"],
            )
            draw(
                "timescale_participation_cost",
                plot_timescale_participation_cost,
                data["decay_tradeoff"],
                data["figure06"]["cycles"],
            )
            draw(
                "decision_pool_compound",
                plot_decision_pool_compound,
                data["decision_budget"],
                data["pool_reduction"],
            )
            f = data["figure04"]
            draw(
                "loop_transfer_compound",
                lambda points, rhythm, path: fig_loop_transfer_compound(
                    points, rhythm, path, ""
                ),
                f["points"],
                f["rhythmicity"]["rows"],
            )
            draw(
                "training_summary",
                lambda values, path: fig_training_summary(values, path, ""),
                data["figure05"],
            )
            f = data["figure06"]
            draw(
                "loop_training_compound",
                fig_loop_training_compound,
                data["figure04"],
                data["figure05"],
            )
            draw(
                "cycle_participation_compound",
                build_cycle_participation_compound,
                f["rates"],
                f["cycles"],
            )
            draw(
                "perturbation_curves",
                lambda values, path: plot_perturbation_curves(values, path, ""),
                data["figure07"],
            )
            f = data["figure08"]
            draw(
                "perturbation_compound", plot_perturbation_compound, data["figure07"], f
            )
            draw(
                "rhythm_compound",
                fig_rhythm_compound,
                f["results"]["aggregate"]["jitter_sweep"],
                f["results"]["aggregate"]["cell_jitter_sweep"],
                f["rasters"]["cycle"],
                f["rasters"]["cell"],
            )
            draw("dt_sweep", plot_dt_sweep, data["figure09"])
            f = data["figure10"]
            draw(
                "continuous_stream_compound",
                plot_continuous_stream_compound,
                f["stream"],
                f["summary"],
            )
            before = time.monotonic()
            plot_packed_grids(data, run.export)
            timings["packed_grids"] = time.monotonic() - before
            before = time.monotonic()
            plot_two_by_two(data, run.export)
            timings["two_by_two"] = time.monotonic() - before
            for name, diagram in schematic_diagrams().items():
                viz.render_diagram(diagram, run.export / (name + "-network.svg"))
            missing = [
                f"{stem}.{extension}"
                for stem in recipe.FIGURES
                for extension in recipe.FORMATS
                if not (run.export / f"{stem}.{extension}").is_file()
            ]
            if missing:
                raise PingstoreError(f"Incomplete manuscript exports: {missing}")
            elapsed = time.monotonic() - started
            write_json_atomic(
                run.export / "numbers.json",
                {
                    **numbers,
                    "run_id": run.run_id,
                    "figure_timings_s": timings,
                    "duration_s": elapsed,
                },
            )
            run.details["execution"]["elapsed_seconds"] = elapsed
        finally:
            plt.close("all")
            theme.set_paper_mode(previous)
            theme.apply()
    return run.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Explicit exp180 analysis run")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    present(args.source, run_id=args.run_id)


def _style_grid_insets(all_axes):
    for index, axis in enumerate(all_axes[9:12]):
        for location in ("left", "center", "right"):
            axis.set_title("", loc=location)
        axis.set_xlabel("$W_{EI}$ (µS)" if index == 1 else "")
        if index:
            axis.set_ylabel("")
            axis.tick_params(axis="y", labelleft=False, left=False)
    learning, timestep = all_axes[6], all_axes[8]
    timestep.set_xticks([0.05, 0.2, 0.6], ["0.05", "0.2", "0.6"])
    timestep.minorticks_off()
    handles, labels = learning.get_legend_handles_labels()
    learning.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0, 1.03),
        ncol=3,
        frameon=False,
        fontsize=9,
        borderpad=0.3,
        columnspacing=0.6,
        handlelength=1,
        handletextpad=0.3,
    ).set_gid("learning-legend")
    for location in ("left", "center", "right"):
        timestep.set_title("", loc=location)
    eigen, amplitude, frequency = all_axes[15:18]
    eigen.set_xlim(-0.72, 0.95)
    eigen.set_xticks([-0.5, 0, 0.5])
    frequency.set(
        xlabel="Decay (ms)", ylabel="Hz", xticks=[5, 15, 30], yticks=[20, 40, 60]
    )
    for location in ("left", "center", "right"):
        frequency.set_title("", loc=location)
    frequency.legend(
        ["MF", "SNN"],
        loc="upper right",
        bbox_to_anchor=(1, 1),
        frameon=False,
        ncol=1,
        borderaxespad=0,
        borderpad=0,
        labelspacing=0.1,
        handlelength=0.7,
        handletextpad=0.3,
        columnspacing=0.5,
    )
    fractions = all_axes[20]
    fractions.set_position([0.14, 0.22, 0.26, 0.32])
    fractions.xaxis.labelpad = 1
    fractions.tick_params(labelbottom=True, labelleft=True)
    fractions.set_xticks([6, 18, 27], ["6", "18", "27"])
    fractions.set(
        xlabel="Inhibitory decay (ms)",
        ylabel="Fraction (%)",
        xticks=[6, 18, 27],
        yticks=[0, 50, 100],
    )
    for location in ("left", "center", "right"):
        fractions.set_title("", loc=location)
    fractions.legend(
        loc="center left",
        bbox_to_anchor=(1.03, 0.5),
        ncol=1,
        frameon=False,
        handlelength=1,
        columnspacing=0.7,
        handletextpad=0.3,
    )
    all_axes[18].set_zorder(all_axes[19].get_zorder() + 1)
    all_axes[18].patch.set_visible(False)


def _show_grid_labels(all_axes):
    for axis in all_axes:
        if axis.axison:
            axis.xaxis.label.set_visible(True)
            axis.yaxis.label.set_visible(True)
    for axis in all_axes[9:12]:
        for note in list(axis.texts):
            note.remove()
    all_axes[-1].set_ylabel("Input rate (Hz)")


def _style_loop_and_coupling(all_axes):
    loop = all_axes[28]
    loop_box = (
        loop.get_subplotspec().get_topmost_subplotspec().get_position(loop.figure)
    )
    inner_height = 0.78 * loop_box.height
    loop.set_position(
        (
            loop_box.x0,
            loop_box.y0 + 0.565 * inner_height,
            loop_box.width,
            0.435 * inner_height,
        )
    )
    participation, contrast = all_axes[18:20]
    participation.lines[0].set_marker("*")
    contrast.lines[0].set(
        color=theme.GREY_MID,
        linestyle="--",
        marker="^",
        markerfacecolor=theme.GREY_MID,
        markeredgecolor=theme.GREY_MID,
        gid="loop-secondary",
    )
    for reference in list(contrast.lines[1:]):
        reference.remove()
    participation.spines["right"].set_visible(False)
    contrast.spines["left"].set_visible(False)
    contrast.spines["right"].set_visible(True)
    contrast.spines["right"].set_linestyle("--")
    contrast.set_ylabel("Rhythmicity")
    participation.legend(
        [participation.lines[0], contrast.lines[0]],
        ["Participation (left)", "Rhythmicity (right)"],
        loc="upper left",
        bbox_to_anchor=(0, 1.03),
        ncol=2,
        frameon=False,
    )
    participation.set_xscale("linear")
    participation.set_xlim(0, 32)
    participation.set_xticks(range(0, 31, 5))
    participation.set_xlabel("Inhibitory decay (ms)")
    participation.minorticks_off()
    frequency = all_axes[17]
    frequency.set(xscale="linear", xlim=(0, 32), xlabel="Inhibitory decay (ms)")
    frequency.set_xticks(range(0, 31, 5))
    frequency.minorticks_off()
    for location in ("left", "center", "right"):
        contrast.set_title("", loc=location)
    for index, axis in enumerate(all_axes[9:12]):
        axis.set_xticks([0, 5, 10], ["0", "1.5", "3"])
        if index == 0:
            axis.set_yticks([0, 5, 10], ["0", "3", "6"])
    # These panels no longer share axes with their original neighbours.
    for i in (0, 1, 2, 12, 13, 14, 33, 34):
        all_axes[i].set_ylabel("Neuron / channel" if i == 2 else "Neuron")
    for axis in all_axes[9:12]:
        axis.set_ylabel("$W_{IE}$ (µS)")
        axis.set_yticks([0, 5, 10], ["0", "3", "6"])


def _style_decision_and_pool(all_axes):
    all_axes[23].set(ylim=(0, 100), yticks=[0, 20, 40, 60, 80, 100])
    cost = all_axes[24]
    for line in list(cost.lines):
        if line.get_gid() == "decision-threshold":
            line.remove()
    cost.set(
        title="", ylabel="", ylim=(0, 100), yticks=[0, 80], xlabel="E spikes/image"
    )
    cost.set_xticks([0, 8000, 16000], ["0", "8,000", "16,000"])
    cost.xaxis.labelpad = 2
    for points in cost.collections:
        points.set_sizes([6])
    pool, pool_accuracy, gains = all_axes[25:28]
    pool_accuracy.lines[0].set(linestyle="--", marker="D", markerfacecolor="white")
    for note in list(pool_accuracy.texts):
        note.remove()
    pool.spines["right"].set_visible(False)
    pool_accuracy.spines["left"].set_visible(False)
    pool_accuracy.spines["right"].set_visible(True)
    pool_accuracy.spines["right"].set_linestyle((0, (5, 3)))
    pool_accuracy.set_ylabel("Test accuracy (%)")
    for location in ("left", "center", "right"):
        pool_accuracy.set_title("", loc=location)
        gains.set_title("", loc=location)
    gains.set_gid("pool-inset")
    gains.set(xlabel="", ylabel="Gain (×)")
    gains.yaxis.labelpad = 1
    gains.set_xlim(0.5, 365)
    gains.set_ylim(0.4, 425)
    gains.spines[["left", "bottom"]].set_visible(True)
    gains.spines[["top", "right"]].set_visible(False)
    gains.set_xticks([1, 256], ["1", "256"])
    gains.set_yticks([1, 256], ["1", "256"])
    gains.minorticks_off()
    gains.tick_params(axis="x", labelrotation=0)
    gains.get_legend().remove()
    gains.text(
        0.88,
        0.94,
        "I→E",
        transform=gains.transAxes,
        color=theme.DEEP_RED,
        ha="right",
        va="top",
    )
    gains.text(
        0.04,
        0.18,
        "E→I",
        transform=gains.transAxes,
        color=theme.INK_BLACK,
        ha="left",
        va="bottom",
    )
    from matplotlib.lines import Line2D

    handles, labels = pool.get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            color=theme.INK_BLACK,
            ls="--",
            marker="D",
            markerfacecolor="white",
            label="Accuracy",
        )
    )
    labels.append("Accuracy")
    pool.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0, 1.03),
        ncol=4,
        fontsize=9,
        frameon=False,
        borderpad=0.3,
        columnspacing=0.5,
        handlelength=1,
        handletextpad=0.3,
    )


def _style_grid_marks(axis, name):
    if name == "loop-psd-frame":
        axis.spines[:].set(visible=True, linewidth=0.5, edgecolor=theme.GREY_MID)
    elif name == "loop-psd-inset":
        axis.spines["bottom"].set_linewidth(0.45)
        axis.tick_params(axis="x", direction="out", length=1.5, width=0.45, pad=1)
        axis.lines[0].set_linewidth(0.8)
    elif name == "amplitude-inset":
        axis.tick_params(axis="x", pad=2)
    elif name == "pool-inset":
        axis.tick_params(length=1.5, pad=1)
    elif name == "F20":
        # Keep the nearly coincident deletion traces at their measured values.
        off, on = axis.lines[:2]
        off.set(markevery=(0, 2), zorder=3)
        on.set(markevery=(1, 2), zorder=4)
        for pair in (axis.lines, axis.get_legend().legend_handles):
            pair[0].set(linewidth=2.2, markersize=4.5)
            pair[1].set(linewidth=0.9, markersize=3.5)
            for line in pair[2:]:
                line.set(linewidth=0.9, markersize=3.2)


def _label_packed_axes(first, second, last, figures, standalone):
    # Short labels keep the same measurements readable in equal-sized cells.
    first[2].set(title="Cycle spike fractions", xlabel="Inhibitory decay (ms)")
    first[3].set(
        title="80% accuracy frontier",
        xlabel="Time to 80% (ms)",
        ylabel="Network spikes (×10³)",
    )
    first[4].set(
        title="Budget and latency",
        xlabel="E spikes per image",
        ylabel="Sustained 80% time (ms)",
    )
    first[5].set(xlabel="Time (ms)", ylabel="Test accuracy (%)")
    first[6].set(
        title="Accuracy vs spike budget",
        xlabel="E spikes per image",
        ylabel="Test accuracy (%)",
    )
    first[7].set(title="Population activity", ylabel="Spikes/s")
    first[8].set(ylabel="Test accuracy (%)")
    second[0].set(title="Compensation", ylabel="Weight multiplier")
    second[1].set(xlabel="", ylabel="Accuracy (%)")
    for axis in figures[1].axes:
        if axis is not second[1] and np.allclose(
            axis.get_position().bounds, second[1].get_position().bounds
        ):
            if axis.yaxis.label.get_text().startswith("Test accuracy"):
                axis.set_ylabel("Test accuracy (%)")
            else:
                axis.set_ylabel("Rhythmicity")
    legend = second[1].get_legend()
    handles = legend.legend_handles
    second[1].legend(
        handles,
        ["Accuracy", "Rhythmicity"],
        ncol=2,
        fontsize=9,
        loc="lower left",
        bbox_to_anchor=(0, 1.005),
        frameon=False,
        borderpad=0.3,
        columnspacing=0.5,
        handlelength=1,
    ).set_gid("loop-legend")
    second[4].set(title="Spike deletion", xlabel="Deletion probability (%)")
    second[5].set(title="Spike insertion", xlabel="Added / baseline E rate (%)")
    second[5].legend(loc="lower left", frameon=False)
    second[6].set_title("Independent jitter")
    second[7].set_title("Group jitter")
    if standalone:
        second[8].set_title("Independent jitter")
        last[0].set_title("Group jitter")
    for axis in (first[7], first[8], second[0]):
        axis.set_xlabel("I neurons")
        axis.set_xticks([1, 8, 32, 128, 256], ["1", "8", "32", "128", "256"])
        axis.tick_params(axis="x", labelrotation=45)
    # Full numeric labels are retained by the standalone export; this view uses the curve.
    for note in list(first[8].texts):
        note.remove()
    import textwrap

    for fig in figures:
        for axis in fig.axes:
            for label in (axis.xaxis.label, axis.yaxis.label):
                value = label.get_text()
                if "$" not in value:
                    label.set_text(textwrap.fill(value, width=24))


def _draw_packed_stream(last, figures, data, standalone):
    # Combine the compact raster on one neuron scale, matching F2.
    last[1].axis("off")
    last[1].set_zorder(10)
    compact = not standalone
    ratios = (2.0, 1.4, 0.85) if compact else (1.1, 1.4, 1.4, 1.5)
    nested = (
        last[1]
        .get_subplotspec()
        .subgridspec(len(ratios), 1, height_ratios=ratios, hspace=0 if compact else 0.3)
    )
    stream_axes = [figures[2].add_subplot(nested[i]) for i in range(len(ratios))]
    if compact:
        # Drawing arguments remain images/raster/counts; images anchor the bottom.
        stream_axes = [stream_axes[2], stream_axes[1], stream_axes[0]]
    stream = data["figure10"]
    existing_axes = set(figures[2].axes)
    _draw_stream_example(stream["stream"], stream_axes, compact=compact)
    if compact:
        stream_axes[-1].set_xlabel("")
        stream_axes[-1].tick_params(axis="x", bottom=False, labelbottom=False)
        digit_axis = stream_axes[0]
        digit_axis.set_axis_on()
        digit_axis.set_yticks([])
        digit_axis.set_xlabel("Time (ms)")
        digit_axis.set_xticks((0, 200, 400, 600))
        for axis in stream_axes:
            # Adjacent backgrounds must not cover half of a shared border stroke.
            axis.patch.set_visible(False)
            axis.spines[:].set_visible(True)
            axis.spines[:].set_edgecolor(theme.INK_BLACK)
            for boundary in (
                np.asarray(stream["stream"]["boundaries"])[1:-1]
                * stream["stream"]["dt_ms"]
            ):
                axis.axvline(boundary, color=theme.INK_BLACK, lw=0.8, gid="stream-grid")
        # Draw each shared row division once, matching the outer frame.
        for axis in (stream_axes[-1], stream_axes[1]):
            axis.spines["bottom"].set_gid("stream-grid")
        for axis in (stream_axes[1], stream_axes[0]):
            axis.spines["top"].set_visible(False)
    stream_axes[-1].set_ylabel("Softmax" if compact else "Count share")
    # Duration/rate pairs remain explicit in the caption; avoid overlapping them
    # above the short digit intervals in the compact composite.
    for note in list(stream_axes[0].texts):
        if "Hz" in note.get_text():
            note.remove()
    for axis in stream_axes:
        axis.set_gid("stream-detail")
    # Mark thumbnail axes too; their images retain all original pixels.
    for axis in figures[2].axes:
        if axis not in existing_axes:
            axis.set_gid("stream-detail")
    stream_axes[-1].get_legend().remove()
    if not compact:
        stream_axes[-1].text(
            0.99,
            0.1,
            "True class / others",
            transform=stream_axes[-1].transAxes,
            ha="right",
            color=theme.GREY_MID,
        )
    for axis in stream_axes[1:]:
        axis.yaxis.labelpad = 1
    color_axis = last[2].inset_axes([1.04, 0, 0.04, 1])
    _draw_stream_accuracy(
        stream["summary"], last[2], color_axis, cmap="Greys" if compact else "Greys_r"
    )


def _draw_onset_maps_and_rasters(subplot, grid, cfg, standalone):
    raster_letters = ("D", "E", "F") if standalone else ("A", "B", "C")
    for index, (values, title, vmax, fmt, marked) in enumerate(turnon_map_panels(grid)):
        axis = subplot(0, index)
        draw_turnon_map(
            axis,
            values,
            title=title,
            vmax_color=300 if index < 2 else vmax,
            fmt=fmt,
            mark=marked,
            show_y=index == 0,
            mark_labels=raster_letters if marked else None,
            cell_fontsize=3.0,
            cfg=cfg,
        )
        for text in list(axis.texts):
            if text.get_text() not in raster_letters:
                text.remove()
        axis.set_title("", loc="center")
        axis.set_title(
            ("Rate (Hz; E)", "Rate (Hz; I)", "Rhythmicity")[index],
            fontsize=theme.SIZE_LABEL,
        )
        axis.set_xlabel("$W_{EI}$ (µS)")
        if index == 0:
            axis.set_ylabel("$W_{IE}$ (µS)")
        compact_map = axis.get_gid() == "coupling-heatmap"
        color_axis = axis.inset_axes(
            (0.25, 1.15, 0.75, 0.05) if compact_map else (1.04, 0, 0.045, 1),
            gid="coupling-colorbar" if compact_map else None,
        )
        colorbar = axis.figure.colorbar(
            axis.images[0],
            cax=color_axis,
            orientation="horizontal" if compact_map else "vertical",
        )
        colorbar.ax.tick_params(labelsize=theme.SIZE_TICK)
        if compact_map:
            color_axis.set_title(
                ("E rate (Hz)", "I rate (Hz)", "Rhythmicity")[index],
                loc="center",
                fontsize=7,
                pad=3,
            )
        if index < 2:
            colorbar.set_ticks(
                [0, 300] if compact_map else [0, 150, 300],
                labels=["0", "300+"] if compact_map else ["0", "150", "300+"],
            )
        else:
            colorbar.set_ticks(
                [0, 1] if compact_map else [0, 0.5, 1],
                labels=["0", "1"] if compact_map else ["0", "0.5", "1"],
            )
        if standalone:
            _label_panel(axis, "ABC"[index])
    for index, (label, wei_index, wie_index) in enumerate(turnon_points(cfg)):
        axis = subplot(1, index)
        draw_turnon_raster(
            axis,
            grid[wie_index][wei_index],
            label=label,
            wei_i=wei_index,
            wie_i=wie_index,
            show_label=False,
            cfg=cfg,
        )
        axis.set_title(
            ("Loop off", "Intermediate", "Strong coupling")[index],
            fontsize=theme.SIZE_LABEL,
        )
        cell = grid[wie_index][wei_index]
        n_e = cell["e"].shape[1]
        n_i = 0 if cell["i"] is None else cell["i"].shape[1]
        axis.set_yticks((n_e / 2, n_e + n_i / 2), ("E", "I"))
        if standalone:
            _label_panel(axis, raster_letters[index])


def _place_rate_targets(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for axis in fig.axes:
        legend = axis.get_legend()
        placed = [legend.get_window_extent(renderer)] if legend is not None else []
        for note in axis.texts:
            if note.get_gid() != "rate-target":
                continue
            candidates = [
                (dx, dy)
                for dy in (10, -14, 24, -28, 38, -42)
                for dx in (8, -8, 24, -24)
            ]
            best, best_score = None, float("inf")
            for dx, dy in candidates:
                note.set_position((dx, dy))
                note.set_ha("left" if dx > 0 else "right")
                note.set_va("bottom" if dy > 0 else "top")
                note.update_positions(renderer)
                box = Text.get_window_extent(note, renderer).expanded(1.15, 1.15)
                overflow = (
                    max(0, axis.bbox.x0 - box.x0)
                    + max(0, box.x1 - axis.bbox.x1)
                    + max(0, axis.bbox.y0 - box.y0)
                    + max(0, box.y1 - axis.bbox.y1)
                )
                score = (
                    (1e9 if overflow > 0 else 0)
                    + 10000 * sum(box.overlaps(other) for other in placed)
                    + 100 * overflow
                    + abs(dx)
                    + abs(dy)
                )
                if score < best_score:
                    best, best_score = (dx, dy), score
            note.set_position(best)
            note.set_ha("left" if best[0] > 0 else "right")
            note.set_va("bottom" if best[1] > 0 else "top")
            note.update_positions(renderer)
            placed.append(Text.get_window_extent(note, renderer).expanded(1.15, 1.15))


def _style_loop_axes(fig):
    for axis in fig.axes:
        if axis.get_gid() == "F18":
            for note in axis.get_legend().get_texts():
                note.set_fontsize(9)
            companions = [
                other
                for other in fig.axes
                if other.get_shared_x_axes().joined(axis, other)
            ]
            (rate,) = [
                child
                for child in axis.child_axes
                if child.get_gid() == "loop-rate-inset"
            ]
            for other in [*companions, rate]:
                other.tick_params(
                    labelsize=7.5, length=2, width=0.8, pad=2, direction="out"
                )
                other.xaxis.label.set_fontsize(8)
                if other is rate:
                    other.xaxis.label.set_fontsize(11)
                other.yaxis.label.set_fontsize(8)
                for spine in other.spines.values():
                    spine.set_linewidth(0.8)
                for line in other.lines:
                    line.set_linewidth(0.9)
                    line.set_markersize(3)
                legend = other.get_legend()
                if legend is not None:
                    for note in legend.get_texts():
                        note.set_fontsize(9)
                    for handle in legend.legend_handles:
                        handle.set_linewidth(0.9)
                        handle.set_markersize(3)


def _style_curve_inset(axis):
    if axis.get_gid() in (
        "amplitude-inset",
        "decision-inset",
        "cycle-fractions-inset",
        "frequency-inset",
        "timestep-inset",
    ):
        axis.tick_params(labelsize=INSET_TEXT_PT, length=1.5, pad=1)
        if axis.get_gid() == "timestep-inset":
            axis.tick_params(axis="x", pad=5)
        if axis.get_gid() == "decision-inset":
            axis.tick_params(direction="out", pad=2)
        for label in (axis.xaxis.label, axis.yaxis.label):
            label.set_fontsize(INSET_TEXT_PT)
        if axis.get_gid() in ("cycle-fractions-inset", "frequency-inset"):
            for note in axis.findobj(Text):
                note.set_fontsize(INSET_TEXT_PT)
        if axis.get_gid() in ("frequency-inset", "cycle-fractions-inset"):
            legend = axis.get_legend()
            for note in legend.get_texts():
                note.set_fontsize(5.5)
            for handle in legend.legend_handles:
                handle.set_markersize(2.2)
                handle.set_linewidth(0.7)
        for line in axis.lines:
            line.set_linewidth(0.7)
            line.set_markersize(2.2)
        for spine in axis.spines.values():
            spine.set_linewidth(0.5)


def _style_map_scales(axis):
    if axis.get_gid() == "coupling-heatmap":
        axis.tick_params(labelsize=7.5, length=3, width=0.8, pad=2, direction="out")
        axis.xaxis.label.set_fontsize(8)
        axis.yaxis.label.set_fontsize(8)
        axis._left_title.set_fontsize(7)
        axis.set_aspect("auto")
        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
    if axis.get_gid() == "coupling-colorbar":
        axis.title.set_fontsize(7)
        axis.tick_params(
            axis="x",
            labelsize=5.5,
            bottom=True,
            labelbottom=True,
            length=1.5,
            width=0.5,
            pad=1,
            direction="out",
        )
        for spine in axis.spines.values():
            spine.set_linewidth(0.5)
    if axis.get_gid() == "frontier-colorbar":
        for note in axis.findobj(Text):
            note.set_fontsize(INSET_TEXT_PT)
        axis.tick_params(
            axis="y",
            which="major",
            right=True,
            left=False,
            labelright=True,
            labelleft=False,
            direction="out",
            labelsize=INSET_TEXT_PT,
            length=2,
            width=0.5,
            pad=2,
        )
        axis.title.set_fontsize(5.5)
        for spine in axis.spines.values():
            spine.set_linewidth(0.5)
    if axis.get_gid() == "hopf-drive-colorbar":
        axis.tick_params(labelsize=5.5, length=1.5, pad=1)
        axis.xaxis.label.set_fontsize(INSET_TEXT_PT)
        for spine in axis.spines.values():
            spine.set_linewidth(0.5)


def _style_stream_details(fig):
    for axis in fig.findobj(Axes):
        for note in axis.texts:
            if note.get_gid() == "decision-value":
                note.set_fontsize(7)
        if axis.get_gid() == "stream-detail":
            if fig.get_gid() != "two-grid":
                for item in axis.findobj(Text):
                    item.set_fontsize(INSET_TEXT_PT)
                axis.tick_params(labelsize=INSET_TEXT_PT, length=2, pad=2)
            for line in axis.lines:
                if (
                    line.get_gid() == "stream-count-true"
                    or line.get_gid() == "stream-count-other"
                ):
                    line.set_linewidth(0.9)
                elif line.get_gid() == "stream-grid":
                    line.set_linewidth(0.8)
            for spine in axis.spines.values():
                if spine.get_gid() == "stream-grid":
                    spine.set_linewidth(0.8)


def _style_model_keys(fig):
    for axis in fig.axes:
        for note in axis.texts:
            if note.get_gid() == "training-accuracy":
                note.set_fontsize(INSET_TEXT_PT)
    for axis in fig.axes:
        for line in axis.lines:
            if line.get_gid() == "loop-secondary":
                line.set_linewidth(0.9)
                line.set_markersize(3)
        legend = axis.get_legend()
        if legend is not None and legend.get_gid() in (
            "input-response-legend",
            "jitter-legend",
        ):
            for note in legend.get_texts():
                note.set_fontsize(7)
            for handle in legend.legend_handles:
                handle.set_markersize(3)
                handle.set_linewidth(0.9)
        if legend is not None and legend.get_gid() in (
            "perturbation-legend",
            "decision-legend",
        ):
            for note in legend.get_texts():
                note.set_fontsize(6.5 if legend.get_gid() == "decision-legend" else 7)
        if legend is not None and legend.get_gid() == "loop-legend":
            for handle in legend.legend_handles:
                if handle.get_label() in {
                    "Accuracy",
                    "Rhythmicity",
                    "Rhythmicity (one image)",
                }:
                    handle.set_linewidth(0.9)
                    handle.set_markersize(3)


if __name__ == "__main__":
    main()
