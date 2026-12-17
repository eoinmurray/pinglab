"""Redraw manuscript figures and supporting plots from exp184's retained inputs.

Plot definitions are owned here. They adapt the original panel designs without
importing upstream experiment code or opening upstream rendered figures.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from pingstore.library import (
    PingstoreError,
    load_json,
    operation_lock,
    write_json_atomic,
)
from pingstore.live import read_stage, verify, workspace
from snnlab import viz

STYLE_DEFAULTS = {
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "savefig.dpi": 180,
    "svg.fonttype": "path",
    "xtick.direction": "out",
    "ytick.direction": "out",
}

ROOT = Path(__file__).resolve().parent
TOKENS = json.loads((ROOT / "assets/design.json").read_text())
COLORS = TOKENS["colors"]


@contextmanager
def style(profile="article"):
    """Apply local styling without leaking rcParams to other figures."""
    settings = TOKENS["figures"][profile]
    for path in (ROOT / "assets/fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(path))
    with mpl.rc_context(rc=STYLE_DEFAULTS):
        mpl.rcParams.update(
            {
                "font.family": [TOKENS["fonts"]["plot"], "STIXGeneral"],
                "mathtext.fontset": "cm",
                "font.size": settings["font_pt"],
                "figure.figsize": (settings["width_inches"], settings["height_inches"]),
                "figure.facecolor": COLORS["paper"],
                "axes.facecolor": COLORS["paper"],
                "text.color": COLORS["ink"],
                "axes.labelcolor": COLORS["ink"],
                "axes.edgecolor": COLORS["ink"],
                "xtick.color": COLORS["ink"],
                "ytick.color": COLORS["ink"],
                "axes.prop_cycle": mpl.cycler(
                    color=[COLORS[k] for k in ("ink", "red", "blue")]
                ),
            }
        )
        yield


INK_BLACK = COLORS["ink"]
DEEP_RED = COLORS["red"]
MUTED = COLORS["muted"]
GREY_DARK, GREY_MID, GREY_LIGHT, FAINT = "#3a3a3a", "#6a6a6a", "#a0a0a0", "#bbb"
SIZE_BASE = 9  # default text
SIZE_TITLE = 11  # plot title (bold)
SIZE_PANEL = 14  # panel letters (bold; must survive final figure scaling)
SIZE_LABEL = 11  # axis labels
SIZE_TICK = 9.5  # tick labels
SIZE_LEGEND = 9  # legend body
SIZE_ANNOTATION = 9  # in-plot annotations, secondary text

# Common export geometry and panel-heading weight, established by exp184.
FIGURE_WIDTH_IN = 240 / 25.4

PANEL_TITLE_WEIGHT = "bold"

# Paper / print profile. When PAPER_MODE is on, figures are rendered for
# a LaTeX manuscript (eLife class): smaller absolute fonts so type lands
# at print point sizes when a figure is included at its true width, thinner
# rules, and vector PDF output. Toggle with set_paper_mode() BEFORE the
# plotting code runs — it reassigns the SIZE_* ladder above (which the
# notebook plot functions read directly) and flips apply() into print rc.
PAPER_MODE = False
_SCREEN_SIZES = dict(
    BASE=9, TITLE=11, PANEL=14, LABEL=11, TICK=9.5, LEGEND=9, ANNOTATION=9, CAPTION=9
)
_PAPER_SIZES = dict(
    BASE=8.0,
    TITLE=8.5,
    PANEL=10.0,
    LABEL=8.0,
    TICK=7.0,
    LEGEND=7.0,
    ANNOTATION=6.5,
    CAPTION=6.5,
)


def set_paper_mode(on: bool = True) -> None:
    """Switch the typography ladder between screen and print. Reassigns the
    module-level SIZE_* tokens so notebook plot code (which reads them at call
    time) picks up the print sizes, and records the mode for apply()."""
    global PAPER_MODE, SIZE_BASE, SIZE_TITLE, SIZE_PANEL, SIZE_LABEL
    global SIZE_TICK, SIZE_LEGEND, SIZE_ANNOTATION, SIZE_CAPTION
    PAPER_MODE = on
    s = _PAPER_SIZES if on else _SCREEN_SIZES
    SIZE_BASE, SIZE_TITLE, SIZE_PANEL, SIZE_LABEL = (
        s["BASE"],
        s["TITLE"],
        s["PANEL"],
        s["LABEL"],
    )
    SIZE_TICK, SIZE_LEGEND = s["TICK"], s["LEGEND"]
    SIZE_ANNOTATION, SIZE_CAPTION = s["ANNOTATION"], s["CAPTION"]


def apply():
    mpl.rcParams.update(STYLE_DEFAULTS)
    mpl.rcParams.update(
        {
            "font.family": [TOKENS["fonts"]["plot"], "STIXGeneral"],
            "mathtext.fontset": "cm",
            "font.size": SIZE_BASE,
            "axes.titlesize": SIZE_TITLE,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": SIZE_LABEL,
            "xtick.labelsize": SIZE_TICK,
            "ytick.labelsize": SIZE_TICK,
            "legend.fontsize": SIZE_LEGEND,
            **dict.fromkeys(
                (
                    "axes.edgecolor",
                    "axes.labelcolor",
                    "xtick.color",
                    "ytick.color",
                    "text.color",
                ),
                INK_BLACK,
            ),
        }
    )


def standardize_artists(fig):
    """Normalize existing artists to the exp184 screen/export style.

    Use before saving to override per-panel typography and stroke sizes, and
    scale the canvas to 240 mm wide while preserving its aspect ratio. This
    deliberately uses screen sizes even if the panels were built in paper mode.
    Experiment-specific inset and annotation layout belongs in the caller.
    """
    from matplotlib.axes import Axes
    from matplotlib.text import Text

    width, height = fig.get_size_inches()
    target_width = FIGURE_WIDTH_IN
    fig.set_size_inches(target_width, height * target_width / width)
    for text in fig.findobj(Text):
        text.set_fontsize(_SCREEN_SIZES["ANNOTATION"])
    for text in fig.texts:
        if len(text.get_text()) == 1 and text.get_text().isupper():
            text.set_fontsize(_SCREEN_SIZES["PANEL"])
    for axis in fig.findobj(Axes):
        for label in (axis.xaxis.label, axis.yaxis.label):
            label.set_fontsize(_SCREEN_SIZES["LABEL"])
        for title in (axis.title, axis._left_title, axis._right_title):
            title.set_fontsize(_SCREEN_SIZES["LABEL"])
            title.set_fontweight("semibold")
            if title.get_gid() == "panel-title":
                title.set_fontsize(_SCREEN_SIZES["TITLE"])
                title.set_fontweight(PANEL_TITLE_WEIGHT)
        axis.tick_params(
            axis="both",
            which="major",
            labelsize=_SCREEN_SIZES["TICK"],
            width=0.8,
            length=3,
        )
        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
        for text in axis.texts:
            if text.get_zorder() == 100 and text.get_text().isalpha():
                text.set_fontsize(_SCREEN_SIZES["PANEL"])
                text.set_fontweight("bold")
        _standardize_strokes(axis)


def _standardize_strokes(axis):
    """Match data and legend strokes after per-panel overrides."""
    for line in axis.lines:
        if line.get_gid() == "decision-threshold":
            line.set_linewidth(0.5)
        elif line.get_linestyle() not in ("None", "none", "", " "):
            line.set_linewidth(1.4 if line.get_linestyle() == "-" else 1.0)
        if line.get_marker() not in ("None", "none", "", " ", "_", "|"):
            line.set_markersize(4)
    legend = axis.get_legend()
    if legend is not None:
        for handle in legend.legend_handles:
            if hasattr(handle, "set_markersize"):
                handle.set_markersize(4)
            if hasattr(handle, "set_linewidth"):
                handle.set_linewidth(1.4)


def despine(ax):
    """Hide the top and right spines, as in exp184."""
    ax.spines[["top", "right"]].set_visible(False)


def label_panel(ax, label: str, *, x: float = -0.08, y: float = 1.04):
    """Add one canonical uppercase panel label to a Matplotlib axes."""
    if not isinstance(label, str) or len(label) != 1 or not label.isalpha():
        raise ValueError("panel label must be one alphabetic character")
    return ax.text(
        x,
        y,
        label.upper(),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=SIZE_PANEL,
        fontweight="bold",
        color=INK_BLACK,
        clip_on=False,
        zorder=100,
    )


def label_panels(axes, labels=None) -> list:
    """Label a flat, row-major sequence of scientific panel axes."""
    axes = list(axes)
    if labels is None:

        def automatic_label(index: int) -> str:
            label = ""
            index += 1
            while index:
                index, remainder = divmod(index - 1, 26)
                label = chr(ord("A") + remainder) + label
            return label

        labels = [automatic_label(index) for index in range(len(axes))]
    else:
        labels = list(labels)
    if len(axes) != len(labels):
        raise ValueError("panel axes and labels must have the same length")
    artists = []
    for ax, label in zip(axes, labels, strict=True):
        if len(label) == 1:
            artists.append(label_panel(ax, label))
        else:
            artists.append(
                ax.text(
                    -0.08,
                    1.04,
                    label,
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=SIZE_PANEL,
                    fontweight="bold",
                    color=INK_BLACK,
                    clip_on=False,
                    zorder=100,
                )
            )
    return artists


FIGURES = (
    "overview_compound",
    "onset_super_compound",
    "results_compound",
    "loop_transfer_compound",
    "training_summary",
    "cycle_participation_compound",
    "perturbation_curves",
    "rhythm_compound",
    "dt_sweep",
    "continuous_stream_compound",
)
FORMATS = ("svg", "pdf", "png")
TAU_GRID_MS = (4.5, 6.0, 9.0, 12.0, 18.0, 27.0)


def load_coordinates(directory, *, json_name="coordinates.json"):
    used = set()
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:

        def unpack(value):
            if isinstance(value, dict) and set(value) == {"__array__"}:
                key = value["__array__"]
                if key not in archive:
                    raise PingstoreError(f"Missing coordinate array: {key}")
                result = archive[key].copy()
                if result.dtype.kind not in "biuf" or np.isinf(result).any():
                    raise PingstoreError(f"Invalid coordinate array: {key}")
                used.add(key)
                return result
            if value == {"__float__": "nan"}:
                return float("nan")
            if isinstance(value, dict):
                return {key: unpack(item) for key, item in value.items()}
            if isinstance(value, list):
                return [unpack(item) for item in value]
            if isinstance(value, float) and not math.isfinite(value):
                raise PingstoreError("Invalid coordinate scalar")
            return value

        result = unpack(load_json(directory / json_name))
        if used != set(archive.files):
            raise PingstoreError("Unreferenced coordinate arrays")
    return result


MODELS = ("coba", "ping")
MODEL_LABELS = {"coba": "Loop off", "ping": "Loop on"}
MODEL_COLORS = {
    "coba": INK_BLACK,
    "ping": DEEP_RED,
    "artificial": COLORS["blue"],
}
MODEL_MARKERS = {"coba": "s", "ping": "D", "artificial": "^"}
INSET_TEXT_PT = 6.5
TAU_GABA_REFERENCE_MS = 6.0
SHARED_TAU_GRID_MS = list(TAU_GRID_MS)

PANEL_TITLE_PT = SIZE_TITLE


def standardize_figure(fig):
    """Use one screen-readable type ladder at a common export width."""

    standardize_artists(fig)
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
    _place_rate_targets(fig)
    if fig.get_gid() == "two-grid":
        for axis in fig.axes:
            if axis.get_gid() == "F23":
                axis.tick_params(labelsize=8)
                for note in axis.texts:
                    note.set_fontsize(8)


def turnon_points(cfg):
    return [
        ("A", 0, 0),
        ("B", 2, 2),
        ("C", len(cfg["wei_mean"]) - 1, len(cfg["wie_mean"]) - 1),
    ]


PANEL_TITLES = {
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
}


def align_panel_titles(fig, stem):
    """Place every panel heading on the same baseline as its letter."""
    titles = PANEL_TITLES.get(stem)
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


def save_figure(fig, stem, formats=None):
    """Every manuscript figure has a vector, print and raster export."""
    stem = Path(stem).with_suffix("")
    align_panel_titles(fig, stem.name)
    standardize_figure(fig)
    svg_font = "path"
    for extension in FORMATS:
        with plt.rc_context({"savefig.bbox": None, "svg.fonttype": svg_font}):
            fig.savefig(
                stem.with_suffix("." + extension),
                dpi=300,
                facecolor="white",
                bbox_inches="tight",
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
    apply()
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
                fontsize=SIZE_LABEL,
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
        ax_r.scatter(t_ms[e_t], e_idx, s=1.0, c=INK_BLACK, marker=".", linewidths=0.5)
        if has_i:
            n_i = spk_i.shape[1]
            (i_idx, i_t) = np.where(spk_i.T)
            ax_r.scatter(
                t_ms[i_t],
                n_e + i_idx,
                s=1.0,
                c=DEEP_RED,
                marker=".",
                linewidths=0.5,
            )
            ax_r.axhline(n_e, color=GREY_MID, lw=0.6, alpha=0.6)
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
                fontsize=SIZE_ANNOTATION,
                color=MUTED,
            )
        ax_r.set_ylim(0, total)
        ax_r.set_xlim(0, T * dt)
        ax_r.set_xlabel("Time (ms)")
        if not include_arch:
            ax_r.set_title(titles[cell], loc="left", fontweight="semibold")
        despine(ax_r)
        (freqs, psd) = (spectra[cell]["frequency_hz"], spectra[cell]["density"])
        f_peak = peaks[cell]
        band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
        ax_psd.plot(freqs[band], psd[band], color=INK_BLACK, lw=1.4)
        ax_psd.set_xlim(band_hz)
        ax_psd.set_xlabel("Frequency (Hz)")
        ax_psd.set_ylabel("E PSD (a.u.)")
        despine(ax_psd)
        if has_i and f_peak is not None:
            ax_psd.axvline(f_peak, color=DEEP_RED, lw=0.9, ls="--", alpha=0.8)
            ax_psd.text(
                0.97,
                0.94,
                f"  $f_\\gamma$ = {f_peak:.1f} Hz",
                transform=ax_psd.transAxes,
                ha="right",
                va="top",
                fontsize=SIZE_LABEL - 1,
                color=DEEP_RED,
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
                fontsize=SIZE_LABEL - 1,
                color=GREY_MID,
                fontstyle="italic",
            )
        f = fi[cell]
        ax_fi.plot(
            f["in"], f["e"], color=INK_BLACK, marker="o", ms=3, lw=1.3, label="E"
        )
        ax_fi.plot(f["in"], f["i"], color=DEEP_RED, marker="s", ms=3, lw=1.3, label="I")
        cell_max = max(f["e"] + f["i"])
        ax_fi.set_ylim(0, max(cell_max * 1.08, 1.0))
        ax_fi.set_xlim(0, max(f["in"]))
        ax_fi.set_xlabel("Input rate (Hz)")
        ax_fi.set_ylabel("Rate (Hz)")
        despine(ax_fi)
        if col == 1:
            ax_fi.legend(frameon=False, fontsize=SIZE_LABEL - 2, loc="upper left")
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
    label_panels((*arch_axes, *raster_axes, *lower_axes))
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
        name="exp184_" + kind,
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
    with mpl.rc_context({"savefig.bbox": None}):
        return viz.resolve_diagram(
            diagram, layout=layout, theme=viz.DiagramTheme(secondary_size=13)
        )


def _draw_schematic(ax, kind):
    """Place SNNLab's annotated illustration above the unchanged scientific panels."""
    with TemporaryDirectory(prefix="exp023-diagram-") as temporary:
        path = Path(temporary) / "circuit.png"
        with mpl.rc_context({"savefig.bbox": None}):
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
        color=INK_BLACK,
        marker=".",
        linewidths=0,
    )
    if n_i > 0 and recording["i_t"].size:
        axis.scatter(
            recording["i_t"] * dt,
            recording["i_cell"] + n_e + gap,
            s=1.0,
            color=DEEP_RED,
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
            fontsize=SIZE_ANNOTATION,
            color=MUTED,
        )
    axis.set(xlim=(0, int(recording["T"]) * dt), xlabel="Time (ms)")
    axis.set_title(title, loc="left", fontsize=SIZE_LABEL, fontweight="semibold")
    axis.tick_params(axis="y", length=0)
    despine(axis)


def _artificial_raster(axis, data):
    cfg, recording = data["configuration"], data["raster"]
    n_e = cfg["n_e"]
    gap = max(8, n_e // 40)
    for key, offset, colour in (
        ("E_spikes", 0, INK_BLACK),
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
        fontsize=SIZE_LABEL,
        fontweight="semibold",
    )
    axis.tick_params(axis="y", length=0)
    despine(axis)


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
            color=GREY_MID,
            lw=0.8,
            ls="--",
            zorder=1,
        )
    else:
        axis.axvline(start, color=GREY_MID, lw=0.7, ls=":")
    axis.set(
        xlabel="Epoch",
        ylabel="Validation accuracy (%)",
        ylim=(0, 100),
    )
    axis.legend(fontsize=SIZE_LEGEND, frameon=False, loc="lower center")
    despine(axis)


def _artificial_frontier(axis, cases):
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
        ("coba", "Loop off", INK_BLACK, "s"),
        ("ping", "Loop on", DEEP_RED, "D"),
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
            color=colour,
            marker=marker,
            linestyle="-",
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
                    color=colour,
                    edgecolor=INK_BLACK,
                    linewidths=0.8,
                    zorder=5,
                )
            else:
                offset = offsets[model][target]
                axis.annotate(
                    f"{target:g}",
                    xy,
                    xytext=offset,
                    textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left",
                    va="bottom" if offset[1] > 0 else "top",
                    fontsize=SIZE_ANNOTATION,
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
        fontsize=SIZE_LEGEND,
        frameon=False,
        loc="lower right",
        title="★ unpenalised",
        title_fontsize=SIZE_ANNOTATION,
    )


def fig_results_compound(curves, rasters, artificial, timestep, out_path):
    """Three rasters above learning, rate-penalty and timestep comparisons."""
    apply()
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
    axes[5].set_title("Timestep", loc="left", fontsize=SIZE_LABEL)
    label_panels(axes)
    save_figure(fig, out_path)
    plt.close(fig)


def fig_loop_transfer_compound(points, rhythmicity, out_path, run_id, *, axis=None):
    """Accuracy/rhythmicity above E/I rates, sharing the bottom strength axis."""
    apply()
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
        markerfacecolor=INK_BLACK,
        color=INK_BLACK,
        label="Accuracy",
        gid="loop-secondary",
    )
    accuracy.fill_between(
        strengths,
        means - deviations,
        means + deviations,
        color=INK_BLACK,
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
    despine(accuracy)
    accuracy.spines["left"].set_linestyle("-")
    rhythm = accuracy.twinx()
    rhythm.set_position(accuracy.get_position())
    rhythm.plot(
        [row["ei_strength"] for row in rhythmicity],
        [np.nan if row["contrast"] is None else row["contrast"] for row in rhythmicity],
        color=GREY_MID,
        marker="^",
        ms=3,
        ls="-",
        lw=0.9,
        label="Rhythmicity (one image)",
        gid="loop-secondary",
    )
    rhythm.set(ylabel="Rhythmicity", ylim=(0, 1.05))
    rhythm.spines[["left", "top"]].set_visible(False)
    rhythm.spines["right"].set(visible=True, linestyle="-", color=GREY_MID)
    rhythm.tick_params(axis="y", colors=GREY_MID)
    rhythm.yaxis.label.set_color(GREY_MID)
    # The rate plot sits below the shared accuracy/rhythmicity plot.
    accuracy.set_zorder(rhythm.get_zorder() + 1)
    accuracy.patch.set_visible(False)
    rate = accuracy.inset_axes([0, -0.565 / 0.435, 1, 1], gid="loop-rate-inset")
    rate.sharex(accuracy)
    accuracy.tick_params(axis="x", bottom=False, labelbottom=False)
    rhythm.tick_params(axis="x", bottom=False, labelbottom=False)
    rate.set_facecolor("white")
    for key, sd_key, colour, marker, label in (
        ("hid_rate_hz", "hid_rate_hz_sd", INK_BLACK, "o", "E"),
        ("inh_rate_hz", "inh_rate_hz_sd", DEEP_RED, "s", "I"),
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
    despine(rate)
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
    set_paper_mode(True)
    apply()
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
            INK_BLACK,
            "o",
            "Activity",
            "Rate (Hz)",
            "E",
        ),
        (axes[0], "i_rate_hz", 0.18, DEEP_RED, "s", "Activity", "Rate (Hz)", "I"),
    ]:
        despine(axis)
        axis.set(xlim=(-0.5, 3.5), ylabel=ylabel)
        axis.set_xticks(x, ["Frozen", "Std.", "10%", "Zero"])
        axis.tick_params(axis="x", length=0, labelsize=SIZE_LABEL - 2)
        axis.set_title(title, loc="left", fontsize=SIZE_LABEL)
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
        fontsize=SIZE_LEGEND - 1,
        handlelength=1,
        handletextpad=0.4,
    )
    performance = axes[1]
    despine(performance)
    performance.set(
        xlim=(-0.08, 1.08),
        ylim=(84, 94),
        xlabel="Rhythmicity",
        ylabel="Test accuracy (%)",
    )
    performance.set_title("Training: performance", loc="left", fontsize=SIZE_LABEL)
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
            color=INK_BLACK,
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
            fontsize=SIZE_ANNOTATION,
        )
    if standalone:
        label_panels(axes)
        save_figure(fig, out_path)
        plt.close(fig)


def plot_perturbation_curves(
    data: dict, out_path: Path, run_id: str, *, axes=None
) -> None:
    """Plot saved across-seed means and sample-SD envelopes."""
    apply()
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
    ax_drop.set_xlabel("Spike-deletion probability (%)", fontsize=SIZE_LABEL)
    ax_drop.set_title(
        "Drop — Bernoulli deletion", fontsize=SIZE_LABEL, loc="left", pad=4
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
            fontsize=SIZE_LABEL,
        )
        ax_add.set_title(
            "Add — Bernoulli insertion", fontsize=SIZE_LABEL, loc="left", pad=4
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
        ax_add.set_xlabel("Nominal added rate (Hz / neuron)", fontsize=SIZE_LABEL)
        ax_add.set_title(
            "Add — Bernoulli insertion", fontsize=SIZE_LABEL, loc="left", pad=4
        )
    for ax in axes:
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=SIZE_TICK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
        ax.grid(True, axis="y", alpha=0.15, linewidth=0.5)
    ax_drop.set_ylabel("Test accuracy (%)", fontsize=SIZE_LABEL)
    (legend_handles, legend_labels) = ax_add.get_legend_handles_labels()
    legend_handles.append(
        Patch(facecolor=INK_BLACK, edgecolor="none", alpha=0.15, label="±1 SD band")
    )
    legend_labels.append("±1 SD band")
    ax_add.legend(
        legend_handles,
        legend_labels,
        loc="upper right",
        fontsize=SIZE_LEGEND,
        frameon=False,
    )
    if standalone:
        label_panels(axes)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path)
        plt.close(fig)


def _compound_raster_panel(ax, s: dict, title: str) -> None:
    """One raster panel — E (black) below, I (red) above."""
    (n_e, n_i, gap) = (s["e"].shape[1], s["i"].shape[1], 6)
    T = s["e"].shape[0]
    t_axis = np.arange(T) * s["dt"]
    (e_t, e_n) = np.where(s["e"])
    (i_t, i_n) = np.where(s["i"])
    ax.scatter(t_axis[e_t], e_n, s=1.5, c=INK_BLACK, marker=".", linewidths=0.4)
    ax.scatter(
        t_axis[i_t],
        i_n + n_e + gap,
        s=1.5,
        c=DEEP_RED,
        marker=".",
        linewidths=0.4,
    )
    ax.set_ylim(-2, n_e + n_i + gap + 2)
    ax.set_yticks([n_e / 2, n_e + gap + n_i / 2])
    ax.set_yticklabels(["E", "I"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, s["t_ms"])
    ax.set_title(title, fontsize=SIZE_LABEL)
    despine(ax)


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
    ax.plot(sig, e_means, marker="o", ms=3, lw=1.4, color=INK_BLACK, label="E rate")
    ax.plot(
        sig,
        i_means,
        marker="s",
        ms=3,
        lw=1.4,
        color=DEEP_RED,
        ls="-",
        label="realised I",
    )
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=SIZE_LABEL)
    ax.set_ylabel("Firing rate (Hz)", color=INK_BLACK, fontsize=SIZE_LABEL)
    ax.tick_params(axis="y", labelcolor=INK_BLACK)
    ax.set_title(title, fontsize=SIZE_LABEL)
    ax_acc = ax.twinx()
    ax_acc.plot(
        sig, a_means, marker="s", ms=3, lw=1.4, color=GREY_MID, label="accuracy"
    )
    ax_acc.set_ylabel("Test accuracy (%)", color=GREY_MID, fontsize=SIZE_LABEL)
    ax_acc.tick_params(axis="y", labelcolor=GREY_MID)
    ax_acc.set_ylim(0, 100)
    ax.spines["top"].set_visible(False)
    ax_acc.spines["top"].set_visible(False)
    if accuracy_dashed:
        ax_acc.lines[0].set(
            color=INK_BLACK,
            linestyle="--",
            markerfacecolor="white",
            markeredgecolor=INK_BLACK,
        )
        ax_acc.yaxis.label.set_color(INK_BLACK)
        ax_acc.tick_params(axis="y", colors=INK_BLACK)
        ax.spines["right"].set_visible(False)
        ax_acc.spines["left"].set_visible(False)
        ax_acc.spines["right"].set(color=INK_BLACK, linestyle="--", visible=True)
    (h_rate, l_rate) = ax.get_legend_handles_labels()
    (h_acc, l_acc) = ax_acc.get_legend_handles_labels()
    ax.legend(
        h_rate + h_acc,
        l_rate + l_acc,
        loc=legend_loc,
        frameon=False,
        fontsize=SIZE_ANNOTATION,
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
    apply()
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
        fontsize=SIZE_BASE,
    )
    for ax in axes[0]:
        ax.set_xlabel("Time (ms)")
    label_panels(axes.flat)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=1.5, w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg",))
    plt.close(fig)
    plt.rcParams["savefig.bbox"] = prev_bbox


def plot_dt_sweep(
    rows: list[dict], out_path: Path, *, axis=None, accuracy_left=False
) -> None:
    """E rate (left axis) and accuracy (right axis) vs Δt (log)."""
    standalone = axis is None
    if standalone:
        apply()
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
        color=INK_BLACK,
        capsize=3,
        label="E rate (Hz)",
        linestyle="-",
        markerfacecolor=INK_BLACK,
    )
    ax_rate.set_xscale("log")
    ax_rate.set_xlabel("Δt (ms)", fontsize=SIZE_LABEL)
    ax_rate.set_ylabel(
        "Hidden E rate (Hz)" if standalone else "E rate (Hz)",
        fontsize=SIZE_LABEL,
        color=INK_BLACK,
    )
    ax_rate.tick_params(axis="y", labelcolor=INK_BLACK)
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
        color=INK_BLACK if accuracy_left else DEEP_RED,
        capsize=3,
        label="Test accuracy (%)",
        linestyle="--",
        markerfacecolor="white",
    )
    ax_acc.set_ylabel(
        "Accuracy (%)"
        if ax_rate.get_gid() == "timestep-inset"
        else "Test accuracy (%)",
        fontsize=SIZE_LABEL,
        color=INK_BLACK if accuracy_left else DEEP_RED,
    )
    ax_acc.tick_params(axis="y", labelcolor=INK_BLACK if accuracy_left else DEEP_RED)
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


def _draw_stream_example(stream, axes):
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
        thumbnail_axis.add_patch(
            Rectangle(
                (start, 0),
                stop - start,
                0.56,
                fill=False,
                edgecolor=INK_BLACK,
                linewidth=0.6,
                clip_on=False,
            )
        )
        box = thumbnail_axis.get_position()
        side = min(
            box.height * fig.get_figheight() * 0.5,
            (stop - start) / total_ms * box.width * fig.get_figwidth() * 0.82,
        )
        (width, height) = (side / fig.get_figwidth(), side / fig.get_figheight())
        center = box.x0 + (start + stop) / 2 / total_ms * box.width
        inset = fig.add_axes(
            (center - width / 2, box.y0 + box.height * 0.03, width, height)
        )
        inset.imshow(
            np.asarray(stream["pixels"])[index].reshape(28, 28),
            cmap="Greys",
            interpolation="nearest",
            alpha=_rate_alpha(rate, rates),
        )
        inset.axis("off")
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
    for axis, key, count, color, label in (
        (axes[1], "spikes_i", stream["spikes_i"].shape[1], DEEP_RED, "I neuron"),
        (axes[2], "spikes_e", stream["spikes_e"].shape[1], INK_BLACK, "E neuron"),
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
        evidence_axis.plot(
            time_ms[start:stop],
            shares[start:stop],
            color=GREY_LIGHT,
            lw=0.45,
            gid="stream-count-other",
        )
        evidence_axis.plot(
            time_ms[start:stop],
            shares[start:stop, stream["labels"][index]],
            color=DEEP_RED,
            lw=1.2,
            gid="stream-count-true",
        )
    evidence_axis.set(xlabel="Time (ms)", ylabel="Softmax count share", ylim=(0, 1.02))
    evidence_axis.set_yticks((0, 0.5, 1), ("0", "0.5", "1"))
    from matplotlib.lines import Line2D

    evidence_axis.legend(
        handles=[
            Line2D([], [], color=DEEP_RED, lw=1.2, label="True class"),
            Line2D([], [], color=GREY_LIGHT, lw=1.2, label="Other classes"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7,
        borderaxespad=0,
    )
    evidence_axis.axhline(0.5, color=GREY_LIGHT, lw=0.4, ls="--")
    for axis in axes[1:]:
        axis.set_xlim(0, total_ms)
        axis.spines[["top", "right"]].set_visible(False)
        for boundary in boundaries[1:-1]:
            axis.axvline(boundary, color=GREY_MID, lw=0.45, ls=":")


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
            color="white" if image.to_rgba(value)[0] < 0.48 else INK_BLACK,
        )
    colorbar = fig.colorbar(image, cax=color_axis, ticks=(0, 50, 100))
    colorbar.ax.set_title("%", fontsize=7, pad=5)


def plot_continuous_stream_compound(
    stream: dict[str, Any], rows: dict[str, Any], output_stem: Path
) -> None:
    """Render saved evidence on one 180 × 120 mm canvas, without image crops."""
    apply()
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
                -0.005 if axis in axes else 0.655,
                box.y1,
                label,
                fontsize=10,
                weight="bold",
                va="top",
            )
        save_figure(fig, output_stem)
        plt.close(fig)


def _label_panel(axis, label, *, y=1.04):
    return label_panel(axis, label, x=-0.08, y=y)


def build_onset_super_compound(
    grid, results, hopf, sweep, mf, meas, out_path, cfg, *, axes=None
):
    """Combine the exp054 coupling map with its retained onset comparison."""
    previous_paper_mode = PAPER_MODE
    set_paper_mode(True)
    apply()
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
            edgecolors=COLORS["blue"],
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
    colorbar.set_label("$I_\\text{ext}$ (nA)", fontsize=SIZE_TICK, labelpad=2)
    colorbar.ax.tick_params(labelsize=SIZE_TICK)
    if standalone or compact_colorbar:
        colorbar.ax.xaxis.set_label_position("top")
    eigen_axis.set_xlabel("Re$(\\lambda)$ (ms$^{-1}$)", fontsize=SIZE_LABEL)
    eigen_axis.set_ylabel("Im$(\\lambda)$ (ms$^{-1}$)", fontsize=SIZE_LABEL)
    eigen_axis.set_title(
        "Hopf crossing", loc="left", fontsize=SIZE_LABEL, fontweight="semibold"
    )
    if standalone:
        _label_panel(eigen_axis, "G")
    despine(eigen_axis)
    amplitude_axis = subplot(2, 1)
    inset = amplitude_axis.get_gid() == "amplitude-inset"
    scale = 1000 if inset else 1  # Convert inverse milliseconds to Hz in the inset.
    amplitude_axis.plot(
        [row["I_ext"] for row in sweep["up"]],
        [scale * row["amp"] for row in sweep["up"]],
        "o-",
        color=INK_BLACK,
        lw=1.2,
        ms=4,
        label="drive ↑",
    )
    amplitude_axis.plot(
        [row["I_ext"] for row in sweep["down"]],
        [scale * row["amp"] for row in sweep["down"]],
        "s--",
        color=DEEP_RED,
        lw=1.0,
        ms=4,
        markerfacecolor="none",
        label="drive ↓",
    )
    if standalone:
        amplitude_axis.axvline(hopf["I_ext_star"], color=MUTED, lw=0.6, ls=":")
    if inset:
        # Both curves retain every sample. Stagger symbols where the sweeps coincide.
        amplitude_axis.lines[0].set_markevery((0, 4))
        amplitude_axis.lines[1].set_markevery((2, 4))
        amplitude_axis.set(xticks=[0.5, 0.8, 1.1], yticks=[0, 4, 8])
        amplitude_axis.set_xlabel("Drive (nA)", labelpad=0)
        amplitude_axis.set_ylabel("E amp. (Hz)", labelpad=0)
    else:
        amplitude_axis.set_xlabel("$I_\\text{ext}$ (nA)", fontsize=SIZE_LABEL)
        amplitude_axis.set_ylabel("E amplitude (ms$^{-1}$)", fontsize=SIZE_LABEL)
        amplitude_axis.set_title(
            "Mean-field amplitude",
            loc="left",
            fontsize=SIZE_LABEL,
            fontweight="semibold",
        )
        amplitude_axis.legend(fontsize=SIZE_LEGEND, frameon=False, loc="lower right")
    if standalone:
        _label_panel(amplitude_axis, "H")
    despine(amplitude_axis)
    frequency_axis = subplot(2, 2)
    decay = [row["tau_gaba_ms"] for row in mf if row["f_star_Hz"] is not None]
    frequency = [row["f_star_Hz"] for row in mf if row["f_star_Hz"] is not None]
    frequency_axis.plot(
        decay, frequency, "o-", color=INK_BLACK, lw=1.4, label="mean-field"
    )
    if meas:
        measured_decay = sorted(meas)
        frequency_axis.plot(
            measured_decay,
            [meas[value] for value in measured_decay],
            "s--",
            color=INK_BLACK if not standalone else DEEP_RED,
            lw=1.3,
            label="Spiking simulation",
        )
    frequency_axis.set_xlabel("$\\tau_\\text{GABA}$ (ms)", fontsize=SIZE_LABEL)
    frequency_axis.set_ylabel("Frequency (Hz)", fontsize=SIZE_LABEL)
    frequency_axis.set_title(
        "Frequency comparison",
        loc="left",
        fontsize=SIZE_LABEL,
        fontweight="semibold",
    )
    frequency_axis.legend(fontsize=SIZE_LEGEND, frameon=False, loc="upper right")
    if standalone:
        _label_panel(frequency_axis, "I")
    despine(frequency_axis)
    if standalone:
        save_figure(fig, out_path, formats=("svg", "pdf"))
        plt.close(fig)
    set_paper_mode(previous_paper_mode)
    apply()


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
        raise PingstoreError("exp184 requires the exact shared inhibitory-decay grid")
    mean_field = [
        {"tau_gaba_ms": tau, "f_star_Hz": frequency_by_tau[tau]}
        for tau in SHARED_TAU_GRID_MS
    ]
    return (results, hopf, sweep, mean_field)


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
    previous_paper_mode = PAPER_MODE
    set_paper_mode(True)
    apply()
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
            axis.set_xlabel("Spectral $f_\\mathrm{peak}$ (Hz)", fontsize=SIZE_LABEL)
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
            "Equal-network\nmean fraction", fontsize=SIZE_LABEL, color="black"
        )
        fig.text(
            0.54,
            0.045,
            "Spikes per neuron–cycle",
            ha="center",
            fontsize=SIZE_LABEL,
            color="black",
        )
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.14, top=0.94)
        save_figure(fig, output_stem, formats=("svg", "pdf"))
    finally:
        plt.close(fig)
        set_paper_mode(previous_paper_mode)
        apply()


def plot_quantitative_law(
    rows: list[dict], fit: dict, out_path: Path, *, axes=None
) -> None:
    """Seed-mean E rate and accuracy versus gamma frequency, with the saved affine fit."""
    apply()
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
            color=INK_BLACK,
            capsize=3 if standalone else 2,
            label=f"τ_GABA = {tau:g} ms"
            if standalone and tau == TAU_GABA_REFERENCE_MS
            else None,
        )
        ax_rate.annotate(
            f" {tau:g} ms",
            (fg_mu, er_mu),
            fontsize=SIZE_ANNOTATION,
            color=MUTED,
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
            color=INK_BLACK,
            capsize=3 if standalone else 2,
        )
    fg_arr = np.array(f_gammas)
    (p_fit, a_fit, r2) = (fit["p_affine"], fit["a_affine"], fit["r2_affine"])
    if p_fit is not None:
        xs = np.linspace(0, fg_arr.max() * 1.1, 200)
        ax_rate.plot(
            xs,
            p_fit * xs + a_fit,
            color=DEEP_RED,
            lw=1.2,
            ls="--",
            label="$r_E = a + p · f_γ$"
            + ("  " if standalone else "\n")
            + f"(a = {a_fit:.2f} Hz, p = {p_fit:.3f},"
            + (" " if standalone else "\n")
            + f"R² = {r2:.3f})",
        )
    ax_rate.set_ylabel("Hidden E rate (Hz)", fontsize=SIZE_LABEL)
    ax_acc.set_ylabel("Test accuracy (%)", fontsize=SIZE_LABEL)
    if standalone:
        ax_acc.set_xlabel(
            "Measured $f_γ$ (Hz) — peak of trained-network population PSD",
            fontsize=SIZE_LABEL,
        )
    else:
        for ax in axes:
            ax.set_xlabel("Measured $f_γ$ (Hz)", fontsize=SIZE_LABEL)
    ax_acc.set_ylim(0, 100)
    ax_acc.axhline(10.0, color=GREY_MID, lw=0.5, ls=":", alpha=0.6)
    for ax in (ax_rate, ax_acc):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=SIZE_TICK)
    if not standalone:
        ax_rate.margins(x=0.15, y=0.35)
        ax_acc.set_xlim(ax_rate.get_xlim())
    if not standalone:
        ax_rate.set_ylim(bottom=0)
        for line in ax_rate.lines:
            if line.get_label().startswith("$r_E"):
                line.set_label("Affine fit")
    ax_rate.legend(fontsize=SIZE_LEGEND, frameon=False, loc="upper left")
    label_panels((ax_rate, ax_acc))
    if standalone:
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, out_path)
        plt.close(fig)


def plot_equal_network_distribution(
    per_tau: dict, out_path: Path, *, axes=None, panel_labels=None
) -> None:
    """Plot equal-network means in one monochrome row."""
    apply()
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
            fontsize=SIZE_TITLE,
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
            fontsize=SIZE_PANEL,
            fontweight="bold",
            color="black",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_color("black")
        ax.tick_params(colors="black", labelsize=SIZE_LABEL)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.grid(False)
    if standalone:
        fig.supxlabel("Spikes per neuron–cycle", fontsize=SIZE_LABEL, color="black")
        fig.supylabel(
            "Equal-network\nmean fraction", fontsize=SIZE_LABEL, color="black"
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
    return [
        (e, "Firing rate (Hz; E)", 300, "{:.0f}", False),
        (i, "Firing rate (Hz; edge clipped; I)", 300, "{:.0f}", False),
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
    sample-point markers). mark_labels overrides the circle letters
    (the super-compound relabels them D/E/F to match its raster panel letters).
    cell_fontsize scales the per-cell value labels down for the small super-compound
    panels, where the default (tuned for Figure 1's wider maps) would overlap."""
    ax.imshow(
        vals, origin="lower", aspect="equal", cmap="Greys", vmin=0.0, vmax=vmax_color
    )
    xt = range(0, len(cfg["wei_mean"]), 2)
    ax.set_xticks(list(xt))
    ax.set_xticklabels(
        [f"{cfg['wei_mean'][t]:.1f}" for t in xt], fontsize=SIZE_TICK - 1
    )
    if show_y:
        yt = range(0, len(cfg["wie_mean"]), 2)
        ax.set_yticks(list(yt))
        ax.set_yticklabels(
            [f"{cfg['wie_mean'][t]:.1f}" for t in yt], fontsize=SIZE_TICK - 1
        )
        ax.set_ylabel("W_IE mean (μS)", fontsize=SIZE_LABEL)
    else:
        ax.set_yticks([])
    ax.set_xlabel("W_EI mean (μS)", fontsize=SIZE_LABEL)
    ax.set_title(title, loc="center", fontsize=SIZE_LABEL - 1, fontweight="semibold")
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
                    color="white" if frac > 0.55 else INK_BLACK,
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
                fontsize=SIZE_TICK,
                fontweight="bold",
                color=INK_BLACK,
                clip_on=False,
                bbox={
                    "boxstyle": "circle,pad=0.3",
                    "facecolor": "white",
                    "edgecolor": INK_BLACK,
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
    ax.scatter(t_ms[e_t], e_idx, s=0.5, c=INK_BLACK, marker=".", linewidths=0.35)
    total = n_e
    if cell["i"] is not None:
        ii = cell["i"]
        n_i = ii.shape[1]
        (i_idx, i_t) = np.where(ii.T)
        ax.scatter(
            t_ms[i_t], n_e + i_idx, s=0.5, c=DEEP_RED, marker=".", linewidths=0.35
        )
        ax.axhline(n_e, color=GREY_MID, lw=0.5, alpha=0.6)
        total = n_e + n_i
    ax.set_ylim(0, total)
    ax.set_xlim(0, cfg["display_window_ms"])
    ax.set_yticks([])
    prefix = f"{label}   " if show_label else ""
    ax.set_title(
        f"{prefix}W_EI={cfg['wei_mean'][wei_i]:.1f}, W_IE={cfg['wie_mean'][wie_i]:.1f}   contrast={cell['contrast']:.2f}",
        loc="left",
        fontsize=SIZE_TICK - 1,
    )
    ax.set_xlabel("Time (ms)", fontsize=SIZE_LABEL)
    despine(ax)


# Width / height of each complete plotting cell.
# The shorter axes reserve space for circuit diagrams, legends or colour scales.


def read_evidence(analysis, compute):
    cfg = analysis.details["execution"]["configuration"]
    selection = load_json(compute.file("selection.json"))
    sources = {key: value["run_id"] for key, value in selection.items()}
    if (
        cfg["schema"] != "exp184.recipe/v1"
        or cfg != compute.details["execution"]["configuration"]
        or sources != cfg["sources"]
        or len(sources) != 13
    ):
        raise PingstoreError("Unexpected analysis sources")
    dependencies = {
        key: value["run_id"] for key, value in analysis.details["inputs"].items()
    }
    if dependencies.pop("compute") != compute.run_id or any(
        dependencies.pop(k, None) != v for k, v in sources.items()
    ):
        raise PingstoreError("Analysis inputs differ from selection")
    if (
        len(dependencies) != 12
        or set(dependencies) != set(dependencies.values())
        or not all(v.endswith("-compute") for v in dependencies)
    ):
        raise PingstoreError("Unexpected compute inputs")
    data = load_coordinates(analysis.export)
    if data.get("schema") != "exp184.coordinates/v1" or set(data) != {
        "schema",
        *[f"figure{i:02d}" for i in range(1, 11)],
    }:
        raise PingstoreError("Incomplete manuscript figure coordinates")
    numbers = load_json(analysis.file("numbers.json"))
    if numbers.get("schema") != "exp184.sources/v1" or numbers.get("sources") != {
        key: {"run_id": value} for key, value in sources.items()
    }:
        raise PingstoreError("Manuscript source manifest differs from configuration")
    if (
        numbers["native_evidence"]["compute"]
        != selection["exp025"]["inputs"]["frontier_compute"]
        or numbers["native_evidence"]["compute"]["run_id"] not in dependencies
    ):
        raise PingstoreError(
            "Parameter source differs from the selected classifier analysis"
        )
    return data, sources, sorted(dependencies)


def bind_article(content, data, numbers):
    """Format saved observations and recorded classifier settings for the article."""
    import re

    values = {k: f"{100 * v:.1f}%" for k, v in numbers["stream_accuracy"].items()}
    art = data["figure03"]["artificial"]
    for key in ["epoch", "predicted"]:
        values[key] = str(art["raster_selection"][key])
    for case in art["frontier"]:
        for model, result in dict(artificial=case["test"], **case["controls"]).items():
            for key in ("accuracy_pct", "e_rate_hz"):
                target = case["target_hz"]
                tag = "null" if target is None else f"{target:g}"
                values[f"{model}-{tag}-{key}"] = f"{result[key]:.1f}"
    native = numbers["native_evidence"]
    if set(native["unavailable_snapshots"]) != {"coba", "ping"}:
        raise PingstoreError("Unexpected manuscript snapshot selection")
    cfg = data["figure03"]["results"]["recipe"]
    values.update(
        evaluation_samples=str(cfg["evaluation_samples"]),
        role=cfg["checkpoint_policy"]["role"],
        purpose=cfg["checkpoint_policy"]["purpose"],
    )

    def replace(match):
        return match[1] + values[match[2]] + match[3]

    return re.sub(r'(<span data-evidence="([^"]+)">)[^<]*(</span>)', replace, content)


def render(archive=None):
    slot = workspace(ROOT.parents[1], "exp184", archive)
    with operation_lock(ROOT.parent / "data"):
        hashes = verify(slot)
        data, sources, upstream = read_evidence(
            read_stage(slot, "analyse"), read_stage(slot, "compute")
        )
        reference = f"exp184/{slot.relative_to(ROOT.parent / 'data')}"
        article = ROOT / "index.html"
        content = article.read_text()
        if "data-evidence=" in content:
            content = bind_article(
                content,
                data,
                load_json(read_stage(slot, "analyse").file("numbers.json")),
            )
        draw(data)
        article.write_text(content)
        write_json_atomic(
            ROOT / "assets/evidence.json",
            dict(
                schema="pinglab.report-evidence/v1",
                kind="experiment",
                experiment="exp184",
                analysis_run=f"{reference}/analyse",
                compute_runs={"compute": f"{reference}/compute"},
                fingerprints=hashes,
                source_analyses=sources,
                upstream_compute_runs=upstream,
            ),
        )


def draw(data):
    output = ROOT / "assets/figures"
    output.mkdir(exist_ok=True)
    with style("article"):
        previous = PAPER_MODE
        set_paper_mode(True)
        apply()
        try:

            def draw(name, function, *args, **kwargs):
                with plt.rc_context():
                    function(*args, output / name, **kwargs)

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
            measured = {float(k): v for k, v in f["median_hz"].items()}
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
            draw(
                "results_compound",
                fig_results_compound,
                f["results"]["plot_data"]["baseline"],
                f["rasters"],
                f["artificial"],
                data["figure09"],
            )
            f = data["figure04"]
            draw(
                "loop_transfer_compound",
                lambda points, rhythm, path: fig_loop_transfer_compound(
                    points, rhythm, path, ""
                ),
                f["points"],
                f["rhythmicity"],
            )
            draw(
                "training_summary",
                lambda values, path: fig_training_summary(values, path, ""),
                data["figure05"],
            )
            f = data["figure06"]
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
            missing = [
                f"{stem}.{extension}"
                for stem in FIGURES
                for extension in FORMATS
                if not (output / f"{stem}.{extension}").is_file()
            ]
            if missing:
                raise PingstoreError(f"Incomplete manuscript exports: {missing}")
        finally:
            plt.close("all")
            set_paper_mode(previous)
            apply()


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
            fontsize=SIZE_LABEL,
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
        colorbar.ax.tick_params(labelsize=SIZE_TICK)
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
            fontsize=SIZE_LABEL,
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
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Use a named archive instead of live")
    render(parser.parse_args().archive)
