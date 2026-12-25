"""Draw the five exp180 grids for the slides and article from verified analysis evidence."""

from __future__ import annotations

import json
import math
import shutil
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import fcntl

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.text import Text


@contextmanager
def operation_lock(directory):
    with (directory / ".write.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        yield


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
SIZE_BASE, SIZE_TITLE, SIZE_LABEL = 8, 8.5, 8
SIZE_TICK, SIZE_LEGEND, SIZE_ANNOTATION = 7, 7, 6.5
# Common export geometry and panel-heading weight, established by exp180.
FIGURE_WIDTH_IN = 240 / 25.4
SLIDE_HEIGHT_IN = FIGURE_WIDTH_IN * 9 / 16
PANEL_TITLE_WEIGHT = "bold"
_SCREEN_SIZES = dict(
    BASE=9, TITLE=11, PANEL=14, LABEL=11, TICK=9.5, LEGEND=9, ANNOTATION=9, CAPTION=9
)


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
    """Apply the shared screen typography at 240 mm export width."""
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
    """Hide the top and right spines, as in exp180."""
    ax.spines[["top", "right"]].set_visible(False)


ONSET_CMAP = "magma"
FIGURES = tuple(f"figure_grid_{i}" for i in range(1, 6))
FORMATS = ("svg", "pdf", "png")
TAU_GRID_MS = (4.5, 6.0, 9.0, 12.0, 18.0, 27.0)


def load_coordinates(directory, *, json_name="coordinates.json"):
    used = set()
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:

        def unpack(value):
            if isinstance(value, dict) and set(value) == {"__array__"}:
                key = value["__array__"]
                if key not in archive:
                    raise ValueError(f"Missing coordinate array: {key}")
                result = archive[key].copy()
                if result.dtype.kind not in "biuf" or np.isinf(result).any():
                    raise ValueError(f"Invalid coordinate array: {key}")
                used.add(key)
                return result
            if value == {"__float__": "nan"}:
                return float("nan")
            if isinstance(value, dict):
                return {key: unpack(item) for key, item in value.items()}
            if isinstance(value, list):
                return [unpack(item) for item in value]
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Invalid coordinate scalar")
            return value

        result = unpack(load_json(directory / json_name))
        if used != set(archive.files):
            raise ValueError("Unreferenced coordinate arrays")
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
SHARED_TAU_GRID_MS = list(TAU_GRID_MS)
PANEL_TITLE_PT = 11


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
    if fig.get_gid() == "two-grid":
        for axis in fig.axes:
            if axis.get_gid() == "F23":
                axis.tick_params(labelsize=8)
                for note in axis.texts:
                    note.set_fontsize(8)


def save_figure(fig, stem):
    with plt.rc_context({"savefig.bbox": None, "svg.fonttype": "path"}):
        for extension in FORMATS:
            fig.savefig(
                stem.with_suffix("." + extension),
                dpi=300,
                facecolor=COLORS["paper"],
                pad_inches=0.12,
            )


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
    start = artificial["baseline_epoch"]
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
    axis.legend(fontsize=SIZE_LEGEND, frameon=False, loc="lower right")
    despine(axis)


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


def _opening_circuit_diagram(axis, kind):
    """Compact aligned circuit key; loop off contains only the sensory path."""
    from matplotlib.patches import FancyBboxPatch

    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    source_colour = MODEL_COLORS["artificial"] if kind == "artificial" else DEEP_RED
    nodes = (
        (0.10, 0.16, "X", INK_BLACK),
        (0.42, 0.16, "E", INK_BLACK),
        (
            0.81,
            0.32 if kind == "artificial" else 0.16,
            "Artificial I" if kind == "artificial" else "I",
            source_colour if kind != "coba" else GREY_MID,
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
            color=INK_BLACK,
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
                color=GREY_MID if disabled else INK_BLACK,
                lw=1.25,
                linestyle=style,
                mutation_scale=10,
                shrinkA=3,
                shrinkB=3,
            ),
        )
    # A terminal bar distinguishes inhibition from the excitatory arrows.
    start = 0.65 if kind == "artificial" else 0.73
    colour = GREY_MID if disabled else source_colour
    height = 0.50 if kind == "artificial" else 0.30
    axis.plot([start - 0.012, 0.515], [height, height], color=colour, lw=1.25, ls=style)
    axis.plot([0.515, 0.515], [height - 0.10, height + 0.10], color=colour, lw=1.5)


def plot_opening(data, timestep, *, axes, diagram_axes):
    """Trained-network architecture, recorded dynamics and classification evidence."""
    apply()
    for column, kind in enumerate((*MODELS, "artificial")):
        icon = diagram_axes[column]
        _opening_circuit_diagram(icon, kind)
    rasters = axes[:3]
    for axis, kind in zip(rasters[:2], MODELS, strict=True):
        _baseline_raster(axis, data["rasters"][kind], MODEL_LABELS[kind] + " (TR01)")
        axis.set_xticks((0, 100, 200))
    _artificial_raster(rasters[2], data["artificial"])
    rasters[2].set_xticks((0, 100, 200))
    rate_e = rate_i = axes[3]
    timestep_axis = axes[6]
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
        label = {"coba": "Loop off", "ping": "Loop on", "artificial": "Artificial I"}[
            kind
        ]
        spectrum = (
            values["frequency_hz"][band],
            values["band_normalized_density"][band],
        )
        frame = raster.inset_axes(
            [0.695, 0.035, 0.29, 0.455], facecolor="white", gid="loop-psd-frame"
        )
        frame.set(xticks=[], yticks=[])
        inset = frame.inset_axes([0.09, 0.55, 0.8, 0.38], gid="loop-psd-inset")
        inset.fill_between(*spectrum, color=GREY_LIGHT, alpha=0.3, linewidth=0)
        inset.plot(*spectrum, color=INK_BLACK)
        insets.append(inset)
        inset.set(xlim=(5, 150), xticks=[5, 50, 100, 150], yticks=[])
        inset.set_xlabel("Frequency (Hz)", labelpad=1)
        inset.spines[["left", "right", "top"]].set_visible(False)
        for axis, population in ((rate_e, "e"), (rate_i, "i")):
            if kind == "coba" and population == "i":
                continue
            inhibitory = population == "i"
            response_colour = DEEP_RED if inhibitory else INK_BLACK
            axis.plot(
                dynamics["configuration"]["input_rates_hz"],
                response_rates[kind][population],
                color=response_colour,
                marker=MODEL_MARKERS[kind],
                linestyle="--" if inhibitory else "-",
                markerfacecolor="white" if inhibitory else response_colour,
                label="_nolegend_" if inhibitory else label,
            )
    limit = max(inset.lines[0].get_ydata().max() for inset in insets)
    lower = min(inset.lines[0].get_ydata().min() for inset in insets)
    for inset in insets:
        inset.set_ylim(0, limit + (limit - lower) * plt.rcParams["axes.ymargin"])
    max_rate = max(
        max(response_rates[kind][population])
        for kind in (*MODELS, "artificial")
        for population in ("e", "i")
    )
    rate_e.set_ylim(-0.05 * max_rate, max_rate * 1.08)
    plot_dt_sweep(timestep, timestep_axis)
    timestep_axis.set_title("Timestep")
    learning = axes[4]
    frontier = axes[5]
    _learning_comparison(
        learning, data["baseline"], data["artificial"], connect_endpoints=True
    )
    learning.get_legend().set_loc("lower left")
    learning.set_title("Validation learning")
    learning.set_ylabel("Val accuracy (%)")
    _ceiling_response_dual_axis(frontier, data["artificial"]["frontier"])
    frontier.set_title("Test accuracy and activity")
    frontier.set_ylabel("Test accuracy (%)")


def plot_loop_transfer(points, rhythmicity, axis):
    """Accuracy/rhythmicity above E/I rates, sharing the bottom strength axis."""
    apply()
    accuracy = axis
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
    despine(axis)
    despine(rates)
    rates.spines["left"].set_visible(False)
    rates.spines["right"].set_visible(True)
    rates.set(ylim=(0, 125), ylabel="Per-neuron rate (Hz)")
    rates.set_zorder(axis.get_zorder())
    axis.set_zorder(rates.get_zorder() + 1)
    axis.patch.set_visible(False)
    from matplotlib.colors import to_rgba

    for key, offset, color, label in (
        ("e_rate_hz", 0, INK_BLACK, "E"),
        ("i_rate_hz", 0.26, DEEP_RED, "I"),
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
    contrasts = [data["outcomes"][condition]["contrast"] for condition in conditions]
    labels = ["Frozen", "Std.", "10%", "Zero"]
    for i, row in enumerate(contrasts):
        if "n_total" in row:
            labels[i] += f"\n{row['n']}/{row['n_total']}"
    axis.set_xticks(x, labels)
    measured = [i for i, row in enumerate(contrasts) if row["mean"] is not None]
    errors = [contrasts[i]["sem"] for i in measured]
    axis.bar(
        x[measured] - 0.26,
        [contrasts[i]["mean"] for i in measured],
        width=0.23,
        color=INK_BLACK,
        linewidth=0,
        label="Rhythmicity",
        yerr=[np.nan if v is None else v for v in errors]
        if any(v is not None for v in errors)
        else None,
        capsize=2,
        error_kw={"ecolor": INK_BLACK, "linewidth": 0.8},
    )
    for index, condition in enumerate(conditions):
        outcome = data["outcomes"][condition]
        accuracy = outcome["acc"]
        # Both scales start at zero. Compare their upper endpoints in axes coordinates.
        top = max(
            (outcome[key]["mean"] + (outcome[key]["sem"] or 0)) / scale.get_ylim()[1]
            for key, scale in (
                ("contrast", axis),
                ("e_rate_hz", rates),
                ("i_rate_hz", rates),
            )
            if outcome[key]["mean"] is not None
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
        fontsize=SIZE_LEGEND - 1,
    )
    return rates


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


def _jitter_comparison(rate, accuracy, sweeps):
    """Compare replay protocols at their measured jitter settings through 14 ms."""
    from matplotlib.lines import Line2D

    handles = []
    for key, label, colour, marker in (
        ("cell_jitter_sweep", "Independent", INK_BLACK, "o"),
        ("jitter_sweep", "Grouped", DEEP_RED, "s"),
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
        Line2D([], [], color=INK_BLACK, ls=style, label=label)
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


def plot_dt_sweep(rows: list[dict], axis) -> None:
    """E rate (right axis) and accuracy (left axis) vs Δt (log)."""
    dts_sorted = [row["dt_ms"] for row in rows]
    e_means = [row["e_rate_hz"]["mean"] for row in rows]
    e_sems = [row["e_rate_hz"]["sem"] for row in rows]
    acc_means = [row["acc"]["mean"] for row in rows]
    acc_sems = [row["acc"]["sem"] for row in rows]
    ax_rate = axis
    ax_rate.errorbar(
        dts_sorted,
        e_means,
        yerr=e_sems,
        marker="D",
        markersize=3.5,
        lw=1.4,
        color=INK_BLACK,
        capsize=3,
        label="E rate (Hz)",
        linestyle="-",
        markerfacecolor=INK_BLACK,
    )
    ax_rate.set_xscale("log")
    ax_rate.set_xlabel("Δt (ms)", fontsize=SIZE_LABEL)
    ax_rate.set_ylabel("E rate (Hz)", fontsize=SIZE_LABEL, color=INK_BLACK)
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
        markersize=3.5,
        lw=1.4,
        color=INK_BLACK,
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
        color=INK_BLACK,
    )
    ax_acc.tick_params(axis="y", labelcolor=INK_BLACK)
    ax_acc.set_ylim(0, 100)
    if ax_rate.get_gid() == "timestep-inset":
        ax_acc.set_yticks([0, 50, 100])
        ax_rate.set_yticks([0, 25, 50])
    ax_acc.spines["top"].set_visible(False)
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
    for index, ((_duration, rate), start, stop) in enumerate(
        zip(stream["conditions"], boundaries[:-1], boundaries[1:], strict=True)
    ):
        box = thumbnail_axis.get_position()
        side = min(
            box.height * fig.get_figheight() * 0.9,
            np.diff(boundaries).min()
            / total_ms
            * box.width
            * fig.get_figwidth()
            * 0.82,
        )
        (width, height) = (side / fig.get_figwidth(), side / fig.get_figheight())
        center = box.x0 + (start + stop) / 2 / total_ms * box.width
        inset = fig.add_axes(
            (center - width / 2, box.y0 + (box.height - height) / 2, width, height)
        )
        inset.imshow(
            np.asarray(stream["pixels"])[index].reshape(28, 28),
            cmap="Greys",
            interpolation="nearest",
            alpha=_rate_alpha(rate, rates),
        )
        inset.axis("off")
    (e_t, e_cell) = np.nonzero(stream["spikes_e"])
    (i_t, i_cell) = np.nonzero(stream["spikes_i"])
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
    evidence_axis = axes[-1]
    shares = stream["probabilities"]
    for index, (start, stop) in enumerate(
        zip(stream["boundaries"][:-1], stream["boundaries"][1:], strict=True)
    ):
        runner_up = stream["runner_up"][index]
        evidence_axis.plot(
            time_ms[start:stop],
            shares[start:stop, runner_up],
            color="0.2",
            lw=0.9,
            gid="stream-count-other",
        )
        evidence_axis.plot(
            time_ms[start:stop],
            shares[start:stop, stream["labels"][index]],
            color=DEEP_RED,
            lw=0.9,
            gid="stream-count-true",
        )
    evidence_axis.set(xlabel="Time (ms)", ylabel="Softmax probability", ylim=(0, 1.02))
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
    for axis in axes[1:]:
        axis.set_xlim(0, total_ms)
        axis.spines[["top", "right"]].set_visible(False)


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


def plot_onset(grid, results, hopf, sweep, mf, meas, *, axes):
    """Combine the exp054 coupling map with its retained onset comparison."""
    apply()
    plt.rcParams["savefig.bbox"] = "standard"

    draw_coupling_maps(axes[:3], grid)
    eigen_axis = axes[3]
    drives = np.array([row["I_ext"] for row in results])
    eigen_real = np.array([[value[0] for value in row["eigs"]] for row in results])
    eigen_imag = np.array([[value[1] for value in row["eigs"]] for row in results])
    scatter = None
    for index in range(eigen_real.shape[1]):
        scatter = eigen_axis.scatter(
            eigen_real[:, index],
            eigen_imag[:, index],
            c=drives,
            cmap=ONSET_CMAP,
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
    feature_center = float(eigen_real.min() + eigen_real.max()) / 2
    colorbar_left = (feature_center + 0.72) / 1.67 - 0.14
    color_bounds = (colorbar_left, 0.94, 0.28, 0.035)
    color_axis = eigen_axis.inset_axes(color_bounds, gid="hopf-drive-colorbar")
    colorbar = eigen_axis.figure.colorbar(
        scatter, cax=color_axis, orientation="horizontal", ticks=(0, 2, 4)
    )
    colorbar.set_label("$I_\\text{ext}$ (nA)", fontsize=SIZE_TICK, labelpad=2)
    colorbar.ax.tick_params(labelsize=SIZE_TICK)
    colorbar.ax.xaxis.set_label_position("top")
    eigen_axis.set_xlabel("Re$(\\lambda)$ (ms$^{-1}$)", fontsize=SIZE_LABEL)
    eigen_axis.set_ylabel("Im$(\\lambda)$ (ms$^{-1}$)", fontsize=SIZE_LABEL)
    eigen_axis.set_title(
        "Hopf crossing", loc="left", fontsize=SIZE_LABEL, fontweight="semibold"
    )
    despine(eigen_axis)
    amplitude_axis = axes[4]
    inset = amplitude_axis.get_gid() == "amplitude-inset"
    scale = 1000 if inset else 1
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
    if inset:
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
    despine(amplitude_axis)
    frequency_axis = axes[5]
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
            color=INK_BLACK,
            lw=1.3,
            label="Spiking simulation",
        )
    frequency_axis.set_xlabel("$\\tau_\\text{GABA}$ (ms)", fontsize=SIZE_LABEL)
    frequency_axis.set_ylabel("Frequency (Hz)", fontsize=SIZE_LABEL)
    frequency_axis.set_title(
        "Frequency comparison", loc="left", fontsize=SIZE_LABEL, fontweight="semibold"
    )
    frequency_axis.legend(fontsize=SIZE_LEGEND, frameon=False, loc="upper right")
    despine(frequency_axis)
    apply()


def _adapt_exp117_figure2(
    coordinates: dict,
) -> tuple[list[dict], dict, dict, list[dict]]:
    """Map exp117 analysis fields to the stability and frequency insets."""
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
        raise ValueError("incomplete exp117 Figure 2 coordinates")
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
            raise ValueError("invalid exp117 eigenvalue coordinates")
        results.append({"I_ext": float(drive), "eigs": eigenvalues})
    hopf = {
        "I_ext_star": hopf_source.get("I_ext_star_nA"),
        "omega_star": hopf_source.get("omega_Hopf_rad_per_ms"),
    }
    if not all(np.isfinite(value) for value in hopf.values()):
        raise ValueError("invalid exp117 Hopf coordinates")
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
        raise ValueError("invalid exp117 criticality coordinates")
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
            raise ValueError("invalid exp117 frequency coordinates")
        frequency_by_tau[float(tau)] = float(frequency)
    if set(frequency_by_tau) != set(SHARED_TAU_GRID_MS):
        raise ValueError("exp180 requires the exact shared inhibitory-decay grid")
    mean_field = [
        {"tau_gaba_ms": tau, "f_star_Hz": frequency_by_tau[tau]}
        for tau in SHARED_TAU_GRID_MS
    ]
    return (results, hopf, sweep, mean_field)


def plot_inhibitory_pool_summary(numbers, axes):
    (sizes, rows) = (numbers["sizes"], numbers["gains"])
    population_rates = numbers["population_rates"]
    for label, colour in (("E", INK_BLACK), ("I", DEEP_RED), ("E+I", GREY_MID)):
        axes[0].plot(
            sizes, population_rates[label], "o-", color=colour, ms=3, label=label
        )
    axes[0].set(
        ylabel="Population spike rate\n(spikes/s)", ylim=(0, None), title="Firing rates"
    )
    axes[0].legend(frameon=False, loc="upper left", fontsize=SIZE_LEGEND)
    accuracy = numbers["accuracy"]
    axes[1].plot(sizes, accuracy, "o-", color=INK_BLACK, ms=3)
    axes[1].set(ylabel="Test accuracy (%)", ylim=(0, 100), title="Accuracy")
    for key, label, colour in (
        ("ei_multiplier", "E→I", INK_BLACK),
        ("ie_multiplier", "I→E", DEEP_RED),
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
    axes[2].legend(frameon=False, loc="upper right", fontsize=SIZE_LEGEND)
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set(xlabel="I-pool size (neurons)")
        axis.set_xticks(sizes, [str(size) for size in sizes])
        axis.tick_params(axis="x", labelsize=SIZE_TICK - 1)
        despine(axis)


def plot_decision_budget(data, temporal, efficiency):
    (numbers, curves) = (data["numbers"], data["curves"])
    for row, colour, marker in zip(
        numbers["conditions"],
        tuple(MODEL_COLORS[kind] for kind in ("coba", "ping", "artificial")),
        tuple(MODEL_MARKERS[kind] for kind in ("coba", "ping", "artificial")),
        strict=True,
    ):
        kind = row["kind"]
        times = curves["time_ms"]
        accuracy = 100 * curves[kind + "_accuracy"]
        label = {"coba": "Loop off", "ping": "Loop on", "artificial": "Artificial I"}[
            kind
        ]
        spikes = curves[kind + "_e_spikes"]
        if row["latency_ms"] is None:
            label += " (80% not sustained)"
        temporal.plot(times, accuracy, color=colour, label=label, lw=1.2)
        efficiency.plot(spikes, accuracy, color=colour, label=label, lw=1.2)
        if row["latency_ms"] is None:
            continue
        time, count = row["latency_ms"], row["e_spikes_at_threshold"]
        index = int(round(time / numbers["configuration"]["dt_ms"])) - 1
        latency_xy, spikes_xy = {
            "coba": ((0.09, 0.94), (0.68, 0.64)),
            "ping": ((0.46, 0.62), (0.24, 0.16)),
            "artificial": ((0.26, 0.46), (0.47, 0.39)),
        }[kind]
        for axis, x, value, position in (
            (temporal, time, f"{time:g} ms", latency_xy),
            (efficiency, count, f"{count:,.0f}", spikes_xy),
        ):
            axis.scatter(
                x, accuracy[index], color=colour, marker=marker, s=20, zorder=5
            )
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

    for axis in (temporal, efficiency):
        axis.axhline(
            80, color=GREY_LIGHT, ls="--", lw=0.5, alpha=0.55, gid="decision-threshold"
        )
        axis.set(ylim=(0, 100), yticks=range(0, 101, 20), ylabel="Test accuracy (%)")
        despine(axis)
    temporal.set_xlim(0, numbers["configuration"]["duration_ms"])
    efficiency.set(xlabel="Mean cumulative E spikes per image", xlim=(0, None))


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
        raise ValueError("Invalid equal-network cycle fractions")
    return taus, matrix


def plot_timescale_participation_cost(data, cycles, axes):
    """Compact participation and contrast, cycle-count fractions, and the saved cost frontier."""
    apply()
    (dynamics, target) = (data["dynamics"], data["target"])
    metrics = axes[:2]
    rows = dynamics["summaries"]
    taus = [row["axis_value"] for row in rows]
    for axis, key, title, ylabel, divisor in zip(
        metrics,
        ("participation_e_pct", "rhythmicity_contrast"),
        ("Active E", "Contrast"),
        ("E participation (%)", "Rhythmicity"),
        (1, 1),
        strict=True,
    ):
        axis.plot(
            taus,
            [row[key] / divisor for row in rows],
            "o-",
            color=INK_BLACK,
            lw=1.2,
            ms=2.5,
        )
        if key != "participation_e_pct":
            axis.axvline(6.0, color=FAINT, ls="--", lw=0.7)
        axis.set(
            xscale="log", xlabel="Inhibitory decay (ms)", ylabel=ylabel, title=title
        )
        axis.set_xticks([3, 6, 10, 30], ["3", "6", "10", "30"])
        axis.set_title(title, fontsize=SIZE_LABEL - 1)
        axis.minorticks_off()
        if key == "participation_e_pct":
            axis.set_ylim(0, 30)
        elif key == "rhythmicity_contrast":
            axis.set_ylim(0, 1.05)
        despine(axis)
    heatmap = axes[2]
    (cycle_taus, fractions) = cycle_fraction_matrix(cycles)
    for column, label, colour, marker in (
        (0, "0 spikes", INK_BLACK, "o"),
        (1, "1 spike", GREY_DARK, "s"),
        (2, "2 spikes", GREY_MID, "^"),
        (3, "≥3 spikes", GREY_LIGHT, "D"),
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
    despine(heatmap)
    tradeoff = axes[3]
    frequency_axis = tradeoff.inset_axes(
        [0.61, 0.56, 0.025, 0.32], gid="frontier-colorbar"
    )
    tau_axis = tradeoff.inset_axes([0.88, 0.56, 0.025, 0.32], gid="frontier-colorbar")
    settings = target["frequency_by_setting"]
    frequencies = {row["tau_gaba_ms"]: row["mean_frequency_hz"] for row in settings}
    values = np.asarray(list(frequencies.values()))
    norm = Normalize(float(values.min()), float(values.max()))
    cmap = LinearSegmentedColormap.from_list(
        "decay_tradeoff_greys", plt.colormaps["Greys"](np.linspace(0.25, 1, 256))
    )
    points = target["frontier"]
    costs = [row["mean_network_spikes"] / 1000 for row in points]
    deadlines = [row["deadline_ms"] for row in points]
    (x_values, y_values) = (deadlines, costs)
    tradeoff.plot(x_values, y_values, color=INK_BLACK, lw=1.2, zorder=2)
    tradeoff.scatter(
        x_values,
        y_values,
        c=[row["mean_frequency_hz"] for row in points],
        cmap=cmap,
        norm=norm,
        s=36,
        edgecolors=INK_BLACK,
        linewidths=0.7,
        zorder=3,
    )
    tradeoff.set(
        title=f"First reach {target['target_accuracy_pct']:g}% accuracy",
        xlabel="Time to 80% (ms)",
        ylabel="Network spikes (×10³)",
    )
    tradeoff.margins(x=0.08, y=0.12)
    despine(tradeoff)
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
    tau_bar.set_label("GABA decay, $\\tau_{\\mathrm{GABA}}$ (ms)")
    frequency_bar.set_ticks([20, 60, 100])
    frequency_bar.set_label("")
    tau_bar.set_label("")
    frequency_axis.set_title("Frequency (Hz)", loc="center", pad=4)
    tau_axis.set_title("Decay (ms)", loc="center", pad=4)


def draw_comparisons(data, axes):
    apply()
    first, second, last = axes[13:21], axes[21:26], axes[26:]
    figures = [first[0].figure, second[1].figure, last[1].figure]
    plot_timescale_participation_cost(
        data["decay_tradeoff"], data["participation"], first[:4]
    )
    plot_decision_budget(data["decision_budget"], first[4], first[5])
    plot_inhibitory_pool_summary(data["pool_reduction"], axes[19:22])
    transfer = data["loop_transfer"]
    plot_loop_transfer(transfer["points"], transfer["rhythmicity"], second[1])
    _jitter_comparison(second[4], last[0], data["jitter"])
    _draw_stream(last, figures, data)
    _label_comparisons(first, second, figures)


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
    """Apply the slide hierarchy after the inset defaults."""
    from matplotlib import font_manager

    for font in (ROOT / "assets/fonts").glob("*.ttf"):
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
            tick.set_family("IBM Plex Sans")
        for label in (axis.xaxis.label, axis.yaxis.label, axis.title):
            label.set_family("IBM Plex Sans")
            label.set_fontsize(INSET_TEXT_PT if detail else 8.5)
            label.set_weight("normal")
        for note in axis.texts:
            note.set_family("IBM Plex Sans")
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
        color=INK_BLACK,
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
            color=INK_BLACK,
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
            tick.set_family("IBM Plex Sans")
        despine(outcome)
        outcomes.append(outcome)
    return outcomes


def clean_training_figure(fig, axes):
    """Share model keys and simplify the narrow efficiency and decision panels."""
    training, ceiling, pool, frontier = axes[:4]
    legend = training.get_legend()
    handles, labels = legend.legend_handles, [t.get_text() for t in legend.get_texts()]
    training.get_legend().remove()
    ceiling.get_legend().remove()
    for axis in (training, ceiling):
        axis.set_position(axis.get_subplotspec().get_position(fig))
    stack_ceiling_outcomes(ceiling)
    pool_legend = pool.get_legend()
    population_styles = {
        "E": (INK_BLACK, "o"),
        "I": (GREY_MID, "^"),
        "E+I": (GREY_LIGHT, "s"),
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
        colour = INK_BLACK if index == 0 else GREY_MID
        line.set(
            linewidth=0.6,
            markersize=1.8,
            color=colour,
            markerfacecolor=colour,
            markeredgecolor=colour,
        )
    for x, y, label, colour, ha in (
        (0.61, 0.58, "I→E", GREY_MID, "left"),
        (0.05, -0.22, "E→I", INK_BLACK, "left"),
        (0.035, 0.82, "256×", GREY_MID, "right"),
        (1.05, 0.05, "1×", INK_BLACK, "left"),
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


def clean_stream_figure(fig, panels):
    """Emphasise the continuous stream and keep the accuracy grid secondary."""
    from matplotlib.lines import Line2D

    stream, heatmap = panels
    for axis in fig.axes:
        if axis.get_gid() != "stream-detail":
            continue
        for line in axis.lines:
            if line.get_gid() == "stream-grid":
                line.set(color=GREY_LIGHT, linewidth=0.35, alpha=0.45)
            elif line.get_gid() == "stream-count-other":
                line.set(color="#888888", linewidth=0.65)
            elif line.get_gid() == "stream-count-true":
                line.set(color=DEEP_RED, linewidth=1.2)
        axis.spines[:].set_visible(False)
        axis.spines["left"].set(visible=True, linewidth=0.8, edgecolor=INK_BLACK)
        axis.tick_params(axis="both", which="both", width=0.8)
        if axis.get_xlabel() == "Time (ms)":
            axis.spines["bottom"].set(visible=True, linewidth=0.8)
        elif axis.collections:
            for points in axis.collections:
                points.set_sizes([0.55])
                points.set_linewidths([0])
            axis.yaxis.tick_left()
            axis.tick_params(axis="y", left=False, pad=4)
    fig.legend(
        handles=[
            Line2D([], [], color=DEEP_RED, lw=1.2, label="True class"),
            Line2D([], [], color="#888888", lw=0.65, label="Runner-up"),
        ],
        loc="upper center",
        bbox_to_anchor=(
            stream.get_position().x0 + stream.get_position().width / 2,
            0.94,
        ),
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
        note.set(fontsize=6.5, family="IBM Plex Sans")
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
            spine.set(edgecolor=INK_BLACK, linestyle="-")
        axis.tick_params(axis="both", which="both", colors=INK_BLACK)
        axis.xaxis.label.set_color(INK_BLACK)
        axis.yaxis.label.set_color(INK_BLACK)
        axis.xaxis.get_offset_text().set_color(INK_BLACK)
        axis.yaxis.get_offset_text().set_color(INK_BLACK)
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
                        color=INK_BLACK,
                        ls="--",
                        marker="s",
                        markerfacecolor="white",
                        label="Accuracy",
                    ),
                    Line2D(
                        [],
                        [],
                        color=INK_BLACK,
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
        colour = INK_BLACK if index < 4 else DEEP_RED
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
        if len(colours) and np.allclose(colours[0], to_rgba(COLORS["blue"])):
            points.set_edgecolor(INK_BLACK)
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
                        color=INK_BLACK,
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
                        ("E", INK_BLACK),
                        ("I", DEEP_RED),
                    )
                ],
                loc="upper left",
                frameon=False,
                fontsize=7.5,
                handlelength=1,
                handletextpad=0.3,
                borderaxespad=0,
            )
        despine(response)
        if index:
            response.tick_params(axis="y", left=False, labelleft=False)
            response.spines["left"].set_visible(False)
        else:
            response.set_ylabel("Rate (Hz)")
        if index == 1:
            response.set_xlabel("Poisson input rate (Hz)")
        response_axes.append(response)
    return response_axes


def plot_grids(data, output_dir):
    """Compose grouped figures, numbering plots and insets in reading order."""
    apply()
    figures, panels = [], []
    # Slots include the insets and twin axes that share each panel's data.
    numbered_insets = {4: (6,), 7: (8, 9), 10: (12,), 13: (15,)}
    groups = (
        (0, 1, 2, 3),
        (7, None, 13, 10),
        (4, 5, 19, 16, 17, 18),
        (22, 23, 24, 25),
        (27, 28),
    )
    retained = [slot for group in groups for slot in group if slot is not None]
    numbered_slots = [
        slot
        for source_index in retained
        if source_index != 18  # Keep existing style IDs when promoting the inset.
        for slot in (source_index, *numbered_insets.get(source_index, ()))
    ]
    numbered_slots.append(18)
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
                bottom=1 - 259 / height_pt,
                wspace=0,
            )
        figures.append(fig)
        if number == 4:
            panels.append(
                [fig.add_subplot(grid[0, :680]), fig.add_subplot(grid[0, 790:])]
            )
        elif number == 2:
            cells = (
                grid[row, start:stop]
                for row in range(2)
                for start, stop in ((0, 250), (375, 625), (750, 1000))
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
    source_axes = dict(zip(retained, visible_axes, strict=True))
    maps = source_axes[7]
    maps.set_axis_off()
    for index in range(3):
        source_axes[7 + index] = maps.inset_axes(
            [index * 0.365, 0, 0.27, 0.78], gid="coupling-heatmap"
        )
        if index:
            source_axes[7 + index].sharey(source_axes[7])

    source_axes[6] = source_axes[4].inset_axes(
        [0.19, 0.29, 0.41, 0.42], gid="timestep-inset"
    )
    source_axes[11] = source_axes[10].inset_axes(
        [0.66, 0.67, 0.30, 0.27], gid="amplitude-inset"
    )
    source_axes[12] = source_axes[10].inset_axes(
        [0.66, 0.24, 0.30, 0.27], gid="frequency-inset"
    )
    source_axes[26] = source_axes[25].twinx()
    source_axes[14] = source_axes[13].twinx()
    source_axes[15] = source_axes[13].inset_axes(
        [0.14, 0.22, 0.26, 0.32], gid="cycle-fractions-inset"
    )
    source_axes[20] = source_axes[19].twinx()
    source_axes[21] = source_axes[19].inset_axes([0.16, 0.54, 0.33, 0.295])
    all_axes = [source_axes[i] for i in range(29)]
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
    plot_opening(
        data["classifiers"],
        data["timestep"],
        axes=all_axes[:7],
        diagram_axes=diagrams,
    )
    f = data["onset"]
    rows, hopf, sweep, mean_field = _adapt_exp117_figure2(f["theory"])
    plot_onset(
        f["grid"],
        rows,
        hopf,
        sweep,
        mean_field,
        {float(k): v for k, v in f["median_hz"].items()},
        axes=all_axes[7:13],
    )
    draw_comparisons(data, all_axes)
    _style_decision_and_pool(all_axes)
    _style_loop_and_coupling(all_axes)

    plot_training_overlay(data["training"], all_axes[23])

    plot_perturbation_overlay(data["perturbations"], all_axes[24])
    _show_grid_labels(all_axes)
    _style_grid_insets(all_axes)
    split_input_response(all_axes[3])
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
            figures[2]: clean_training_figure,
            figures[4]: clean_stream_figure,
        }.get(fig)
        if cleanup is not None:
            cleanup(fig, axes)
        neutral_grid_axes(fig)
        polish_grid_style(fig)
        grid_panel_labels(fig, axes, figures.index(fig) + 1)
    center_stream_panels(figures[4], panels[4])
    for fig, name in zip(figures, FIGURES, strict=True):
        save_figure(fig, output_dir / name)
        plt.close(fig)


def load_json(path):
    return json.loads(path.read_text())


def write_json_atomic(path, value):
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    Path(stream.name).replace(path)


def read_evidence(analysis, compute):
    analysis_details = load_json(analysis / "details.json")
    compute_details = load_json(compute / "details.json")

    cfg = analysis_details["execution"]["configuration"]
    selection = load_json(compute / "selection.json")
    sources = cfg.get("sources", {})
    if (
        cfg["schema"] not in ("exp180.recipe/v21", "exp180.recipe/v22")
        or cfg != compute_details["execution"]["configuration"]
        or set(sources) != {"exp022"}
        or set(selection) != {i for pins in sources.values() for i in pins}
        or compute_details["inputs"] != {i: {"run_id": i} for i in selection}
        or analysis_details["inputs"]
        != {"compute": {"run_id": compute_details["run_id"]}}
    ):
        raise ValueError("Unexpected exp180 analysis dependencies")
    if cfg["schema"] == "exp180.recipe/v22":
        tasks = load_json(compute / "tasks.json")
        if (
            cfg.get("precision") != "highest"
            or cfg.get("source_mode") not in ("live", "archive")
            or set(tasks) != set(cfg["tasks"])
            or any(
                t.get("precision") != "highest"
                or t["source_hashes"]
                != {key: selection[key] for key in cfg["tasks"][name]["pins"]}
                for name, t in tasks.items()
            )
        ):
            raise ValueError("Inconsistent rerun selection or precision")
    data = load_coordinates(analysis)
    if data.get("schema") != "exp180.coordinates/v2" or set(data) != {
        "schema",
        "pool_reduction",
        "decision_budget",
        "decay_tradeoff",
        "onset",
        "classifiers",
        "loop_transfer",
        "training",
        "participation",
        "perturbations",
        "jitter",
        "timestep",
        "streams",
    }:
        raise ValueError("Incomplete deck figure coordinates")
    numbers = load_json(analysis / "numbers.json")
    if (
        numbers.get("schema") != "exp180.sources/v3"
        or numbers["sources"] != sources
        or set(numbers["tasks"]) != set(cfg["tasks"])
    ):
        raise ValueError("Task manifest differs from configuration")
    return data, sources


def render(archive=None, *, comparison_dir=None):
    import re

    if archive is not None and (
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", archive)
        or re.fullmatch(r"run[0-9]+", archive)
    ):
        raise ValueError("invalid archive name")
    slot = ROOT.parent / "data" / ("archive/" + archive if archive else "live")
    with operation_lock(ROOT.parent / "data"):
        hashes = json.loads((slot / "fingerprints.json").read_text())
        data, sources = read_evidence(slot / "analyse", slot / "compute")
        reference = f"exp180/{slot.relative_to(ROOT.parent / 'data')}"
        if comparison_dir is not None:
            assets = Path(comparison_dir).resolve()
            if assets.is_relative_to(ROOT.parent.parent.resolve()) or assets.exists():
                raise ValueError("Use a new comparison directory outside experiments")
            assets.mkdir(parents=True)
        else:
            assets = ROOT / "assets"
        draw(data, assets / "figures")
        write_json_atomic(
            assets / "evidence.json",
            dict(
                schema="pinglab.report-evidence/v1",
                kind="experiment",
                experiment="exp180",
                analysis_run=f"{reference}/analyse",
                compute_runs={"compute": f"{reference}/compute"},
                fingerprints=hashes,
                scientific_sources=sources,
            ),
        )

        if comparison_dir is not None:
            return
        article = ROOT.parent / "article/assets"
        (article / "figures").mkdir(exist_ok=True)
        for stem in FIGURES:
            for extension in FORMATS:
                name = f"{stem}.{extension}"
                shutil.copyfile(
                    ROOT / "assets/figures" / name, article / "figures" / name
                )
        shutil.copyfile(ROOT / "assets/evidence.json", article / "evidence.json")


def draw(data, output=None):
    output = output or ROOT / "assets/figures"
    output.mkdir(exist_ok=True)
    with style("slides"):
        try:
            plot_grids(data, output)
            missing = [
                f"{stem}.{extension}"
                for stem in FIGURES
                for extension in FORMATS
                if not (output / f"{stem}.{extension}").is_file()
            ]
            if missing:
                raise ValueError(f"Incomplete deck exports: {missing}")
        finally:
            plt.close("all")


def _style_grid_insets(all_axes):
    for axis in all_axes[7:10]:
        for location in ("left", "center", "right"):
            axis.set_title("", loc=location)
    learning, timestep = all_axes[4], all_axes[6]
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
    eigen, amplitude, frequency = all_axes[10:13]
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
    fractions = all_axes[15]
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
    all_axes[13].set_zorder(all_axes[14].get_zorder() + 1)
    all_axes[13].patch.set_visible(False)


def _show_grid_labels(all_axes):
    for axis in all_axes:
        if axis.axison:
            axis.xaxis.label.set_visible(True)
            axis.yaxis.label.set_visible(True)

    all_axes[-1].set_ylabel("Input rate (Hz)")


def _style_loop_and_coupling(all_axes):
    loop = all_axes[22]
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
    participation, contrast = all_axes[13:15]
    participation.lines[0].set_marker("*")
    contrast.lines[0].set(
        color=GREY_MID,
        linestyle="--",
        marker="^",
        markerfacecolor=GREY_MID,
        markeredgecolor=GREY_MID,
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
    frequency = all_axes[12]
    frequency.set(xscale="linear", xlim=(0, 32), xlabel="Inhibitory decay (ms)")
    frequency.set_xticks(range(0, 31, 5))
    frequency.minorticks_off()
    for location in ("left", "center", "right"):
        contrast.set_title("", loc=location)
    for index, axis in enumerate(all_axes[7:10]):
        axis.set_xticks([0, 5, 10], ["0", "1.5", "3"])
        if index == 0:
            axis.set_yticks([0, 5, 10], ["0", "3", "6"])
    # These panels no longer share axes with their original neighbours.
    for i in (0, 1, 2):
        all_axes[i].set_ylabel("Neuron / channel" if i == 2 else "Neuron")
    for axis in all_axes[7:10]:
        axis.set_ylabel("$W_{IE}$ (µS)")
        axis.set_yticks([0, 5, 10], ["0", "3", "6"])


def _style_decision_and_pool(all_axes):
    pool, pool_accuracy, gains = all_axes[19:22]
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
        color=DEEP_RED,
        ha="right",
        va="top",
    )
    gains.text(
        0.04,
        0.18,
        "E→I",
        transform=gains.transAxes,
        color=INK_BLACK,
        ha="left",
        va="bottom",
    )
    from matplotlib.lines import Line2D

    handles, labels = pool.get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            color=INK_BLACK,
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
        axis.spines[:].set(visible=True, linewidth=0.5, edgecolor=GREY_MID)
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


def _label_comparisons(first, second, figures):
    # Short labels keep the same measurements readable in equal-sized cells.
    first[2].set(title="Cycle spike fractions", xlabel="Inhibitory decay (ms)")
    first[3].set(
        title="80% accuracy frontier",
        xlabel="Time to 80% (ms)",
        ylabel="Network spikes (×10³)",
    )
    first[4].set(xlabel="Time (ms)", ylabel="Test accuracy (%)")
    first[6].set(title="Population activity", ylabel="Spikes/s")
    first[7].set(ylabel="Test accuracy (%)")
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
    for axis in (first[6], first[7], second[0]):
        axis.set_xlabel("I neurons")
        axis.set_xticks([1, 8, 32, 128, 256], ["1", "8", "32", "128", "256"])
        axis.tick_params(axis="x", labelrotation=45)
    for note in list(first[7].texts):
        note.remove()
    import textwrap

    for fig in figures:
        for axis in fig.axes:
            for label in (axis.xaxis.label, axis.yaxis.label):
                value = label.get_text()
                if "$" not in value:
                    label.set_text(textwrap.fill(value, width=24))


def _draw_stream(last, figures, data):
    last[1].axis("off")
    last[1].set_zorder(10)
    # Heights in points, with equal gaps above and below the raster.
    ratios = (90, 10, 58, 10, 42)
    nested = (
        last[1]
        .get_subplotspec()
        .subgridspec(len(ratios), 1, height_ratios=ratios, hspace=0)
    )
    stream_axes = [figures[2].add_subplot(nested[i]) for i in (4, 2, 0)]
    stream = data["streams"]
    existing_axes = set(figures[2].axes)
    _draw_stream_example(stream["stream"], stream_axes)
    stream_axes[-1].set_xlabel("")
    stream_axes[-1].tick_params(axis="x", bottom=False, labelbottom=False)
    digit_axis = stream_axes[0]
    digit_axis.set_axis_on()
    digit_axis.set_yticks([])
    digit_axis.set_ylabel("Input digit")
    digit_axis.set_xlabel("Time (ms)")
    digit_axis.set_xticks((0, 200, 400, 600))
    for axis in stream_axes:
        axis.patch.set_visible(False)
        axis.spines[:].set_visible(True)
        axis.spines[:].set_edgecolor(INK_BLACK)
        for boundary in (
            np.asarray(stream["stream"]["boundaries"])[1:-1] * stream["stream"]["dt_ms"]
        ):
            axis.axvline(boundary, color=INK_BLACK, lw=0.8, gid="stream-grid")
    for axis in (stream_axes[-1], stream_axes[1]):
        axis.spines["bottom"].set_gid("stream-grid")
    for axis in (stream_axes[1], stream_axes[0]):
        axis.spines["top"].set_visible(False)
    for note in list(stream_axes[0].texts):
        if "Hz" in note.get_text():
            note.remove()
    for axis in stream_axes:
        axis.set_gid("stream-detail")
    for axis in figures[2].axes:
        if axis not in existing_axes:
            axis.set_gid("stream-detail")
    stream_axes[-1].get_legend().remove()
    for axis in stream_axes[1:]:
        axis.yaxis.labelpad = 1
    color_axis = last[2].inset_axes([1.04, 0, 0.04, 1])
    _draw_stream_accuracy(stream["summary"], last[2], color_axis, cmap="Greys")


def draw_coupling_maps(axes, grid):
    for index, (axis, key) in enumerate(
        zip(axes, ("rate_hz", "rate_i_hz", "contrast"), strict=True)
    ):
        values = np.asarray([[cell[key] for cell in row] for row in grid])
        maximum = {"rate_hz": 30, "rate_i_hz": 300, "contrast": 1}[key]
        axis.imshow(
            values,
            origin="lower",
            aspect="equal",
            cmap=ONSET_CMAP,
            vmin=0,
            vmax=maximum,
        )
        axis.set_xlabel("$W_{EI}$ (µS)")
        color_axis = axis.inset_axes((0.29, 1.15, 0.42, 0.045), gid="coupling-colorbar")
        colorbar = axis.figure.colorbar(
            axis.images[0], cax=color_axis, orientation="horizontal"
        )
        colorbar.ax.tick_params(labelsize=SIZE_TICK)
        color_axis.set_title(
            ("E rate (Hz)", "I rate (Hz)", "Rhythmicity")[index],
            loc="center",
            fontsize=7,
            pad=3,
        )
        if key == "rate_hz":
            colorbar.set_ticks([0, 15, 30], labels=["0", "15", "30+"])
        elif key == "rate_i_hz":
            colorbar.set_ticks([0, 150, 300], labels=["0", "150", "300+"])
        else:
            colorbar.set_ticks([0, 0.5, 1])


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
        "cycle-fractions-inset",
        "frequency-inset",
        "timestep-inset",
    ):
        axis.tick_params(labelsize=INSET_TEXT_PT, length=1.5, pad=1)
        if axis.get_gid() == "timestep-inset":
            axis.tick_params(axis="x", pad=5)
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
        if legend is not None and legend.get_gid() == "perturbation-legend":
            for note in legend.get_texts():
                note.set_fontsize(7)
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
    parser.add_argument("--comparison-dir", type=Path)
    args = parser.parse_args()
    render(args.archive, comparison_dir=args.comparison_dir)
