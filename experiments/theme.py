"""Canonical color palette for pinglab figures.

Mirrors the @theme block in src/docs/src/styles/global.css. The two files
are the source of truth for their respective stacks (matplotlib here,
Tailwind/CSS there) and are kept in sync by hand — if you add or change a
color in one, update the other in the same commit. Both files list
identical token names and values.
"""

# Ink ramp — text hierarchy from strongest to faintest.
import contextlib

INK_STRONG = "#1a1a1a"
INK = "#222"
INK_SOFT = "#333"
DIM = "#555"
MUTED = "#666"
MUTED_SOFT = "#777"
LABEL = "#888"
FAINT = "#bbb"
UNDERLINE = "#ccc"

# Rules, backgrounds.
RULE = "#e7e5df"
RULE_WARM = "#d9d5c8"
PAPER_TINT = "#fafaf7"
PAPER = "#fff"

# Warning / accent red. One canonical red across web and plots.
DANGER = "#cc4444"

# Brutalist cyberpunk palette: black primary, deep-red accent, with a
# grey ramp plus two cyberpunk accents (cyan, amber) that open the
# palette enough for 5–6 distinct series without losing the vibe.
# Use the greys for related sub-families; reach for cyan/amber when
# series need to read as *categorically distinct*, not gradations.
# Enforced house plot pair: the two primary series colours. Use these for
# any one- or two-series plot (ink for the first/control, red for the
# second/contrast); reach for the accents below only for a 3rd+ series.
INK_BLACK = "#1a1a1a"  # ink — near-black, the default series colour
DEEP_RED = "#c8102e"  # signal red — the contrast series colour
DEEP_RED_LIGHT = "#e0566a"
ELECTRIC_CYAN = "#00b4d8"
AMBER = "#e89400"
GREY_DARK = "#3a3a3a"
GREY_MID = "#6a6a6a"
GREY_LIGHT = "#a0a0a0"

# Back-compat aliases for callers that import CAT_*.
CAT_BLUE = INK_BLACK
CAT_BLUE_LIGHT = GREY_MID
CAT_BLUE_DARK = INK_BLACK
CAT_RED = DEEP_RED
CAT_GREEN = GREY_DARK
CAT_PURPLE = GREY_MID
CAT_ORANGE = DEEP_RED
CAT_BROWN = GREY_DARK

CYCLE = [INK_BLACK, DEEP_RED, ELECTRIC_CYAN, AMBER, GREY_DARK, GREY_MID]

# Typography sizes (pt). Tokens, not magic numbers — every figure picks
# from this ladder so cross-figure comparisons line up visually. Stay
# disciplined: prefer reusing one of these over inventing a new size.
SIZE_BASE = 9  # default text
SIZE_TITLE = 11  # plot title (bold)
SIZE_PANEL = 14  # panel letters (bold; must survive final figure scaling)
SIZE_LABEL = 11  # axis labels
SIZE_TICK = 9.5  # tick labels
SIZE_LEGEND = 9  # legend body
SIZE_ANNOTATION = 9  # in-plot annotations, secondary text
SIZE_CAPTION = 9  # figure captions / footers

# Common export geometry and panel-heading weight, established by exp180.
FIGURE_WIDTH_IN = 240 / 25.4
SLIDE_HEIGHT_IN = FIGURE_WIDTH_IN * 9 / 16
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


def apply() -> None:
    """Register the pinglab brutalist-cyberpunk matplotlib style.

    Black primary, deep-red accent, monospace typography, light spines.
    Stark contrast, limited palette, no soft visual assists. Idempotent
    — call once at the top of any plotting script.
    """
    import matplotlib as mpl
    from cycler import cycler
    from matplotlib.colors import LinearSegmentedColormap

    # apply() is idempotent and called once per plot, so only register the
    # colormap the first time — re-registering (even with force=True) emits a
    # UserWarning that pollutes the run log.
    if "pinglab_brand" not in mpl.colormaps:
        cmap_brand = LinearSegmentedColormap.from_list(
            "pinglab_brand", [PAPER, DEEP_RED, INK_BLACK]
        )
        with contextlib.suppress(Exception):
            mpl.colormaps.register(cmap_brand)

    mpl.rcParams.update(
        {
            "font.family": "monospace",
            "font.monospace": [
                "JetBrains Mono",
                "IBM Plex Mono",
                "Menlo",
                "Consolas",
                "Courier New",
                "DejaVu Sans Mono",
            ],
            "font.size": SIZE_BASE,
            "font.weight": "normal",
            "axes.titlesize": SIZE_TITLE,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.titlecolor": INK_BLACK,
            "axes.labelsize": SIZE_LABEL,
            "axes.labelcolor": INK_BLACK,
            "axes.labelweight": "normal",
            "axes.edgecolor": INK_BLACK,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": True,
            "axes.spines.left": True,
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "axes.prop_cycle": cycler(color=CYCLE),
            "xtick.color": INK_BLACK,
            "ytick.color": INK_BLACK,
            "xtick.labelcolor": INK_BLACK,
            "ytick.labelcolor": INK_BLACK,
            "xtick.labelsize": SIZE_TICK,
            "ytick.labelsize": SIZE_TICK,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "grid.color": INK_BLACK,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.15,
            "axes.grid": False,
            "axes.axisbelow": True,
            "legend.frameon": True,
            "legend.edgecolor": INK_BLACK,
            "legend.facecolor": PAPER,
            "legend.fancybox": False,
            "legend.framealpha": 1.0,
            "legend.borderpad": 0.5,
            "legend.fontsize": SIZE_LEGEND,
            "legend.labelcolor": INK_BLACK,
            "lines.linewidth": 1.4,
            "lines.markersize": 4,
            "lines.solid_capstyle": "butt",
            "lines.solid_joinstyle": "miter",
            "patch.edgecolor": INK_BLACK,
            "patch.linewidth": 1.0,
            "patch.force_edgecolor": True,
            "image.cmap": "pinglab_brand",
            "savefig.facecolor": PAPER,
            "savefig.dpi": 300,
            "savefig.pad_inches": 0.12,
            "savefig.bbox": "tight",
        }
    )

    if PAPER_MODE:
        # Print refinements: lighter rules so they don't bloat at small
        # scale, vector PDF with embedded editable text, generous DPI for
        # any rasterised inset (scatter clouds, images).
        mpl.rcParams.update(
            {
                "font.size": SIZE_BASE,
                "axes.titlesize": SIZE_TITLE,
                "axes.labelsize": SIZE_LABEL,
                "xtick.labelsize": SIZE_TICK,
                "ytick.labelsize": SIZE_TICK,
                "legend.fontsize": SIZE_LEGEND,
                "axes.linewidth": 0.8,
                "axes.titlepad": 6,
                "xtick.major.width": 0.8,
                "ytick.major.width": 0.8,
                "xtick.major.size": 3,
                "ytick.major.size": 3,
                "lines.linewidth": 1.3,
                "patch.linewidth": 0.8,
                "legend.borderpad": 0.4,
                "legend.handlelength": 1.6,
                "savefig.dpi": 300,
                "savefig.pad_inches": 0.02,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )


def standardize_figure(fig):
    """Normalize existing artists to the exp180 screen/export style.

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
    """Hide the top and right spines, as in exp180."""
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
