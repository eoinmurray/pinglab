"""Report-owned plotting. Run from the repository environment.
Read selected analysis evidence; never compute new scientific measurements here.
"""

import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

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


def subplots(rows=1, cols=1, **kwargs):
    """Stable 2-D axes array; call inside style(profile)."""
    return plt.subplots(rows, cols, squeeze=False, layout="constrained", **kwargs)


def label_panels(axes):
    for index, ax in enumerate(axes.flat):
        ax.set_title(chr(65 + index), loc="left", fontweight="bold", pad=12)


def save_figure(fig, destination, formats=("svg", "png", "pdf")):
    """Export fixed canvas dimensions; destination is a stem without extension."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        fig.savefig(destination.with_suffix("." + extension), facecolor=COLORS["paper"])


if __name__ == "__main__":
    raise SystemExit(
        "Bind assets/evidence.json to analysis evidence and implement figure rendering."
    )
