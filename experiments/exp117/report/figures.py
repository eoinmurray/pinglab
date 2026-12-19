"""Report-owned plotting. Run from the repository environment.
Read selected analysis evidence; never compute new scientific measurements here.
"""

import argparse
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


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


SLUG = ROOT.parent.name
OUT = ROOT / "assets/figures"


def save(fig, name):
    save_figure(fig, OUT / name)
    plt.close(fig)


def render(archive=None):
    import re

    if archive is not None and (
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", archive)
        or re.fullmatch(r"run[0-9]+", archive)
    ):
        raise ValueError("invalid archive name")
    slot = ROOT.parent / "data" / ("archive/" + archive if archive else "live")
    with operation_lock(slot.parent if not archive else slot.parent.parent):
        fingerprints = json.loads((slot / "fingerprints.json").read_text())
        analysis = json.loads((slot / "analyse/details.json").read_text())
        compute = json.loads((slot / "compute/run.json").read_text())
        if (
            analysis["inputs"]["compute"]["run_id"] != compute["id"]
            or compute["experiment"] != ROOT.parent.name
        ):
            raise ValueError("Analysis and compute provenance disagree")
        with style("slides"):
            draw(slot / "analyse")
        ref = f"{SLUG}/" + (f"archive/{archive}" if archive else "live")
        manifest = dict(
            schema="pinglab.report-evidence/v1",
            kind="experiment",
            experiment=SLUG,
            analysis_run=ref + "/analyse",
            compute_runs={"compute": ref + "/compute"},
            fingerprints=fingerprints,
        )
        (ROOT / "assets/evidence.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )


def draw(folder):
    data = json.loads((folder / "plot_coordinates.json").read_text())
    h = data["hopf"]
    rows = data["rows"]
    fig, ax = plt.subplots(layout="constrained")
    eigen = np.asarray([r["eigenvalues_per_ms"] for r in rows])
    drives = np.asarray([r["I_ext_nA"] for r in rows])
    ax.axvline(0, color=COLORS["ink"], ls=":", lw=1)
    points = ax.scatter(
        eigen[:, :, 0],
        eigen[:, :, 1],
        c=np.repeat(drives, 4),
        cmap="magma",
        s=13,
        linewidths=0,
    )
    omega = h["omega_Hopf_rad_per_ms"]
    ax.scatter(
        [0, 0],
        [omega, -omega],
        s=185,
        facecolors="none",
        edgecolors=COLORS["ink"],
        lw=1.6,
        zorder=4,
    )
    ax.annotate(
        "Hopf pair",
        (0, omega),
        xytext=(-16, 0),
        textcoords="offset points",
        ha="right",
        va="center",
    )
    ax.set(xlabel=r"Real part (ms$^{-1}$)", ylabel=r"Imaginary part (ms$^{-1}$)")
    fig.colorbar(points, ax=ax, label="Excitatory drive (nA)")
    save(fig, "eigenvalues")
    fig, ax = plt.subplots(layout="constrained")
    ax.axhline(0, color=COLORS["ink"], lw=1)
    ax.axvline(h["I_ext_star_nA"], color=COLORS["red"], ls="--", lw=1.5)
    ax.plot(
        [r["I_ext_nA"] for r in rows], [r["critical_real_per_ms"] for r in rows], lw=2.5
    )
    ax.scatter(
        h["I_ext_star_nA"],
        h["critical_pair_per_ms"][0],
        color=COLORS["red"],
        s=85,
        zorder=3,
    )
    ax.set(
        xlabel="Excitatory drive (nA)", ylabel="Growth rate (per ms)", xlim=(0.35, 1.05)
    )
    ax.set_ylim(-0.12, 0.12)
    save(fig, "crossing")
    fig, ax = plt.subplots(layout="constrained")
    c = data["criticality"]
    for key, label, marker, color, ls in [
        ("up", "Increasing drive", "o", "ink", "-"),
        ("down", "Decreasing drive", "+", "red", "--"),
    ]:
        ax.plot(
            np.asarray(c["relative_drive_nA"]) + h["I_ext_star_nA"],
            c[f"amplitude_{key}_Hz"],
            label=label,
            marker=marker,
            ms=10,
            mfc="white",
            ls=ls,
            color=COLORS[color],
        )
    ax.axvline(h["I_ext_star_nA"], color=COLORS["ink"], lw=1, ls=":")
    ax.set(xlabel="Excitatory drive (nA)", ylabel="E rate amplitude (Hz)")
    ax.legend()
    save(fig, "branches")
    fig, ax = plt.subplots(layout="constrained")
    sweep = data["frequency_vs_tau_GABA"]
    ax.plot(
        [r["tau_GABA_ms"] for r in sweep],
        [r["f_Hopf_Hz"] for r in sweep],
        "o-",
        ms=10,
        color=COLORS["ink"],
    )
    ax.set(
        xlim=(0, 32),
        xlabel="Inhibitory decay time (ms)",
        ylabel="Frequency at onset (Hz)",
        xticks=range(0, 31, 5),
    )
    save(fig, "decay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive")
    render(parser.parse_args().archive)
