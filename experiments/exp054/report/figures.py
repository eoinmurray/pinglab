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
    results = json.loads((folder / "results.json").read_text())
    grid = results["grid"]
    coords = json.loads((folder / "evidence.json").read_text())
    cfg = coords["recipe"]
    if len(grid["wei_mean"]) != 11:
        raise ValueError("Full coupling sweep required")
    for name, key, label, limit in [
        ("excitatory", "rate_e_hz", "Excitatory firing rate (Hz)", 300),
        ("inhibitory", "rate_i_hz", "Inhibitory firing rate (Hz)", 300),
        ("map", "contrast", "Lobe–trough contrast", 1),
    ]:
        fig, ax = plt.subplots(layout="constrained")
        image = ax.imshow(
            grid[key],
            origin="lower",
            cmap="Greys",
            vmin=0,
            vmax=limit,
            aspect="equal",
            interpolation="nearest",
        )
        for axis, field in [(ax.xaxis, "wei_mean"), (ax.yaxis, "wie_mean")]:
            axis.set_ticks(range(0, 11, 2), grid[field][::2])
        ax.set(xlabel="E → I coupling (µS)", ylabel="I → E coupling (µS)")
        bar = fig.colorbar(image, ax=ax, label=label)
        if limit == 300:
            bar.set_ticks([0, 100, 200, 300], labels=["0", "100", "200", "300+"])
        save(fig, name)
    with np.load(folder / "arrays.npz", allow_pickle=False) as arrays:
        fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
        for ax, index in zip(axes, [2, 10], strict=True):
            r = coords["grid"][index][index]
            offset = 0
            for key, color in [("e", "ink"), ("i", "red")]:
                spikes = arrays[r[key]["__array__"]]
                time, cell = np.nonzero(spikes)
                ax.scatter(
                    time * cfg["dt_ms"],
                    cell + offset,
                    s=2,
                    lw=0,
                    color=COLORS[color],
                    rasterized=True,
                )
                offset += spikes.shape[1]
            ax.set(
                xlim=(0, cfg["display_window_ms"]), ylim=(0, offset), ylabel="Neuron"
            )
        label_panels(axes.reshape(2, 1))
        axes[1].set_xlabel("Time after burn-in (ms)")
        save(fig, "rasters")
        fig, ax = plt.subplots(layout="constrained")
        for index, label, ls in [
            (0, "Uncoupled", ":"),
            (2, "Weak", "--"),
            (10, "Strong", "-"),
        ]:
            r = coords["grid"][index][index]
            ax.plot(
                arrays[r["ac_lags"]["__array__"]],
                arrays[r["ac"]["__array__"]],
                ls=ls,
                label=label,
                lw=2,
            )
        ax.set(xlabel="Lag (ms)", ylabel="Normalised E autocorrelation", xlim=(0, 100))
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
        save(fig, "lags")
    fig, ax = plt.subplots(layout="constrained")
    for label, marker in [("Private", "s"), ("Shared", "o")]:
        scan = results["rate_invariance"][label.lower() + "_scan"]
        ax.plot(scan["rate_hz"], scan["contrast"], marker=marker, ms=9, label=label)
    ax.set(
        xlabel="Excitatory firing rate (Hz)",
        ylabel="Lobe–trough contrast",
        xscale="log",
        yscale="log",
    )
    ax.legend()
    save(fig, "controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive")
    render(parser.parse_args().archive)
