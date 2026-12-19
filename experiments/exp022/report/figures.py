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


# One fixed digit-0 trial per slide, final epoch for TR-01–07, selected epoch for TR-08.
PROBES = {
    1: ("ping__canonical", "PING · full split"),
    2: ("ping__off", "PING · no penalty"),
    3: ("ping__tg9", "PING · 9 ms decay"),
    4: ("ping__dt0p1", "PING · 0.1 ms step"),
    5: ("trainable_ping_init", "Learned weights · PING initialisation"),
    6: ("ping__variable_rate", "PING · variable rate"),
    7: ("ping__low_w_in__win0p3", "PING · input scale 0.3"),
    8: ("coba_artificial__off", "Fine-tuned COBA · no penalty"),
}


def with_raster(folder, files, n):
    cell, setting = PROBES[n]
    fig, axes = subplots(2, 1, figsize=(10, 7.2), height_ratios=(1.35, 1))
    top, raster = axes[:, 0]
    label_panels(axes)
    with np.load(folder / files[f"{cell}__seed42"]) as trial:
        ne, ni = int(trial["ne"]), int(trial["ni"])
        raster.scatter(
            trial["e_times"], trial["e_cells"], s=1.6, color=COLORS["ink"], linewidths=0
        )
        artificial = n == 8
        if artificial:
            ni = ne  # One private inhibitory input per excitatory neuron.
        raster.scatter(
            trial["artificial_times" if artificial else "i_times"],
            trial["artificial_targets" if artificial else "i_cells"] + ne,
            s=0.45 if artificial else 1.6,
            color=COLORS["red"],
            linewidths=0,
        )
        raster.axhline(ne - 0.5, color=COLORS["ink"], lw=0.6)
        raster.set_yticks(
            [ne / 2, ne + ni / 2], ["Exc.", "Art. I" if artificial else "Inh."]
        )
        raster.set(
            xlim=(0, float(trial["duration_ms"])),
            ylim=(-0.5, ne + ni - 0.5),
            xlabel="Time (ms)",
            ylabel="Target neuron" if artificial else "Neuron",
        )
    raster.set_title(f"Digit 0 · {setting}", pad=12, fontsize="medium")
    return fig, top


def draw(folder):
    results = json.loads((folder / "results.json").read_text())
    rows = results["cells"]
    curves = json.loads((folder / "curves.json").read_text())["cells"]
    if len(rows) != 108 or len(curves) != 108:
        raise ValueError("Expected 102 original models and six adaptations")

    def select(n):
        return [r for r in rows if r["training_run_id"] == f"TR-{n:02d}"]

    for n, name in [(1, "baseline"), (6, "variable")]:
        fig, ax = with_raster(folder, results["raster_files"], n)
        for r in select(n):
            line = next(c for c in curves if c["name"] == r["name"])
            ping = r["model"] == "ping"
            label = ("PING" if ping else "COBA") if r["seed"] == 42 else None
            if n == 6:
                label = f"PING · seed {r['seed']}"
            ax.plot(
                line["epochs"],
                line["accuracy_pct"],
                color=COLORS["red" if ping else "ink"],
                ls={42: "-", 43: "--", 44: ":"}[r["seed"]],
                label=label,
            )
        ax.set(xlabel="Training epoch", ylabel="Accuracy (%)")
        ax.legend(loc="lower right" if n == 6 else "best")
        save(fig, name)
    for n, name, xlabel in [
        (2, "ceilings", "Excitatory rate target (Hz)"),
        (3, "decay", "Inhibitory decay time (ms)"),
        (4, "step", "Integration step (ms)"),
        (5, "learning", "Recurrent initialisation"),
        (7, "strength", "Input weight scale"),
        (8, "artificial", "Excitatory rate target (Hz)"),
    ]:
        fig, ax = with_raster(folder, results["raster_files"], n)
        group = select(n)
        tags = list(dict.fromkeys(r["tag"] for r in group))
        if n == 5:
            names = {
                "frozen_ping": "Frozen",
                "trainable_ping_init": "PING",
                "trainable_zero_init": "Zero",
                "trainable_small_init": "Small",
            }
            labels = [names[tag] for tag in tags]
        else:
            labels = [
                tag.split("=")[-1].removesuffix(" Hz").replace("off", "Off")
                for tag in tags
            ]
        for model in dict.fromkeys(r["model"] for r in group):
            key = "ink" if model == "coba" else "blue" if n == 8 else "red"
            for j, tag in enumerate(tags):
                values = [
                    r["acc"] for r in group if r["model"] == model and r["tag"] == tag
                ]
                if not values:
                    continue
                offset = {"coba": -0.12, "ping": 0.12}[model] if n == 2 else 0
                x = j + offset
                if len(values) > 1:
                    ax.vlines(x, min(values), max(values), color=COLORS[key], lw=1)
                ax.scatter(
                    np.full(len(values), x),
                    values,
                    s=74,
                    facecolor="white",
                    edgecolor=COLORS[key],
                    lw=2,
                    marker="s" if model == "coba" else "o",
                    label=model.upper() if n == 2 and j == 0 else None,
                )
        ax.set_xticks(range(len(labels)), labels)
        ax.set(
            xlabel=xlabel,
            ylabel="Accuracy (%)",
            xlim=(-0.5, len(labels) - 0.5),
        )
        if n == 2:
            ax.legend(loc="lower left")
        if n in (2, 8):
            ax.set_ylim(55, 95)
        save(fig, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive")
    render(parser.parse_args().archive)
