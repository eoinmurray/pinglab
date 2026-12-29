"""Report-owned plotting. Run from the repository environment.
Read selected analysis evidence; never compute new scientific measurements here.
"""

import argparse
import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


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
MODEL_COLORS = {
    "ping": COLORS["ink"],
    "ping_init": COLORS["ink"],
    "coba": COLORS["red"],
    "coba_artificial": COLORS["blue"],
}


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


def report_inputs(slot):
    """Read the pinned stage IDs before drawing any of the historical panels."""
    compute_raw = (slot / "compute/run.json").read_bytes()
    compute = json.loads(compute_raw)
    if compute.get("schema") == "exp022.run/v1":
        raise ValueError("This report requires an archived exp022 bank with raster recordings")
    fingerprints = json.loads((slot / "fingerprints.json").read_text())
    analysis_raw = (slot / "analyse/run.json").read_bytes()
    for stage, raw in (("compute", compute_raw), ("analyse", analysis_raw)):
        if hashlib.sha256(raw).hexdigest() != fingerprints.get(stage):
            raise ValueError(f"Changed {stage} fingerprint")
    details = json.loads((slot / "compute/details.json").read_text())
    analysis = json.loads(analysis_raw)
    if analysis.get("schema") == "exp022.run/v1":
        parents = analysis["depends_on"]
    else:
        previous = json.loads((slot / "analyse/details.json").read_text())
        parents = [previous["inputs"]["compute"]["run_id"]]
    if (
        parents != [compute["id"]]
        or details["run_id"] != compute["id"]
        or compute["experiment"] != ROOT.parent.name
    ):
        raise ValueError("Analysis and compute provenance disagree")
    return fingerprints, details


def render(archive=None):
    import re

    if archive is not None and (
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", archive)
        or re.fullmatch(r"run[0-9]+", archive)
    ):
        raise ValueError("invalid archive name")
    slot = ROOT.parent / "data" / ("archive/" + archive if archive else "live")
    with operation_lock(slot.parent if not archive else slot.parent.parent):
        fingerprints, details = report_inputs(slot)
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
            scientific_sources=details.get("imported_from", {}),
        )
        (ROOT / "assets/evidence.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )


def draw_artificial(folder, files, rows):
    fig, axes = subplots(2, 1, figsize=(10, 7.2), height_ratios=(1.35, 1))
    top, raster = axes[:, 0]
    label_panels(axes)
    color = MODEL_COLORS["coba_artificial"]
    targets = [row["tag"].removesuffix(" Hz").replace("off", "Off") for row in rows]
    top.plot(targets, [row["acc"] for row in rows], color=color, lw=2,
             marker="o", ms=8, markerfacecolor="white", markeredgewidth=2)
    top.set(xlabel="Excitatory rate target (Hz)", ylabel="Accuracy (%)", ylim=(0, 100))

    with np.load(folder / files["coba_artificial__off__seed42"]) as trial:
        ne = int(trial["ne"])
        raster.scatter(
            trial["e_times"], trial["e_cells"], s=1.6, color=COLORS["ink"], linewidths=0
        )
        # One private inhibitory input per excitatory neuron.
        raster.scatter(
            trial["artificial_times"], trial["artificial_targets"] + ne,
            s=0.45, color=color, linewidths=0,
        )
        raster.axhline(ne - 0.5, color=COLORS["ink"], lw=0.6)
        raster.set_yticks(
            [ne / 2, 1.5 * ne], ["Exc.", "Art. I"]
        )
        raster.set(
            xlim=(0, float(trial["duration_ms"])),
            ylim=(-0.5, 2 * ne - 0.5),
            xlabel="Time (ms)",
            ylabel="Target neuron",
        )
    raster.set_title("Digit 0 · Fine-tuned COBA · no penalty", pad=12, fontsize="medium")
    save(fig, "artificial")


def check_damping(rows, configurations):
    """The report compares TR01 and TR02 at a common voltage divisor."""
    for family, count in (("TR-01", 3), ("TR-02", 18)):
        for model in ("coba", "ping"):
            names = {
                row["name"] for row in rows
                if row["training_run_id"] == family and row["model"] == model
            }
            if len(names) != count or any(
                configurations[name]["v_grad_dampen"] != 1000 for name in names
            ):
                raise ValueError(f"{family} requires {count} {model} runs at divisor 1000")


def draw_encoding(cfg):
    """Illustrate the discrete Poisson encoder, independently of training trials."""
    # Local copy of the MNIST zero shown in exp183 Figure 2 (analyse/pixels.npy).
    pixels = plt.imread(OUT / "mnist-zero.png")
    if pixels.shape != (28, 28) or pixels.size != cfg["n_in"]:
        raise ValueError("Expected one greyscale MNIST image")
    peak, duration, dt = cfg["input_rate"], cfg["t_ms"], cfg["dt"]
    steps = round(duration / dt)
    probability = pixels.ravel() * peak * dt / 1000
    draws = np.random.default_rng(22).random((steps, pixels.size))
    times, channels = np.nonzero(draws < probability)

    fig = plt.figure()
    digit = fig.add_axes([0.04, 0.565, 0.34, 0.37])
    digit.imshow(pixels, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    digit.set_axis_off()
    rate = fig.add_axes([0.55, 0.65, 0.41, 0.265])
    rate.plot([0, 100], [0, peak], color=COLORS["ink"], lw=2)
    rate.scatter([0, 50, 100], [0, peak / 2, peak], color=COLORS["ink"],
                 clip_on=False, zorder=3)
    rate.set(xlim=(0, 100), ylim=(0, peak), xticks=[0, 50, 100],
             yticks=[0, peak / 2, peak], xlabel="Pixel intensity (%)", ylabel="Rate (Hz)")
    rate.yaxis.set_major_formatter("{x:g}")

    raster = fig.add_axes([0.145, 0.125, 0.815, 0.295])
    raster.scatter(times * dt, channels + 1, color=COLORS["ink"], s=5, linewidths=0)
    raster.set(xlim=(0, duration), ylim=(pixels.size, 1), yticks=[1, 392, 784],
               xlabel="Time (ms)", ylabel="Pixel number")
    for ax in (rate, raster):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=15)
    for x, y, letter, title in (
        (0.01, 0.97, "A", "MNIST digit"),
        (0.415, 0.97, "B", "From brightness to rate"),
        (0.01, 0.475, "C", "Example input spikes"),
    ):
        fig.text(x, y, letter, weight="bold", va="center")
        fig.text(x + 0.045, y, title, va="center")
    save(fig, "encoding")


def draw_architecture(cfg):
    """Show representative input and hidden units and all ten digit outputs."""
    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 648), ylim=(446, 0), aspect="equal")
    ax.set_axis_off()
    ink = COLORS["ink"]
    columns = [
        (83, "A", "Input", f'{cfg["n_in"]:,} channels', (127, 170, 213, 287, 330, 373)),
        (324, "B", "Hidden layer", f'{cfg["n_hidden"]:,} E neurons', (96, 139, 182, 225, 275, 318, 361, 404)),
        (565, "C", "Output", f'{cfg["n_out"]} digits', np.linspace(88, 412, cfg["n_out"])),
    ]
    for left, right in zip(columns, columns[1:]):
        x, xx = left[0], right[0]
        for y in left[-1]:
            for yy in right[-1]:
                ax.plot((x, xx), (y, yy), color=ink, alpha=0.28, lw=0.75, zorder=0)
        ax.annotate("", (xx-79, 24), (x+79, 24),
                    arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.4))
    for x, letter, label, size, positions in columns:
        ax.text(x, 24, f"{letter}   {label}", weight="bold", ha="center", va="center")
        ax.text(x, 53, size, ha="center", va="center", fontsize=16)
        for i, y in enumerate(positions):
            ax.add_patch(Circle((x, y), 14, ec=ink, fc=COLORS["paper"], lw=1.35))
            if letter == "C":
                ax.text(x, y, str(i), ha="center", va="center", fontsize=15)
        if letter != "C":
            ax.scatter([x]*3, [244, 250, 256], s=6, color=ink, zorder=4)
    save(fig, "architecture")


def draw_networks(configs):
    ping = configs["ping__canonical__seed42"]
    coba = configs["coba__canonical__seed42"]
    artificial = configs["coba_artificial__off__seed42"]
    sizes = tuple(ping[k] for k in ("n_in", "n_hidden", "n_out"))
    if sizes != (coba["n_in"], coba["n_hidden"], coba["n_out"]) or sizes != (
        artificial["n_input"], artificial["n_e"], artificial["n_output"]
    ):
        raise ValueError("Network layouts no longer share the same dimensions")
    if artificial["inhibition_method"] != "poisson_moment_matched_v1":
        raise ValueError("Check the artificial input label")

    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 648), ylim=(446, 0), aspect="equal")
    ax.set_axis_off()
    ink = COLORS["ink"]

    def connect(start, end, color=ink, inhibitory=False):
        ax.add_patch(FancyArrowPatch(
            start, end, shrinkA=0, shrinkB=0, mutation_scale=13, lw=1.35,
            arrowstyle="-[,widthB=0.41,lengthB=0" if inhibitory else "-|>",
            color=color,
        ))

    def population(x, y, label, size, color=ink):
        ax.add_patch(Circle((x, y), 34, ec=color, fc=COLORS["paper"], lw=1.2))
        ax.text(x, y-10, label, ha="center", va="center", color=color, fontsize=18)
        ax.text(x, y+11, f"{size:,}", ha="center", va="center", color=color, fontsize=15)

    layouts = [
        ("ping", "PING", 76),
        ("coba", "COBA", 204),
        ("coba_artificial", "Artificial I", 332),
    ]
    for row, (model, name, y) in enumerate(layouts):
        color = MODEL_COLORS[model]
        ax.text(22, y, "ABC"[row], weight="bold", va="center")
        ax.text(52, y, name, va="center", color=color)
        population(245, y, "E", sizes[1], color)
        if model == "ping":
            population(502, y, "I", ping["n_inh"], color)
            connect((277, y-11), (470, y-11))
            connect((470, y+11), (282, y+11), inhibitory=True)
        elif model == "coba":
            ax.text(502, y, "No inhibition", color=color, ha="center", va="center")
        else:
            ax.add_patch(FancyBboxPatch(
                (418, y-28), 168, 56, boxstyle="round,pad=0,rounding_size=6",
                ec=color, fc=COLORS["paper"], lw=1.2,
            ))
            ax.text(502, y, "Poisson inputs", color=color, ha="center", va="center")
            connect((418, y), (284, y), color, inhibitory=True)

    for x, label, inhibitory in ((154, "Excitation", False), (362, "Inhibition", True)):
        connect((x, 425), (x+45, 425), inhibitory=inhibitory)
        ax.text(x+56, 425, label, va="center", fontsize=16)
    save(fig, "networks")


def draw_baseline(folder, files, rows, curves):
    fig = plt.figure(figsize=(10, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.15, 1))
    top = fig.add_subplot(grid[0, :])
    top.set_title("A", loc="left", weight="bold", pad=10)
    top.set_title("Validation accuracy", pad=10)
    for row in rows:
        model, seed = row["model"], row["seed"]
        line = next(c for c in curves if c["name"] == row["name"])
        top.plot(
            line["epochs"], line["accuracy_pct"],
            color=MODEL_COLORS[model], ls={42: "-", 43: "--", 44: ":"}[seed],
            label=model.upper() if seed == 42 else None,
        )
    top.set(xlabel="Training epoch", ylabel="Accuracy (%)", xlim=(0, 50),
            ylim=(0, 100), yticks=range(0, 101, 25))
    top.legend(loc="lower right", ncol=2)

    probes = [(f"{m}__canonical__seed42", m.upper(), MODEL_COLORS[m]) for m in ("ping", "coba")]
    paired_rasters(fig, grid, folder, files, probes)
    save(fig, "baseline")


def paired_rasters(fig, grid, folder, files, probes):
    for col, (cell, title, color) in enumerate(probes):
        ax = fig.add_subplot(grid[1, col])
        ax.set_title("BC"[col], loc="left", weight="bold", pad=10)
        ax.set_title(title, color=color, pad=10)
        with np.load(folder / files[cell]) as trial:
            ne, ni = int(trial["ne"]), int(trial["ni"])
            for group, offset, population_color in (("e", 0, "ink"), ("i", ne, "red")):
                ax.scatter(
                    trial[f"{group}_times"], trial[f"{group}_cells"] + offset,
                    color=COLORS[population_color], s=0.65, linewidths=0, rasterized=True,
                )
            ax.axhline(ne - 0.5, color=COLORS["ink"], lw=0.6)
            ax.set_yticks([ne / 2, ne + ni / 2], ["E", "I"])
            ax.set(xlim=(0, float(trial["duration_ms"])), ylim=(-0.5, ne + ni - 0.5),
                   xlabel="Time (ms)", ylabel="Neuron" if col == 0 else "")


def draw_decay(folder, files, rows, configs):
    by_condition = {
        (configs[r["name"]]["tau_gaba_ms"], r["seed"]): r for r in rows
    }
    times = sorted({t for t, seed in by_condition})
    scores = np.array([[by_condition[t, seed]["acc"] for seed in (42, 43, 44)]
                       for t in times])
    fig = plt.figure(figsize=(10, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.15, 1))
    top = fig.add_subplot(grid[0, :])
    top.set_title("A", loc="left", weight="bold", pad=10)
    top.set_title("PING validation accuracy", pad=10)
    ink = MODEL_COLORS["ping"]
    top.plot(times, scores.mean(axis=1), color=ink, lw=2, label="Mean")
    top.scatter(np.repeat(times, scores.shape[1]), scores.ravel(), facecolors="white",
                edgecolors=ink, s=38, lw=1.4, zorder=3, label="Individual seeds")
    top.set_xticks(times, [f"{t:g}" for t in times])
    top.set(xlabel=r"GABA decay time $\tau_{\mathrm{GABA}}$ (ms)", ylabel="Accuracy (%)")
    top.legend(loc="lower left", frameon=False, fontsize=15)
    probes = [(by_condition[t, 42]["name"], f"{t:g} ms", ink)
              for t in (times[0], times[-1])]
    paired_rasters(fig, grid, folder, files, probes)
    save(fig, "decay")



def draw_ceilings(rows, curves, configs):
    """Pair final validation accuracy and E rate for the matched seed-42 runs."""
    history = {c["name"]: c for c in curves}
    cells = {r["name"]: r for r in rows if r["seed"] == 42}
    students = [name for name in cells if cells[name]["model"] == "coba_artificial"]
    students.sort(key=lambda name: configs[name]["rate_target_hz"] or float("inf"))
    targets = [configs[name]["rate_target_hz"] for name in students]
    if targets != [1, 2.5, 5, 10, 25, None]:
        raise ValueError("Expected the six TR02 targets")
    names = {
        "ping": [configs[name]["ping_cell"] for name in students],
        "coba": [configs[name]["coba_cell"] for name in students],
        "coba_artificial": students,
    }
    fig = plt.figure(figsize=(10, 7.2))
    learn = fig.add_axes([0.16, 0.72, 0.8, 0.19])
    accuracy = fig.add_axes([0.16, 0.415, 0.8, 0.18])
    rate = fig.add_axes([0.16, 0.11, 0.8, 0.18], sharex=accuracy)
    start = history[names["coba"][-1]]["epochs"][-1]
    for model, label, marker in (
        ("ping", "PING", "D"), ("coba", "COBA", "s"), ("coba_artificial", "Artificial I", "^")
    ):
        series = names[model]
        style = dict(color=MODEL_COLORS[model], marker=marker, ms=6, lw=1.6)
        line = history[series[-1]]
        adapted = model == "coba_artificial"
        learn.plot(
            np.asarray(line["epochs"]) + (start if adapted else 0),
            line["accuracy_pct"], label=label, markevery=1 if adapted else 5, **style,
        )
        # The selected checkpoint can precede the epoch of the saved firing rate.
        accuracy.plot([history[name]["accuracy_pct"][-1] for name in series], **style)
        rate.plot([cells[name]["rate_e"] for name in series], **style)
    learn.plot([start, start], [history[names[k][-1]]["accuracy_pct"][i]
               for k, i in (("coba", -1), ("coba_artificial", 0))],
               ls="--", color=COLORS["muted"], lw=1, zorder=0)
    learn.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
                 borderaxespad=0, frameon=False, fontsize=15)
    learn.set(xlim=(0, 61), ylim=(0, 100), yticks=[0, 50, 100], xlabel="Training epoch")
    accuracy.set(ylim=(55, 95), yticks=[60, 75, 90])
    rate.set(ylim=(0, 95), yticks=[0, 40, 80])
    for ax in (accuracy, rate):
        ax.set_xlabel("Excitatory rate target (Hz)")
    rate.set_xticks(range(len(targets)), ["Off" if t is None else f"{t:g}" for t in targets])
    for ax, letter, label in ((learn, "A", "Accuracy (%)"), (accuracy, "B1", "Accuracy (%)"),
                              (rate, "B2", "E rate (Hz)")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=14)
        ax.set_ylabel(label, fontsize=15)
        ax.yaxis.set_label_coords(-0.095, 0.5)
        ax.text(-0.195, 1, letter, transform=ax.transAxes, weight="bold", va="top")
    save(fig, "ceilings")


def draw_timestep(rows, curves, configs):
    """Match the two validation measurements at the final epoch for each seed."""
    history = {c["name"]: c for c in curves}
    pairs = {}
    for row in rows:
        name = row["name"]
        curve = history[name]
        if curve["epochs"][-1] != configs[name]["epochs"]:
            raise ValueError(f"Incomplete timestep history for {name}")
        pairs[configs[name]["dt"], row["seed"]] = (
            curve["accuracy_pct"][-1], row["rate_e"]
        )
    steps = sorted({dt for dt, seed in pairs})
    values = np.array([[pairs[dt, seed] for seed in (42, 43, 44)] for dt in steps])
    means = values.mean(axis=1)
    sem = values.std(axis=1, ddof=1) / np.sqrt(values.shape[1])

    fig, accuracy = plt.subplots(layout="constrained")
    rate = accuracy.twinx()
    ink = MODEL_COLORS["ping"]
    handles = []
    for index, (axis, label, marker, style, limit) in enumerate((
        (accuracy, "Validation accuracy (%)", "s", "--", 100),
        (rate, "Mean E rate (Hz)", "D", "-", 50),
    )):
        handles.append(axis.errorbar(
            steps, means[:, index], yerr=sem[:, index], color=ink,
            marker=marker, ms=8, markerfacecolor="white" if index == 0 else ink,
            linestyle=style, lw=2, capsize=4, label=label,
        ))
        axis.set(ylabel=label, ylim=(0, limit), yticks=np.linspace(0, limit, 6))
        axis.spines["top"].set_visible(False)
    accuracy.spines["left"].set_linestyle("--")
    rate.spines["left"].set_visible(False)
    rate.spines["right"].set_visible(True)
    accuracy.set_xscale("log")
    accuracy.set_xticks(steps, [f"{dt:g}" for dt in steps])
    accuracy.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    accuracy.set_xlabel("Integration timestep Δt (ms)")
    accuracy.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.60),
                    frameon=False, fontsize=16)
    save(fig, "step")


def learning_metrics_path(compute, paths, row):
    """Resolve the indexed TR-05 model or a flat historical recording."""
    name = row["name"]
    relative = Path(name if paths is None else paths[name])
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid recurrent learning model path")
    if paths is not None and (
        len(relative.parts) != 5
        or relative.parts[0] != "tr05"
        or relative.parts[-3:] != ("ping", "seeds", str(row["seed"]))
    ):
        raise ValueError(f"Unexpected TR-05 folder for {name}")
    return compute / relative / "metrics.json"


def draw_learning(compute, rows, curves):
    """Match exp180 Figure 4B using the final validation epoch of each TR05 run."""
    paths = json.loads((compute / "details.json").read_text()).get("unit_paths")
    conditions = (
        "frozen_ping",
        "trainable_ping_init",
        "trainable_small_init",
        "trainable_zero_init",
    )
    history = {c["name"]: c for c in curves}
    observations = {}
    for row in rows:
        name = row["name"]
        # The analysis export retains rates and accuracy curves. Contrast is
        # recorded alongside them in the pinned compute run's epoch history.
        metrics = json.loads(learning_metrics_path(compute, paths, row).read_text())
        final = metrics["epochs"][-1]
        curve = history[name]
        if (
            metrics["training_cell_name"] != name
            or metrics["training_run_id"] != "TR-05"
            or final["ep"] != curve["epochs"][-1]
            or final["ep"] != 50
            or final["acc"] != curve["accuracy_pct"][-1]
            or final["test_rate_e"] != row["rate_e"]
            or final["test_rate_i"] != row["rate_i"]
        ):
            raise ValueError(f"Inconsistent final TR05 measurements for {name}")
        contrast = final["contrast"]
        if contrast is None:
            if not final.get("contrast_reason"):
                raise ValueError("Missing reason for undefined reference contrast")
        elif type(contrast) not in (int, float) or not 0 <= contrast <= 1 + 1e-12:
            raise ValueError("Invalid reference contrast")
        observations[row["tag"], row["seed"]] = (
            contrast,
            row["rate_e"],
            row["rate_i"],
            final["acc"],
        )
    values = np.array(
        [[observations[tag, seed] for seed in (42, 43, 44)] for tag in conditions],
        dtype=float,
    )
    means = values.mean(axis=1)
    sem = values.std(axis=1, ddof=1) / np.sqrt(values.shape[1])
    labels = ["Frozen", "Standard", "10%", "Zero"]
    for j, group in enumerate(values[:, :, 0]):
        measured = group[np.isfinite(group)]
        count = len(measured)
        labels[j] += f"\n{count}/{len(group)}"
        means[j, 0] = measured.mean() if count else np.nan
        sem[j, 0] = measured.std(ddof=1) / np.sqrt(count) if count >= 2 else np.nan
    fig, rhythm = plt.subplots(layout="constrained")
    rates = rhythm.twinx()
    rates.spines["right"].set_visible(True)
    x = np.arange(len(conditions))
    ink, red = COLORS["ink"], COLORS["red"]
    handles = []
    for i, (axis, label, color) in enumerate(
        ((rhythm, "Rhythmicity", ink), (rates, "E rate", ink), (rates, "I rate", red))
    ):
        valid = np.isfinite(means[:, i])
        errors = sem[valid, i]
        handles.append(
            axis.bar(
                x[valid] + (i - 1) * 0.26,
                means[valid, i],
                width=0.23,
                label=label,
                facecolor=mpl.colors.to_rgba(color, 0.10 if i else 1),
                edgecolor=color,
                linewidth=1.2,
                yerr=errors if np.isfinite(errors).any() else None,
                capsize=3,
                error_kw={"ecolor": color, "elinewidth": 1.2},
            )
        )
    rhythm.set(
        ylim=(0, 1.5),
        yticks=[0, 0.3, 0.6, 0.9, 1.2],
        ylabel="Rhythmicity",
        xlim=(-0.55, 3.55),
        xlabel="Recurrent weight initialisation",
    )
    rhythm.set_xticks(x, labels)
    rates.set(ylim=(0, 125), ylabel="Per-neuron firing rate (Hz)")
    heights = (means[:, :3] + np.nan_to_num(sem[:, :3])) / [1.5, 125, 125]
    for j in x:
        rhythm.annotate(
            f"{means[j, 3]:.1f} ± {sem[j, 3]:.1f}%",
            (j, np.nanmax(heights[j])),
            xycoords=rhythm.get_xaxis_transform(),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=14,
        )
    rhythm.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.3,
    )
    save(fig, "learning")


def tr02_rows(rows):
    """Include the original analysis, which labelled the students TR-08."""
    parents = [r for r in rows if r["training_run_id"] == "TR-02"
               and r["model"] in ("coba", "ping")]
    students = [r for r in rows if r["training_run_id"] in ("TR-02", "TR-08")
                and r["model"] == "coba_artificial"]
    seeds = (42,) if len(students) == 6 else (42, 43, 44)
    expected = {(row["tag"], row["seed"]) for row in parents if row["seed"] in seeds}
    actual = {(row["tag"], row["seed"]) for row in students}
    if (len(parents) != 36 or len(students) != 6 * len(seeds)
            or len(actual) != len(students) or actual != expected):
        raise ValueError("Expected complete, matched TR-02 targets and seeds")
    return parents + students, students


def draw(folder):
    results = json.loads((folder / "results.json").read_text())
    rows = results["cells"]
    curves = json.loads((folder / "curves.json").read_text())["cells"]
    tr02, students = tr02_rows(rows)
    if len(rows) != 102 + len(students) or len(curves) != len(rows):
        raise ValueError("Expected 102 original models and all adaptations")
    configs = json.loads((folder / "cell-configurations.json").read_text())
    check_damping(rows, configs)
    draw_encoding(configs["ping__canonical__seed42"])
    draw_architecture(configs["ping__canonical__seed42"])
    draw_networks(configs)

    def select(n):
        return [r for r in rows if r["training_run_id"] == f"TR-{n:02d}"]

    draw_baseline(folder, results["raster_files"], select(1), curves)

    draw_ceilings(tr02, curves, configs)
    # Keep the original seed-42 comparison paired with its digit-zero replay.
    draw_artificial(folder, results["raster_files"], [r for r in students if r["seed"] == 42])
    draw_decay(folder, results["raster_files"], select(3), configs)
    draw_timestep(select(4), curves, configs)
    draw_learning(folder.parent / "compute", select(5), curves)

    draw_variable(select(6), curves)
    draw_strength(select(7))


def draw_variable(rows, curves):
    fig, ax = plt.subplots(layout="constrained")
    for r in rows:
        line = next(c for c in curves if c["name"] == r["name"])
        ax.plot(
            line["epochs"], line["accuracy_pct"],
            color=MODEL_COLORS[r["model"]],
            ls={42: "-", 43: "--", 44: ":"}[r["seed"]],
            label=f"PING · seed {r['seed']}",
        )
    ax.set(xlabel="Training epoch", ylabel="Accuracy (%)")
    ax.legend(loc="lower right")
    save(fig, "variable")


def draw_strength(rows):
    by_scale = {}
    for row in rows:
        scale = float(row["tag"].split("=")[1])
        by_scale.setdefault(scale, []).append(row["acc"])
    scales = sorted(by_scale)
    scores = np.array([by_scale[scale] for scale in scales])
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(scales, scores.mean(axis=1), color=MODEL_COLORS["ping"], lw=2,
            marker="o", ms=8, markerfacecolor="white", markeredgewidth=2)
    ax.set_xscale("log")
    ax.set_xticks(scales, [f"{scale:g}" for scale in scales])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set(xlabel="Initial input weight scale", ylabel="Accuracy (%)", ylim=(0, 100))
    save(fig, "strength")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive")
    render(parser.parse_args().archive)
