"""Redraw Figures 2–8 from the saved input-sharing evidence."""

import csv
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path as Curve
from matplotlib.ticker import MaxNLocator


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
    "savefig.dpi": 300,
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


def save_figure(fig, destination, formats=("svg", "png")):
    """Export fixed canvas dimensions; destination is a stem without extension."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        fig.savefig(destination.with_suffix("." + extension), facecolor=COLORS["paper"])


def plot_weights(fig, pathways):
    """Separate the two source circuits with a single horizontal rule."""
    chart = fig.add_axes([0.77, 0.125, 0.21, 0.775])
    rows = np.arange(len(pathways), dtype=float)
    half = len(rows) // 2
    rows[half:] += 0.8
    values, colors = zip(*pathways.values(), strict=True)
    chart.barh(rows, values, height=0.49, color=colors, linewidth=0)
    chart.set_yticks(rows, list(pathways))
    chart.tick_params(axis="y", length=0, pad=6)
    chart.set_ylim(rows[-1] + 0.5, -0.5)
    limit = max(2, np.ceil(max(values) * 2) / 2)
    if len(rows) == 10:
        chart.bar_label(chart.containers[0], fmt="%.3g", fontsize=10, padding=3)
        limit += 5
    chart.set_xlim(0, limit)
    chart.set_xticks([0, 5, 10, 15, 20])
    chart.xaxis.set_major_formatter("{x:g}")
    chart.set_xlabel("Weight per target (µS)")
    chart.axhline(half - 0.1, color=COLORS["rule"], lw=0.8)


def population_symbol(node):
    """Use X, E and I with the circuit as a subscript in both panels."""
    kind = "X" if node.startswith("drive_") else node[-1]
    return rf"\mathrm{{{kind}}}_{{\mathrm{{{node.split('_')[1]}}}}}"


def plot_network(data, output, pixels=None):
    sizes = data["sizes"]
    cfg = data["conditions"]["coupled"]
    weights = {(src, dst): value for src, dst, value in data["incoming_us"]}
    fig = plt.figure()
    ink, red, blue = (COLORS[key] for key in ("ink", "red", "blue"))
    # Equal coordinate scales keep the population symbols circular.
    ax = fig.add_axes([0, 0, 0.61, 1], xlim=(0, 395), ylim=(446, 0), aspect="equal")
    ax.set_axis_off()
    for x, letter, title in (
        (0.015, "A", "Circuit connections"),
        (0.65, "B", "Incoming weights"),
    ):
        fig.text(x, 0.955, letter, weight="bold", va="center")
        fig.text(x + 0.04, 0.955, title, va="center")

    pathways = {}
    for name, other, sign in (("A", "B", 1), ("B", "A", -1)):

        def point(x, y, sign=sign):
            return x, 220 + sign * (y - 220)

        def connect(src, dst, points, *, cross=False):
            inhibitory = src.endswith("_I")
            weight = weights.pop(
                (src, dst + (".inhibitory" if inhibitory else ".excitatory"))
            )
            label = rf"${population_symbol(src)}\,\to\,{population_symbol(dst)}$"
            color = blue if cross else red if inhibitory else ink
            pathways[label] = weight, color
            code = Curve.LINETO if len(points) == 2 else Curve.CURVE4
            path = Curve(
                [point(*p) for p in points], [Curve.MOVETO] + [code] * (len(points) - 1)
            )
            ax.add_patch(
                FancyArrowPatch(
                    path=path,
                    arrowstyle="-[,widthB=0.41,lengthB=0" if inhibitory else "-|>",
                    mutation_scale=12,
                    linewidth=1.25,
                    color=color,
                    linestyle=(0, (4, 3)) if cross else "-",
                    path_effects=[
                        effects.withStroke(linewidth=4, foreground=COLORS["paper"])
                    ]
                    if cross
                    else [],
                )
            )

        drive, e, i = f"drive_{name}", f"PING_{name}_E", f"PING_{name}_I"
        for x, node in ((88, drive), (193, e), (333, i)):
            cx, cy = point(x, 125)
            color = red if node == i else ink
            ax.add_patch(
                Circle(
                    (cx, cy),
                    37,
                    edgecolor=color,
                    facecolor=COLORS["paper"],
                    lw=1.2,
                    zorder=3,
                )
            )
            ax.text(
                cx,
                cy - 8,
                f"${population_symbol(node)}$",
                fontsize=19,
                ha="center",
                va="center",
                color=color,
                zorder=4,
            )
            ax.text(
                cx,
                cy + 12,
                f"{sizes[node]:,}",
                ha="center",
                va="center",
                color=color,
                zorder=4,
            )
        ax.text(
            *point(88, 65),
            f"{cfg['input_rates_hz'][drive]:g} Hz "
            + ("peak" if pixels is not None else "/ channel"),
            ha="center",
            va="center",
        )
        connect(drive, e, [(125, 125), (156, 125)])
        connect(e, i, [(228, 113), (298, 113)])
        connect(i, e, [(298, 137), (233, 137)])
        if pixels is not None:
            _, y = point(25, 125)
            ax.imshow(
                pixels.reshape(28, 28),
                extent=(4, 46, y + 21, y - 21),
                cmap="Greys",
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
        else:
            for node, x in ((e, 193), (i, 333)):
                connect(
                    node,
                    node,
                    [
                        (x - 12, 90),
                        (x - 49, 34),
                        (x + 49, 34),
                        (x + 12, 85 if node == i else 90),
                    ],
                )
        lane = 193 - sign * 11
        connect(e, f"PING_{other}_E", [(lane, 161), (lane, 279)], cross=True)
        connect(
            e,
            f"PING_{other}_I",
            [(221, 150), (258, 195), (333, 232), (333, 278)],
            cross=True,
        )

    if weights:
        raise ValueError(f"Unmapped network projections: {weights}")
    for y, label, color, style in (
        (196, "Excitation", ink, "-|>"),
        (220, "Inhibition", red, "-[,widthB=0.41,lengthB=0"),
        (244, "Coupling", blue, "-|>"),
    ):
        ax.add_patch(
            FancyArrowPatch(
                (12, y),
                (51, y),
                arrowstyle=style,
                color=color,
                linestyle=(0, (4, 3)) if color == blue else "-",
                mutation_scale=12,
                linewidth=1.25,
            )
        )
        ax.text(61, y, label, va="center")
    for x, label in (
        (70, "Input channels"),
        (193, "Excitatory neurons"),
        (333, "Inhibitory neurons"),
    ):
        ax.text(x, 419, label, ha="center", va="center")
    plot_weights(fig, pathways)
    save_figure(fig, output / "network")
    plt.close(fig)


def plot_rates(axis, rates, condition, control):
    keys = ("drive_A", "A_E", "A_I", "drive_B", "B_E", "B_I")
    rows = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    maximum = max(max(group.values()) for group in rates.values())
    limit = 10 * np.ceil(maximum / 10)
    for name, shift, color, alpha in (
        (control, -0.18, COLORS["muted"], 0.72),
        (condition, 0.18, COLORS["red"], 1.0),
    ):
        values = [rates[name][key] for key in keys]
        bars = axis.barh(
            rows + shift,
            values,
            height=0.30,
            color=color,
            alpha=alpha,
            label="Coupled" if name == condition else "Uncoupled",
        )
        axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=11)
    axis.set_title("E", loc="left", fontweight="bold", pad=12)
    axis.set_title("Mean firing rates", fontsize=13, fontweight="bold", pad=12)
    axis.legend(
        loc="upper center",
        ncol=2,
        fontsize=10.5,
        frameon=False,
        handlelength=0.85,
        handletextpad=0.4,
        columnspacing=0.7,
        borderaxespad=0.2,
    )
    axis.set_yticks(rows, ["XA", "EA", "IA", "XB", "EB", "IB"])
    axis.tick_params(axis="y", length=0, pad=5)
    axis.set(ylim=(6.1, -1.05), xlim=(0, limit * 1.32), xlabel="Rate (Hz)")
    axis.set_xticks([0, limit / 2, limit])
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=COLORS["rule"], linewidth=0.5, alpha=0.5)
    axis.axhline(2.8, color=COLORS["rule"], lw=0.8)


def plot_raster(
    spikes,
    phase,
    cfg,
    output,
    *,
    uncoupled_phase,
    limits,
    rates,
    condition,
    control,
    gamma_hz,
    windows,
    plv,
):
    fig = plt.figure(figsize=(10.6, 7.15))
    grid = fig.add_gridspec(
        2,
        3,
        left=0.08,
        right=0.985,
        bottom=0.105,
        top=0.92,
        width_ratios=(1, 1, 0.65),
        wspace=0.36,
        hspace=0.61,
    )
    a = fig.add_subplot(grid[0, 0])
    b = fig.add_subplot(grid[0, 1])
    freq = fig.add_subplot(grid[1, 0])
    delta = fig.add_subplot(grid[1, 1], sharex=freq)
    plot_rates(fig.add_subplot(grid[:, 2]), rates, condition, control)
    tick_ms = 1000 if cfg["duration_ms"] > 3000 else 500
    for axis, letter, title in [
        (a, "A", "Network A"),
        (b, "B", "Network B"),
        (freq, "C", "Frequency (5-cycle mean)"),
        (delta, "D", "Unwrapped phase (A − B)"),
    ]:
        axis.set_title(letter, loc="left", weight="bold", pad=12)
        axis.set_title(title, fontsize=12, weight="bold", pad=12)
        if axis in (a, b):
            axis.set_axis_off()
            axis.text(
                0.5, -0.17, "Time (s)", transform=axis.transAxes, ha="center", va="top"
            )
            continue
        axis.axvline(cfg["onset_ms"], color=COLORS["blue"], ls="--", lw=1, zorder=4)
        axis.set(
            xlim=(0, cfg["duration_ms"]),
            xticks=np.arange(0, cfg["duration_ms"] + 1, tick_ms),
            xlabel="Time (ms)",
        )
        axis.tick_params(labelsize=11)
        if tick_ms == 1000:
            axis.xaxis.set_major_formatter(lambda t, _: f"{t / 1000:g}")
            axis.set_xlabel("Time (s)")
    for name, color, marker in (("A", "blue", "o"), ("B", "red", "^")):
        freq.plot(
            phase[f"{name}_interval_midpoint_ms"],
            phase[f"{name}_moving_average_hz"],
            color=COLORS[color],
            lw=1.25,
            marker=marker,
            ms=2.7,
            mew=0,
            alpha=0.86,
            label=name + "E",
        )
    freq.set(ylabel="Frequency (Hz)", ylim=(0, 150), yticks=np.arange(0, 151, 50))
    freq.grid(axis="y", color=COLORS["rule"], lw=0.5)
    freq.set_axisbelow(True)
    freq.legend(
        loc="upper right",
        fontsize=10.5,
        markerscale=1.8,
        ncol=2,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.8,
        frameon=False,
    )
    ne, ni = (spikes["A_" + pop].shape[-1] for pop in "EI")
    gap = round(ne * 0.22)
    for axis, name in zip((a, b), ("A", "B"), strict=True):
        for window, left in (("first", 0), ("last", 0.57)):
            start, end = windows[window]
            first, stop = (round(t / cfg["dt_ms"]) for t in (start, end))
            part = axis.inset_axes([left, 0, 0.43, 1])
            part.set(
                xlim=(start, end), ylim=(-2, ne + gap + ni + 2), xticks=[start, end]
            )
            part.xaxis.set_major_formatter(lambda t, _: f"{t / 1000:g}")
            part.tick_params(labelsize=11)
            if window == "first":
                part.set(
                    yticks=[ne / 2, ne + gap + ni / 2],
                    yticklabels=["E", "I"],
                    ylabel="Neuron",
                )
            else:
                part.spines["left"].set_visible(False)
                part.set_yticks([])
            for pop, offset, color in (
                ("E", 0, COLORS["ink"]),
                ("I", ne + gap, COLORS["red"]),
            ):
                step, neuron = np.nonzero(spikes[f"{name}_{pop}"][first:stop, 0])
                part.scatter(
                    (step + first) * cfg["dt_ms"],
                    neuron + offset,
                    s=0.78 if ne > 100 else 4,
                    rasterized=ne > 100,
                    marker=".",
                    linewidths=0,
                    color=color,
                )
            frequency = gamma_hz[window][name]
            if frequency is not None:
                part.annotate(
                    rf"$f$={frequency:.1f} Hz$^*$",
                    xy=(0.5, ne - 1),
                    xycoords=("axes fraction", "data"),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                )
        for x in (0.487, 0.513):
            axis.plot(
                [x - 0.01, x + 0.01],
                [-0.025, 0.025],
                transform=axis.transAxes,
                clip_on=False,
                color=COLORS["ink"],
                lw=1.1,
            )
    for trace, color, line, alpha, label in (
        (uncoupled_phase, "muted", "--", 0.72, "Uncoupled Control"),
        (phase, "red", "-", 1, "Coupled"),
    ):
        delta.plot(
            trace["time_ms"],
            trace["unwrapped_cycles"],
            color=COLORS[color],
            linestyle=line,
            alpha=alpha,
            label=label,
        )
    delta.set_ylabel("Cycles")
    delta.legend(
        loc="upper left",
        fontsize=10.5,
        handlelength=1.6,
        handletextpad=0.45,
        frameon=True,
        framealpha=0.9,
        edgecolor="none",
        labelspacing=0.35,
        borderpad=0.22,
    )
    if condition == "swapped_reciprocal":
        delta.margins(y=0.05)
    else:
        delta.set_ylim(limits)
    delta.text(
        0.96,
        0.34 if plv > 0.9 else 0.12,
        f"PLV = {plv:.3f}",
        transform=delta.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
        color=COLORS["red"],
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor=COLORS["paper"],
            edgecolor=COLORS["rule"],
            linewidth=0.8,
        ),
    )
    delta.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    delta.grid(axis="y", color=COLORS["rule"], lw=0.5)
    delta.set_axisbelow(True)
    save_figure(fig, output)
    plt.close(fig)


SLOT = ROOT.parent / "data/live"
D = SLOT / "analyse"
out = ROOT / "assets/figures"


def read(name):
    with (D / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def label(v):
    return f"{v:g}".replace("-", "−")


def save(fig, key):
    save_figure(fig, out / key, formats=("svg", "png"))
    plt.close(fig)


def curve():
    rows = read("moderate")
    x = [float(t["rho"]) for t in rows]
    fig, ax = plt.subplots(figsize=(8.6, 5.55))
    fig.subplots_adjust(left=0.13, bottom=0.15, right=0.965, top=0.965)
    for field, col, ls, marker, lab in [
        ("plv", "red", "-", "o", "Reciprocal coupling"),
        ("control_plv", "muted", "--", "s", "Uncoupled control"),
    ]:
        color = COLORS[col]
        for s in range(8801, 8809, 2):
            ax.scatter(
                x,
                [float(t[field + str(s)]) for t in rows],
                marker=marker,
                s=19,
                facecolors="none",
                edgecolors=color,
                linewidths=0.9,
                alpha=0.8,
            )
        ax.plot(
            x,
            [float(t[field]) for t in rows],
            ls=ls,
            color=color,
            lw=2,
            marker=marker,
            ms=6,
            label=lab,
        )
    ax.set(
        xlim=(-0.019, 0.6),
        ylim=(0, 1.04),
        xticks=x,
        xticklabels=[f"{r:.3f}" for r in x],
        yticks=np.linspace(0, 1, 6),
        ylabel="Phase locking value (PLV)",
        xlabel="Mean input correlation within each network",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=COLORS["rule"], lw=0.6)
    ax.legend(loc="upper right", frameon=False)
    save(fig, "moderate")


def edges(values):
    return np.r_[
        values[0] - (values[1] - values[0]) / 2,
        (values[1:] + values[:-1]) / 2,
        values[-1] + (values[-1] - values[-2]) / 2,
    ]


def draw():
    rows = [{k: float(v) for k, v in x.items()} for x in read("uniform_cells")]
    grid = {(x["rho"], x["k"], x["gap"]): x for x in rows}
    rs = sorted({x["rho"] for x in rows})
    ks = np.array(sorted({x["k"] for x in rows}))
    ds = np.array(sorted({x["gap"] for x in rows}))
    assert len(grid) == 1092
    weights = {(float(t["k"]), float(t["e"])) for t in read("coupling")}
    assert len(weights) == len(ks)
    us = np.array([dict(weights)[k] for k in ks])
    assert np.allclose(np.diff(us), 0.014 / 0.45)
    xe, ye = edges(ds), edges(us)
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 6.85))
    fig.subplots_adjust(
        left=0.077, right=0.982, top=0.92, bottom=0.14, hspace=0.39, wspace=0.29
    )
    for j, rho in enumerate(rs):
        ax = axes.flat[j]
        z = np.array([[grid[rho, k, d]["plv"] for d in ds] for k in ks])
        im = ax.pcolormesh(
            xe,
            ye,
            z,
            cmap="Greys",
            vmin=0,
            vmax=1,
            shading="flat",
            edgecolors="face",
            linewidth=0,
            rasterized=True,
        )
        ax.set_title(
            f"{'ABCDEFG'[j]}    r = {rho:.3f}",
            loc="left",
            pad=8,
            weight="bold",
            fontsize=12,
        )
        ax.set_xticks(ds[::2], [label(d) for d in ds[::2]])
        ax.set_yticks(
            us[[0, 2, 4, 6, 8, 11]], ["0"] + [f"{g:.3f}" for g in us[[2, 4, 6, 8, 11]]]
        )
        ax.tick_params(length=0, pad=5, labelsize=10)
        ax.spines[:].set_visible(False)

        ax.set(xlim=(xe[0], xe[-1]), ylim=(ye[0], ye[-1]))
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(0.05, 0.84, "Mean PLV", weight="bold", fontsize=12, transform=ax.transAxes)
    cb = fig.colorbar(
        im,
        cax=ax.inset_axes([0.05, 0.68, 0.88, 0.08]),
        orientation="horizontal",
        ticks=np.linspace(0, 1, 6),
    )
    ax.text(
        0.05,
        0.4,
        "r = input correlation\nFour trials per cell\nIncludes irregular rhythms",
        va="top",
        linespacing=1.5,
        transform=ax.transAxes,
        fontsize=12,
    )
    cb.outline.set_visible(False)
    fig.text(
        0.018,
        0.49,
        "Total cross-network conductance per E neuron (µS)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=12,
    )
    fig.text(
        0.53,
        0.063,
        "Peak pixel rate difference, A minus B (Hz)",
        ha="center",
        fontsize=12,
    )
    save(fig, "uniform_plv")


def inputs(v):
    fig = plt.figure(figsize=(9, 6.2))
    fig.text(0.07, 0.94, "A    Learned receptive fields", weight="bold")
    for i in range(2):
        ax = fig.add_axes([0.105 + 0.235 * i, 0.635, 0.16, 0.235])
        im = ax.imshow(
            v["w"][i], vmin=0, vmax=v["w"].max(), cmap="Greys", interpolation="nearest"
        )
        ax.set(xticks=[0, 9, 18, 27], yticks=[0, 9, 18, 27])
        ax.tick_params(labelsize=9, pad=2, length=3)
        ax.set_xlabel("x (pixels)", fontsize=10, labelpad=1)
        ax.set_ylabel("y (pixels)", fontsize=10, labelpad=1)
        ax.set_title(f"Neuron {i + 1}", fontsize=11, pad=3)
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.135, 0.515, 0.33, 0.018]), orientation="horizontal"
    )
    cb.set_label("Weight (µS)", fontsize=11)
    cb.ax.tick_params(labelsize=10)
    ax = fig.add_axes([0.61, 0.55, 0.36, 0.33])
    ax.set_title(
        "B    Input correlations", loc="left", weight="bold", pad=13, fontsize=13
    )
    ax.stairs(v["freq"], v["bins"], fill=True, color=COLORS["muted"])
    ax.axvline(0.581, color=COLORS["red"], ls="--")
    ax.text(
        0.05,
        0.86,
        "Mean 0.581",
        transform=ax.transAxes,
        color=COLORS["red"],
        fontsize=11,
    )
    ax.set(xlim=(-0.15, 1), xlabel="Pairwise correlation", ylabel="Neuron pairs (%)")
    ax = fig.add_axes([0.12, 0.11, 0.85, 0.23])
    ax.set_title(
        "C    Weighted input to the same two neurons",
        loc="left",
        weight="bold",
        fontsize=13,
        pad=12,
    )
    for i, c in enumerate(["ink", "blue"]):
        ax.plot(
            np.arange(60) * 5 + 2.5,
            v["traces"][:, i],
            color=COLORS[c],
            label=f"Neuron {i + 1}",
            lw=1.3,
            ls=["-", "--"][i],
        )
    ax.set(
        xlim=(0, 300),
        ylim=(0, v["traces"].max() * 1.25),
        xlabel="Time from start of measurement (ms)",
        ylabel="Input (µS)",
    )
    ax.legend(ncol=2, fontsize=10)
    save(fig, "inputs")


def sharing(v):
    fig, axs = plt.subplots(
        3, 2, figsize=(9, 6.2), sharex=True, gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(
        left=0.095, right=0.97, top=0.81, bottom=0.15, wspace=0.31, hspace=0.57
    )
    fig.text(0.095, 0.94, "A    Input to 20 neurons", weight="bold")
    fig.text(0.635, 0.94, "B    Mean across 1,024 neurons", weight="bold")
    for j, title in enumerate(
        [
            "Shared spikes     r = 0.581",
            "Partly shared     r = 0.235",
            "Independent spikes     r ≈ 0",
        ]
    ):
        ax, b = axs[j]
        ax.set_title(title, loc="left", fontsize=12, pad=5)
        im = ax.imshow(
            v["heat"][j],
            aspect="auto",
            extent=[0, 300, 20.5, 0.5],
            cmap="Greys",
            interpolation="none",
            vmin=0,
            vmax=0.8,
        )
        ax.set(yticks=[1, 10, 20], ylabel="E neuron")
        b.plot(np.arange(60) * 5 + 2.5, v["means"][j], color=COLORS["blue"], lw=1.4)
        b.set(xlim=(0, 300), ylim=(0, 0.4), yticks=[0, 0.2, 0.4], ylabel="Input (µS)")
        for a in [ax, b]:
            a.tick_params(labelsize=11)
            if j == 2:
                a.set_xlabel("Time from measurement onset (ms)", fontsize=11)
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([0.33, 0.945, 0.15, 0.016]),
        orientation="horizontal",
        ticks=[0, 0.4, 0.8],
    )
    cb.ax.tick_params(labelsize=9, length=2)
    cb.set_label("Input conductance (µS)", fontsize=10, labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    save(fig, "sharing")


def render():
    with style("slides"), plt.rc_context({"font.size": 13}):
        plot_network(
            json.loads((D / "deck_network.json").read_text()),
            out,
            np.load(D / "pixels.npy"),
        )
        for key in ["weak", "private"]:
            case = json.loads((D / f"deck_{key}.json").read_text())
            with np.load(D / f"deck_{key}.npz") as raw:
                for group in ("phase", "uncoupled_phase", "spikes"):
                    case[group] = {
                        k[len(group) + 1 :]: raw[k]
                        for k in raw
                        if k.startswith(group + "_")
                    }
                plot_raster(**case, output=out / key, limits=(-1.5, 10))
        with np.load(D / "deck_inputs.npz") as v:
            inputs(v)
            sharing(v)
        with plt.rc_context(
            {
                "font.size": 12,
                "axes.labelsize": 12,
                "xtick.labelsize": 11,
                "ytick.labelsize": 11,
            }
        ):
            curve()
            draw()


if __name__ == "__main__":
    with operation_lock(SLOT.parent):
        fingerprints = json.loads((SLOT / "fingerprints.json").read_text())
        analysis = json.loads((SLOT / "analyse/details.json").read_text())
        compute = json.loads((SLOT / "compute/run.json").read_text())
        if (
            analysis["inputs"]["compute"]["run_id"] != compute["id"]
            or compute["experiment"] != ROOT.parent.name
        ):
            raise ValueError("Analysis and compute provenance disagree")
        render()
        manifest = dict(
            schema="pinglab.report-evidence/v1",
            kind="experiment",
            experiment="exp183",
            analysis_run="exp183/live/analyse",
            compute_runs={"compute": "exp183/live/compute"},
            fingerprints=fingerprints,
        )
        (ROOT / "assets/evidence.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
