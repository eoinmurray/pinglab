"""Render saved exp025 analysis; never simulate, aggregate or publish.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed Pingstore run.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from experiments import theme
from experiments.exp025.code.custom import inputs
from experiments.exp025.code.custom.network_artifacts import copy_circuits
from experiments.exp025.code.recipe import MODELS
from pingstore.library import PingstoreError, write_json_atomic
from snnlab import viz

DEFAULT_FORMATS = ("svg", "pdf")
MODEL_LABELS = {"coba": "Loop-off", "ping": "Loop-on"}


def schematic_diagrams():
    """Lay out the documented model; these are illustrations, not execution evidence."""
    specifications = [
        {
            "name": "coba",
            "title": "Loop-off classifier",
            "nodes": [
                ("X", "Poisson spikes", "input", (-360, 0)),
                ("E", "Excitatory neurons", "population", (0, 0)),
                ("R", "Class readout", "population", (360, 0)),
            ],
            "edges": [("X", "E", "excitatory"), ("E", "R", "signal")],
        },
        {
            "name": "ping",
            "title": "Loop-on classifier",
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
    ]
    diagrams = {}
    ports = dict(
        top_left=(0.25, 0),
        top_right=(0.75, 0),
        bottom_left=(0.25, 1),
        bottom_right=(0.75, 1),
    )
    for spec in specifications:
        visual = viz.Diagram(
            name="exp025_" + spec["name"],
            title=spec["title"],
            nodes=tuple(
                viz.DiagramNode(identifier, identifier, detail, "", kind=kind)
                for identifier, detail, kind, _ in spec["nodes"]
            ),
            edges=tuple(
                viz.DiagramEdge(
                    source,
                    target,
                    id=source + "_to_" + target,
                    role="signal" if role == "average" else role,
                )
                for source, target, role in spec["edges"]
            ),
            metadata=dict(
                view="illustrative documented model; no historical bundle reconstructed"
            ),
        )
        positions = {
            identifier: position for identifier, _, _, position in spec["nodes"]
        }
        routes = {}
        for source, target, role in spec["edges"]:
            label = (
                r"$\langle V-E_L\rangle_t$"
                if role == "average"
                else rf"$W_{{{target},{source}}}$"
            )
            if (source, target) == ("E", "I"):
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
                for identifier, position in positions.items()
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


def draw_schematics():
    """Regenerate report-local SVG illustrations without executing scientific stages."""
    destination = Path(__file__).parent.parent / "report" / "images"
    destination.mkdir(exist_ok=True)
    with matplotlib.rc_context({"savefig.bbox": None}):
        for name, diagram in schematic_diagrams().items():
            viz.render_diagram(diagram, destination / (name + "-network.svg"))


def save_figure(fig, stem, formats=DEFAULT_FORMATS) -> list[Path]:
    """Write *fig* to <stem>.<ext> for each ext in *formats*.

    *stem* is a path without an extension (a trailing .png/.pdf/.svg is
    stripped, so existing call sites that pass "foo.png" keep working).
    Format is inferred from the extension; rcParams (dpi, bbox, fonttype)
    come from the active theme profile.
    """
    stem = Path(stem)
    if stem.suffix:
        stem = stem.with_suffix("")
    out: list[Path] = []
    for ext in formats:
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p)
        out.append(p)
    return out


def present(identity, *, run_id=None):

    source = inputs.source(REPO, identity, "analyse")
    result = inputs.analysis_evidence(REPO, source)
    with inputs.execution(
        REPO,
        "present",
        sources={"analysis": source},
        run_id=run_id,
        configuration={
            "schema": "exp025.presentation/v2",
            "scientific_review": "deferred",
        },
    ) as run:
        theme.set_paper_mode(True)
        out = run.export
        plot_rate_target_p_fgamma(
            result["rate_target_p_fgamma"], out / "theta_p_fgamma"
        )
        fig_results_compound(
            result["frontier_statistics"],
            result["plot_data"]["baseline"],
            source.export / "raster__coba.npz",
            source.export / "raster__ping.npz",
            out / "results_compound",
        )
        plot_low_w_in(
            result["low_w_in_sweep"],
            result["plot_data"]["low_w_in"],
            out / "low_w_in_sweep",
        )
        plot_w_in_scale_sweep(
            result["w_in_scale_sweep"],
            result["plot_data"]["scale_crossing"],
            out / "w_in_scale_sweep",
        )
        plot_w_in_scale_sweep_vs_rate(
            result["w_in_scale_sweep"], out / "w_in_scale_sweep_vs_rate"
        )
        write_json_atomic(
            out / "numbers.json", {**(result), "circuit_files": copy_circuits(run)}
        )
    return run.run_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--run-id")
    a = p.parse_args()
    try:
        present(a.source, run_id=a.run_id)
    except (PingstoreError, OSError, KeyError, ValueError) as exc:
        p.exit(1, f"exp025 present: {exc}\n")


MODEL_COLORS = {"coba": theme.DEEP_RED, "ping": theme.INK_BLACK}
MODEL_MARKERS = {"coba": "s", "ping": "D"}
SCALE_STYLES = {
    "coba@rt1hz": ("Loop-off (1 Hz target)", theme.DEEP_RED, "s", "-"),
    "ping@rt1hz": ("Loop-on (1 Hz target)", theme.INK_BLACK, "o", "-"),
}


def plot_rate_target_p_fgamma(
    rows: list[dict],
    out_path: Path,
) -> None:
    """4-panel decomposition vs rate target (Hz):
    (top-left)  p vs rate target (PING only) — the per-cycle participation gate
    (top-right) f_γ vs rate target (PING only) — biophysics, untouched by rate target
    (bottom-left)  E rate vs rate target (both architectures); overlay p · f_γ
    (bottom-right) accuracy vs rate target (both architectures)"""
    theme.apply()

    def by_model(model: str) -> list[dict]:
        sub = [
            r for r in rows if r["model"] == model and r["rate_target_hz"] is not None
        ]
        sub.sort(key=lambda r: r["rate_target_hz"])
        return sub

    ping = by_model("ping")
    coba = by_model("coba")

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.018), dpi=150)
    (ax_p, ax_fg), (ax_r, ax_a) = axes

    if ping:
        ping_pf = [
            r for r in ping if r.get("p") is not None and r.get("f_gamma") is not None
        ]
        xs = [r["rate_target_hz"] for r in ping_pf]
        ax_p.plot(
            xs, [r["p"] for r in ping_pf], marker="o", color=theme.INK_BLACK, lw=1.5
        )
        ax_fg.plot(
            xs,
            [r["f_gamma"] for r in ping_pf],
            marker="s",
            color=theme.DEEP_RED,
            lw=1.5,
        )
        xs_all = [r["rate_target_hz"] for r in ping]
        ax_r.plot(
            xs_all,
            [r["e_rate"] for r in ping],
            marker="o",
            color=theme.INK_BLACK,
            lw=1.5,
            label="Loop-on E (measured)",
        )
        # Predicted overlay stays greyscale-safe: near-black ink is reserved for the
        # measured trace, red is the single accent (COBA), so the prediction is grey
        # dashed with its own marker rather than a second chromatic hue (H13).
        ax_r.plot(
            xs,
            [r["p_times_f_gamma"] for r in ping_pf],
            marker="^",
            color=theme.GREY_MID,
            lw=1.5,
            ls="--",
            label="p × f_γ (predicted)",
        )
        ax_a.plot(
            xs_all,
            [r["acc"] for r in ping],
            marker="o",
            color=theme.INK_BLACK,
            lw=1.5,
            label="Loop-on",
        )

    if coba:
        xs = [r["rate_target_hz"] for r in coba]
        ax_r.plot(
            xs,
            [r["e_rate"] for r in coba],
            marker="s",
            color=theme.DEEP_RED,
            lw=1.5,
            label="Loop-off E",
        )
        ax_a.plot(
            xs,
            [r["acc"] for r in coba],
            marker="s",
            color=theme.DEEP_RED,
            lw=1.5,
            label="Loop-off",
        )

    for ax in (ax_p, ax_fg, ax_r, ax_a):
        ax.set_xlabel("rate target (Hz)", fontsize=theme.SIZE_LABEL)
        ax.invert_xaxis()  # tightest penalty on the right read left → right
    ax_p.set_ylabel("p (per-cycle participation)", fontsize=theme.SIZE_LABEL)
    ax_p.set_title(
        "Participation gate vs rate target (loop-on)", fontsize=theme.SIZE_TITLE
    )
    ax_p.set_ylim(bottom=0)
    ax_fg.set_ylabel("f_γ (Hz)", fontsize=theme.SIZE_LABEL)
    ax_fg.set_title(
        "Gamma frequency vs rate target (loop-on)", fontsize=theme.SIZE_TITLE
    )
    ax_fg.set_ylim(bottom=0)
    ax_r.set_ylabel("E firing rate (Hz)", fontsize=theme.SIZE_LABEL)
    ax_r.set_title(
        "E rate vs rate target — measured vs p · f_γ", fontsize=theme.SIZE_TITLE
    )
    ax_r.set_ylim(bottom=0)
    ax_r.legend(fontsize=theme.SIZE_LABEL, frameon=False, loc="upper left")
    ax_a.set_ylabel("Test accuracy (%)", fontsize=theme.SIZE_LABEL)
    ax_a.set_title("Accuracy vs rate target", fontsize=theme.SIZE_TITLE)
    ax_a.set_ylim(0, 100)
    ax_a.legend(fontsize=theme.SIZE_LABEL, frameon=False, loc="lower left")

    # No baked-in suptitle: the caption carries the takeaway (HOUSESTYLE H17).
    theme.label_panels(axes.flat)
    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def plot_low_w_in(rows: list[dict], curves: dict, out_path: Path) -> None:
    """2 rows × 3 cols. One column per --w-in init. Top row: per-epoch
    accuracy. Bottom row: per-epoch firing rates with E (black) and I
    (red) overlaid. Reads per-epoch traces from each run's metrics.json."""
    theme.apply()
    n = len(rows)
    # Fixed 16:9 at column width (HOUSESTYLE H12) — one aspect across the writeup.
    # The earlier n-dependent height collapsed to a wide strip whose two stacked
    # y-axis labels overprinted each other; a taller frame gives each row room.
    fig, axes = plt.subplots(
        2,
        n,
        figsize=(6.9, 3.881),
        dpi=150,
        sharex=True,
    )
    rate_max = 0.0
    for col, row in enumerate(rows):
        curve = curves[f"{row['w_in']:g}"]
        epochs = curve["epochs"]
        acc_mean, rate_e_mean, rate_i_mean = [
            np.array(curve[k]) for k in ("acc_mean", "rate_e_mean", "rate_i_mean")
        ]
        rate_max = max(rate_max, curve["rate_max"])
        ax_acc = axes[0, col]
        ax_rate = axes[1, col]
        ax_acc.plot(epochs, acc_mean, color=theme.INK_BLACK, lw=1.5)
        if row["n_seeds"] > 1:
            acc_sem = np.array(curve["acc_sem"])
            ax_acc.fill_between(
                epochs,
                acc_mean - acc_sem,
                acc_mean + acc_sem,
                color=theme.INK_BLACK,
                alpha=0.16,
                linewidth=0,
            )
        ax_acc.axhline(10.0, color=theme.GREY_MID, lw=0.6, ls=":", alpha=0.5)
        ax_acc.set_ylim(0, 100)
        ax_acc.set_title(
            f"$W_\\text{{in}}$ = {row['w_in']:g}",
            fontsize=theme.SIZE_TITLE,
        )
        ax_rate.plot(epochs, rate_e_mean, color=theme.INK_BLACK, lw=1.5, label="E")
        ax_rate.plot(epochs, rate_i_mean, color=theme.DEEP_RED, lw=1.5, label="I")
        if row["n_seeds"] > 1:
            for mean, key, color in (
                (rate_e_mean, "rate_e_sem", theme.INK_BLACK),
                (rate_i_mean, "rate_i_sem", theme.DEEP_RED),
            ):
                sem = np.array(curve[key])
                ax_rate.fill_between(
                    epochs,
                    mean - sem,
                    mean + sem,
                    color=color,
                    alpha=0.14,
                    linewidth=0,
                )
        ax_rate.set_xlabel("Epoch", fontsize=theme.SIZE_LABEL)
        if col == 0:
            ax_acc.set_ylabel("Test accuracy (%)", fontsize=theme.SIZE_LABEL)
            ax_rate.set_ylabel("Firing rate (Hz)", fontsize=theme.SIZE_LABEL)
            ax_rate.legend(fontsize=theme.SIZE_LABEL, frameon=False, loc="upper left")

    for col in range(n):
        axes[1, col].set_ylim(0, rate_max * 1.1 if rate_max > 0 else 1.0)

    # No baked-in suptitle: the caption carries the takeaway (HOUSESTYLE H17). The
    # per-column $W_"in"$ headers identify the panels.
    theme.label_panels(axes.flat)
    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def _plot_scale_series(
    axes,
    rows: list[dict],
    *,
    x_key: str,
    y_keys: tuple[str, ...],
    sort_key: str | None = None,
    mark_trained: bool = False,
) -> None:
    for cell, (label, color, marker, linestyle) in SCALE_STYLES.items():
        selected = [row for row in rows if row["cell"] == cell]
        if sort_key is not None:
            selected.sort(key=lambda row: row[sort_key])
        if not selected:
            continue
        xs = [row[x_key] for row in selected]
        style = {
            "marker": marker,
            "color": color,
            "lw": 1.5,
            "ls": linestyle,
            "label": label,
        }
        for axis, key in zip(axes, y_keys, strict=True):
            axis.plot(xs, [row[key] for row in selected], **style)
        if not mark_trained:
            continue
        trained = next(
            (row for row in selected if abs(row["scale"] - 1.0) < 1e-6), None
        )
        if trained is None:
            continue
        star = {
            "marker": "*",
            "color": color,
            "markersize": 16,
            "markeredgecolor": theme.INK_BLACK,
            "markeredgewidth": 0.7,
            "linestyle": "None",
            "zorder": 5,
        }
        for axis, key in zip(axes, y_keys, strict=True):
            axis.plot([trained[x_key]], [trained[key]], **star)


def plot_w_in_scale_sweep(
    rows: list[dict], f_star_s: float | None, out_path: Path
) -> None:
    """Six-panel: CE loss, penalty, total loss, accuracy, E rate, I rate
    vs W_in scale. One curve per (model, rate_target_hz) cell."""
    theme.apply()
    fig, axes_2d = plt.subplots(2, 3, figsize=(6.9, 4.6), dpi=150)
    axes = axes_2d.flatten()
    for ax in axes:
        ax.set_xlabel("$W_\\text{in}$ scale $s$", fontsize=theme.SIZE_LABEL)
        ax.axvline(1.0, color=theme.GREY_MID, lw=0.6, ls="--", alpha=0.7)
        if f_star_s is not None:
            ax.axvline(f_star_s, color=theme.INK_BLACK, lw=0.8, ls=":", alpha=0.7)
    _plot_scale_series(
        axes,
        rows,
        x_key="scale",
        y_keys=("loss", "penalty", "total_loss", "acc", "rate_e", "rate_i"),
    )
    axes[0].set_ylabel("Test cross-entropy", fontsize=theme.SIZE_LABEL)
    axes[0].set_title("CE loss", fontsize=theme.SIZE_TITLE)
    if f_star_s is not None:
        ylim = axes[0].get_ylim()
        axes[0].text(
            f_star_s,
            ylim[1] * 0.95,
            "$\\approx f^\\star$",
            ha="left",
            va="top",
            fontsize=theme.SIZE_ANNOTATION,
            color=theme.INK_BLACK,
        )
    axes[1].set_ylabel("Spike-budget penalty", fontsize=theme.SIZE_LABEL)
    axes[1].set_title("Penalty", fontsize=theme.SIZE_TITLE)
    axes[1].set_ylim(0, 4.0)
    axes[2].set_ylabel("CE + penalty", fontsize=theme.SIZE_LABEL)
    axes[2].set_title("Training-objective loss", fontsize=theme.SIZE_TITLE)
    axes[2].set_ylim(0, 4.0)
    axes[3].set_ylabel("Test accuracy (%)", fontsize=theme.SIZE_LABEL)
    axes[3].set_ylim(0, 100)
    axes[3].axhline(10.0, color=theme.GREY_MID, lw=0.6, ls=":", alpha=0.5)
    axes[3].set_title("Accuracy", fontsize=theme.SIZE_TITLE)
    axes[4].set_ylabel("E rate (Hz)", fontsize=theme.SIZE_LABEL)
    axes[4].set_title("E rate", fontsize=theme.SIZE_TITLE)
    axes[5].set_ylabel("I rate (Hz)", fontsize=theme.SIZE_LABEL)
    axes[5].set_title("I rate", fontsize=theme.SIZE_TITLE)
    axes[0].legend(fontsize=theme.SIZE_LABEL, frameon=False, loc="upper right")
    # No baked-in suptitle: the caption carries the takeaway (HOUSESTYLE H17). The
    # s = 1 dashed line and ≈ f* dotted line are already annotated in-panel.
    theme.label_panels(axes_2d.flat)
    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def plot_w_in_scale_sweep_vs_rate(rows: list[dict], out_path: Path) -> None:
    """Same data as plot_w_in_scale_sweep, but x-axis is E rate instead
    of W_in scale s. Y-axes: CE | penalty | total loss | accuracy |
    I rate | s. Each cell's trained s=1 point marked with a filled star
    on every curve so the reader sees where on the rate axis training
    landed."""
    theme.apply()
    fig, axes_2d = plt.subplots(2, 3, figsize=(6.9, 4.6), dpi=150)
    axes = axes_2d.flatten()
    for ax in axes:
        ax.set_xlabel("Hidden E rate (Hz)", fontsize=theme.SIZE_LABEL)
    # Order each cell by E rate so lines don't backtrack.
    _plot_scale_series(
        axes,
        rows,
        x_key="rate_e",
        y_keys=("loss", "penalty", "total_loss", "acc", "rate_i", "scale"),
        sort_key="rate_e",
        mark_trained=True,
    )
    axes[0].set_ylabel("Test cross-entropy", fontsize=theme.SIZE_LABEL)
    axes[0].set_title("CE loss", fontsize=theme.SIZE_TITLE)
    axes[1].set_ylabel("Spike-budget penalty", fontsize=theme.SIZE_LABEL)
    axes[1].set_title("Penalty", fontsize=theme.SIZE_TITLE)
    axes[1].set_ylim(0, 4.0)
    axes[2].set_ylabel("CE + penalty", fontsize=theme.SIZE_LABEL)
    axes[2].set_title("Training-objective loss", fontsize=theme.SIZE_TITLE)
    axes[2].set_ylim(0, 4.0)
    axes[3].set_ylabel("Test accuracy (%)", fontsize=theme.SIZE_LABEL)
    axes[3].set_ylim(0, 100)
    axes[3].axhline(10.0, color=theme.GREY_MID, lw=0.6, ls=":", alpha=0.5)
    axes[3].set_title("Accuracy", fontsize=theme.SIZE_TITLE)
    axes[4].set_ylabel("I rate (Hz)", fontsize=theme.SIZE_LABEL)
    axes[4].set_title("I rate", fontsize=theme.SIZE_TITLE)
    axes[5].set_ylabel("$W_\\text{in}$ scale $s$", fontsize=theme.SIZE_LABEL)
    axes[5].set_title("$W_\\text{in}$ scale", fontsize=theme.SIZE_TITLE)
    axes[0].legend(fontsize=theme.SIZE_LABEL, frameon=False, loc="upper right")
    # No baked-in suptitle: the caption carries the takeaway (HOUSESTYLE H17). The
    # trained-point stars are already annotated in-panel.
    theme.label_panels(axes_2d.flat)
    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def _despine(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def fig_results_compound(frontier_stats, curves, npz_coba, npz_ping, out_path):
    """exp023-Figure-1-style super figure (replotted from cache, no retraining):
    top row two trained-baseline rasters (COBA | PING), bottom row four small
    plots — train loss, test accuracy, accuracy–rate frontier, accuracy/rate
    bars."""
    theme.apply()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the saved 16:9 exact
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(180 / 25.4, 4.2), dpi=150)  # 16:9
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[3.0, 2.6],
        hspace=0.60,
        wspace=0.2,
        top=0.93,
        bottom=0.1,
        left=0.07,
        right=0.96,
    )

    # --- top row: two rasters side by side (E black, I red above) ---
    raster_axes = []
    for col, (npz_path, title) in enumerate(
        [
            (npz_coba, "Loop-off"),
            (npz_ping, "Loop-on"),
        ]
    ):
        ax = fig.add_subplot(gs[0, col])
        raster_axes.append(ax)
        data = np.load(npz_path)
        dt = float(data["dt"])
        T, N_E, N_I = int(data["T"]), int(data["n_e"]), int(data["n_i"])
        t_ms = np.arange(T) * dt
        gap = max(8, N_E // 40)
        e_t, e_n = data["e_t"], data["e_cell"]
        ax.scatter(
            t_ms[e_t], e_n, s=0.8, c=theme.INK_BLACK, marker="|", linewidths=0.35
        )
        if N_I > 0 and data["i_t"].size > 0:
            i_t, i_n = data["i_t"], data["i_cell"]
            ax.scatter(
                t_ms[i_t],
                i_n + N_E + gap,
                s=1.0,
                c=theme.DEEP_RED,
                marker="|",
                linewidths=0.45,
            )
            ax.set_ylim(-2, N_E + N_I + gap + 2)
            ax.set_yticks([N_E / 2, N_E + gap + N_I / 2])
            ax.set_yticklabels(["E", "I"])
        else:
            ax.set_ylim(-2, N_E + 2)
            ax.set_yticks([N_E / 2])
            ax.set_yticklabels(["E"])
            ax.set_title(
                "I silent",
                loc="right",
                fontsize=theme.SIZE_ANNOTATION,
                color=theme.MUTED,
            )
        ax.set_xlim(0, T * dt)
        ax.set_xlabel("time (ms)")
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", fontweight="semibold")
        _despine(ax)

    # --- bottom-left: validation accuracy per epoch (checkpoint selection) ---
    ax_acc = fig.add_subplot(gs[1, 0])
    for m in MODELS:
        curve = curves[m]
        ax_acc.plot(
            curve["epochs"],
            curve["acc_mean"],
            marker=MODEL_MARKERS[m],
            ms=3.2,
            markevery=10,
            lw=1.4,
            color=MODEL_COLORS[m],
            label=MODEL_LABELS[m],
        )
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("validation accuracy (%)")
    ax_acc.yaxis.set_label_coords(-0.12, 0.42)
    ax_acc.set_ylim(0, 100)
    # No baked-in title: the caption carries the takeaway (HOUSESTYLE H17).
    ax_acc.legend(fontsize=theme.SIZE_LEGEND, frameon=False, loc="lower right")
    _despine(ax_acc)

    # --- bottom-right: accuracy–rate frontier, operating points annotated ---
    ax_fr = fig.add_subplot(gs[1, 1])
    model_curves = {}
    xmax = 1.0
    for m in MODELS:
        pts = [point for point in frontier_stats if point["model"] == m]
        pts.sort(key=lambda point: point["rate_mean"])
        base_point = next(
            (point for point in pts if point["rate_target_hz"] is None), None
        )
        base = (
            (base_point["rate_mean"], base_point["acc_mean"])
            if base_point is not None
            else None
        )
        model_curves[m] = (pts, base)
        if pts:
            xmax = max(xmax, max(point["rate_mean"] for point in pts))
    ax_fr.set_xlim(
        -xmax * 0.03, xmax * 1.12
    )  # left margin so near-zero points read; right headroom for the COBA label
    ax_fr.set_ylim(40, 100)  # all points ≥ 54%; crop dead space to grow the frontier
    target_label_positions = {
        "coba": {
            1.0: ((-2, -8), "right", "top"),
            2.5: ((5, -7), "left", "top"),
            5.0: ((5, -5), "left", "top"),
            10.0: ((5, -5), "left", "top"),
            25.0: ((4, -8), "left", "top"),
        },
        "ping": {
            1.0: ((-8, -2), "right", "top"),
            2.5: ((-8, 3), "right", "bottom"),
            5.0: ((-5, 8), "right", "bottom"),
            10.0: ((0, 9), "center", "bottom"),
            25.0: ((0, 9), "center", "bottom"),
        },
    }
    for m in MODELS:
        pts, base = model_curves[m]
        if pts:
            ax_fr.errorbar(
                [point["rate_mean"] for point in pts],
                [point["acc_mean"] for point in pts],
                xerr=[point["rate_sem"] for point in pts],
                yerr=[point["acc_sem"] for point in pts],
                marker=MODEL_MARKERS[m],
                ms=4,
                lw=1.4,
                capsize=2,
                color=MODEL_COLORS[m],
                label=MODEL_LABELS[m],
            )
            for point in pts:
                target = point["rate_target_hz"]
                if target is None:
                    continue
                offset, horizontal, vertical = target_label_positions[m][target]
                ax_fr.annotate(
                    f"{target:g}",
                    (point["rate_mean"], point["acc_mean"]),
                    xytext=offset,
                    textcoords="offset points",
                    ha=horizontal,
                    va=vertical,
                    fontsize=theme.SIZE_ANNOTATION,
                    color=MODEL_COLORS[m],
                )
    for m in MODELS:
        base = model_curves[m][1]
        if base is None:
            continue
        ax_fr.scatter(
            [base[0]],
            [base[1]],
            s=60,
            marker="*",
            color=MODEL_COLORS[m],
            edgecolor=theme.INK_BLACK,
            linewidths=0.7,
            zorder=6,
        )
        # PING star: label up-right into open plot space; COBA star sits top-
        # right, so label down-left to avoid clipping the axis and the title.
        if m == "ping":
            # Label up-and-right of the star, into the open space above the trace,
            # with enough offset that it never crowds the frontier line.
            dxdy, ha, va = (14, 5), "left", "bottom"
        else:
            dxdy, ha, va = (-6, -8), "right", "top"
        ax_fr.annotate(
            f"{MODEL_LABELS[m]}\n{base[1]:.0f}% @ {base[0]:.0f} Hz",
            (base[0], base[1]),
            xytext=dxdy,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=theme.SIZE_ANNOTATION,
            color=MODEL_COLORS[m],
        )
    ax_fr.set_xlabel("hidden E firing rate (Hz)")
    ax_fr.set_ylabel("test accuracy (%)")
    # No baked-in title: the caption carries the takeaway (HOUSESTYLE H17).
    ax_fr.legend(
        fontsize=theme.SIZE_LEGEND,
        frameon=False,
        loc="lower right",
        title="★ unpenalised",
        title_fontsize=theme.SIZE_ANNOTATION,
    )
    _despine(ax_fr)

    theme.label_panels((*raster_axes, ax_acc, ax_fr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


if __name__ == "__main__":
    if "--draw-schematics" in sys.argv[1:]:
        parser = argparse.ArgumentParser(
            description="Render illustrative model diagrams only."
        )
        parser.add_argument("--draw-schematics", action="store_true", required=True)
        parser.parse_args()
        draw_schematics()
    else:
        main()
