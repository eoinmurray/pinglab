"""Render saved exp049 analysis; never simulate, aggregate or publish.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed Pingstore run.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import argparse
import shutil
import time
from dataclasses import replace
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
from experiments import theme
from experiments.exp049.code import recipe
from experiments.exp049.code.analyse import MEASUREMENT
from experiments.exp049.code.custom import inputs
from experiments.exp049.code.custom.network_artifacts import copy_circuits
from experiments.exp049.code.recipe import COND_ORDER, CONDITIONS, F_GAMMA_BAND_HZ
from pingstore.library import (
    PingstoreError,
    load_json,
    source_run,
    stage_run,
    write_json_atomic,
)
from snnlab import lang, viz

DEFAULT_FORMATS = ("svg", "pdf")


def circuit_diagram(bundle):
    """Lay out native weighted projections; omit recording and scoring aliases."""
    import matplotlib

    native = lang.diagram(bundle, view="circuit")
    known = {node.id for node in native.nodes if node.kind in ("input", "population")}
    symbols = dict(drive="X", image="X", E="E", I="I", readout="R")
    positions = dict(
        drive=(-360, 0), image=(-360, 0), E=(0, 0), I=(0, 300), readout=(360, 0)
    )
    routes = dict(
        E_to_I=viz.EdgeLayout(source_port="bottom_left", target_port="top_left"),
        I_to_E=viz.EdgeLayout(source_port="top_right", target_port="bottom_right"),
    )
    title = "PING classifier" if "I" in known else "COBA classifier"
    diagram = replace(
        native,
        title=title,
        groups=(),
        nodes=tuple(
            replace(node, detail=node.detail.splitlines()[0])
            for node in native.nodes
            if node.id in known
        ),
        edges=tuple(edge for edge in native.edges if edge.id is not None),
    )
    ports = dict(
        upper_left=(0, 0.3),
        lower_left=(0, 0.7),
        upper_right=(1, 0.3),
        lower_right=(1, 0.7),
        top_left=(0.25, 0),
        top_right=(0.75, 0),
        bottom_left=(0.25, 1),
        bottom_right=(0.75, 1),
    )
    layout = viz.DiagramLayout(
        nodes={
            identifier: viz.NodeLayout(
                position=position,
                label=f"${symbols[identifier]}$",
                min_size=(240, 160),
                ports=ports,
            )
            for identifier, position in positions.items()
            if identifier in known
        },
        edges={
            edge.id: replace(
                routes.get(edge.id, viz.EdgeLayout()),
                label=viz.DiagramLabel(
                    rf"$W_{{{symbols[edge.target]},{symbols[edge.source]}}}$"
                ),
            )
            for edge in diagram.edges
        },
        defaults=viz.LayoutDefaults(
            node=viz.NodeLayout(content_align="center", padding=16), gap=30
        ),
    )
    with matplotlib.rc_context({"savefig.bbox": None}):
        return viz.resolve_diagram(
            diagram, layout=layout, theme=viz.DiagramTheme(secondary_size=13)
        )


def save_circuit(bundle, path):
    """Export the resolved native architecture without inheriting plot cropping."""
    import matplotlib

    circuit = circuit_diagram(bundle)
    with matplotlib.rc_context({"savefig.bbox": None}):
        for suffix in ("svg", "png"):
            viz.render_diagram(circuit, Path(path).with_suffix("." + suffix))


def render_networks(sources, export, scratch):
    """Render the shared replay architecture from pinned paired-raster evidence."""
    analysis = sources["analysis"]
    pin = analysis.details["inputs"].get("paired")
    if pin is None:
        # Older endpoint analyses have no retained native bundle.
        return []
    compute = source_run(
        REPO / "experiments",
        pin["run_id"],
        reference=pin,
        stage="compute",
        experiment="exp049",
    )
    prefix = "after/frozen_ping__seed42/inference/network.bundle"
    bundle = (
        compute.restore_bundle(prefix, scratch / "network.bundle")
        if compute.details.get("scientific_artifacts", {}).get("native_paths")
        else compute.unit(*prefix.split("/"))
    )
    if not bundle.exists():
        # Historical recordings can retain paired rasters without a compiled bundle.
        return []
    save_circuit(lang.load_bundle(bundle), export / "circuit-e71b4d547d1b.svg")
    return ["circuit-e71b4d547d1b.svg"]


def redraw_networks(presentation, *, run_id=None):
    """Copy an explicit presentation, replacing only its saved-bundle diagrams."""
    previous = source_run(
        REPO / "experiments", presentation, experiment="exp049", stage="present"
    )
    sources = {
        role: source_run(REPO / "experiments", pin["run_id"], reference=pin)
        for role, pin in previous.details["inputs"].items()
    }
    with stage_run(
        REPO,
        "exp049",
        "present",
        inputs={**sources, "figure_source": previous},
        configuration=previous.details["execution"]["configuration"],
        run_id=run_id,
    ) as run:
        shutil.copytree(previous.export, run.export, dirs_exist_ok=True)
        if not render_networks(sources, run.export, run.scratch):
            raise PingstoreError("presentation has no retained paired-raster bundle")
        run.details["execution"]["snnlab_version"] = version("snnlab")
        previous.check_unchanged()
    return run.run_id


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


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


def present(identity, *, run_id=None):

    source = inputs.source(REPO, identity, "analyse")
    refs = source.details["inputs"]
    if set(refs) not in ({"compute", "bank"}, {"compute", "bank", "paired"}):
        raise PingstoreError("analysis must pin compute and bank")
    compute = inputs.source(
        REPO, refs["compute"]["run_id"], "compute", reference=refs["compute"]
    )
    cfg, bank, contract = inputs.compute_evidence(REPO, compute)
    result = load_json(source.export / "results.json")
    if (
        refs["bank"] != bank.reference
        or result.get("schema") != "exp049.analysis/v1"
        or result.get("recipe") != cfg
        or result.get("measurement") != MEASUREMENT
        or source.details["execution"].get("configuration") != MEASUREMENT
        or result.get("checkpoint_policy") != recipe.CHECKPOINT_POLICY
        or result.get("checkpoint_provenance") != contract["checkpoints"]
    ):
        raise PingstoreError("analysis evidence or bank pin differs")
    expected = [
        {"condition": c, "seed": seed}
        for c in recipe.COND_ORDER
        for seed in recipe.SEEDS
    ]
    if [
        {k: r.get(k) for k in ("condition", "seed")} for r in result.get("summary", [])
    ] != expected:
        raise PingstoreError("analysis summary grid incomplete")
    if result.get("rasters") != [
        {"condition": c, "file": f"raster-{c}.npz"} for c in recipe.COND_ORDER
    ]:
        raise PingstoreError("analysis raster grid differs")
    for key in ("cards", "weights", "attractor", "trajectories", "outcomes"):
        if set(result.get("plot_data", {}).get(key, {})) != set(recipe.COND_ORDER):
            raise PingstoreError("analysis plot grid incomplete")
    rasters = {}
    for entry in result["rasters"]:
        with np.load(source.export / entry["file"], allow_pickle=False) as raw:
            rasters[entry["condition"]] = {
                k: np.array(raw[k]) if raw[k].ndim else raw[k].item() for k in raw.files
            }
    paired_rasters = {}
    image = None
    if "paired" in refs:
        paired_source = inputs.source(
            REPO, refs["paired"]["run_id"], "compute", reference=refs["paired"]
        )
        paired = inputs.paired_evidence(REPO, paired_source, compute, bank)
        expected_pairs = [
            {**entry, "file": f"raster-{entry['stage']}-{entry['condition']}.npz"}
            for entry in paired["entries"]
        ]
        if (
            result.get("paired_rasters") != expected_pairs
            or result.get("raster_protocol") != paired["config"]
        ):
            raise PingstoreError("analysis paired raster evidence differs")
        for entry in expected_pairs:
            with np.load(source.export / entry["file"], allow_pickle=False) as raw:
                paired_rasters[entry["condition"], entry["stage"]] = {
                    k: raw[k].copy() for k in raw.files
                }
        with np.load(source.export / "raster-input.npz", allow_pickle=False) as raw:
            image = raw["pixels"].copy()
    elif "paired_rasters" in result:
        raise PingstoreError("paired rasters require a pinned diagnostic source")
    started = time.monotonic()
    with inputs.execution(
        REPO,
        "present",
        sources={"analysis": source},
        run_id=run_id,
        configuration={
            "schema": "exp049.presentation/v1",
            "labels": "official-test endpoints; validation trajectories; reference-image contrast; weight SEM across network-level summaries; no inferred basin boundary",
        },
    ) as run:
        theme.set_paper_mode(True)
        out, rid = run.export, run.run_id
        data = result["plot_data"]
        for cond in recipe.COND_ORDER:
            plot_condition_card(
                cond, data["cards"][cond], rasters[cond], out / ("card__" + cond), rid
            )
            plot_weight_matrices(
                cond, data["weights"][cond], out / ("weights__" + cond), rid
            )
        fig_training_summary(data, out / "training_summary", rid)
        if paired_rasters:
            fig_paired_rasters(paired_rasters, image, out / "before_after_rasters")
        fig_attractor(data["attractor"], out / "attractor_ei", rid)
        fig_training_curves(data, out / "training_curves", rid)
        fig_phase_portrait(data, out / "phase_portrait", rid)
        fig_acc_rate_trajectory(data, out / "acc_rate_trajectory", rid)
        duration = time.monotonic() - started
        write_json_atomic(
            out / "numbers.json",
            {
                **{key: value for key, value in result.items() if key != "rasters"},
                "run_id": rid,
                "duration_s": duration,
                "duration": format_duration(duration),
                "git_sha": run.details["provenance"]["git_commit"],
                "circuit_files": render_networks(
                    {"analysis": source}, run.export, run.scratch
                )
                or copy_circuits(run),
            },
        )
    return run.run_id


def fig_paired_rasters(rasters, image, out_path):
    """Four matched E/I raster pairs, with a single shared digit preview."""
    theme.set_paper_mode(True)
    theme.apply()
    order = [
        "frozen_ping",
        "trainable_ping_init",
        "trainable_small_init",
        "trainable_zero_init",
    ]
    labels = [
        "Frozen recurrence",
        "Trainable: standard init",
        "Trainable: 10% init",
        "Trainable: zero init",
    ]
    fig, axes = plt.subplots(4, 2, figsize=(7.1, 8.0), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.12, right=0.98, bottom=0.08, top=0.83, hspace=0.62, wspace=0.15
    )
    preview = fig.add_axes((0.12, 0.90, 0.085, 0.085))
    preview.imshow(image, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    preview.set_axis_off()
    reference = rasters[order[0], "before"]
    fig.text(
        0.24,
        0.95,
        f"First test sample · digit {int(reference['label'])} · seed 42",
        fontsize=theme.SIZE_LABEL,
        weight="semibold",
    )
    fig.text(
        0.24,
        0.92,
        "Identical input spikes in all eight panels",
        fontsize=theme.SIZE_CAPTION,
    )
    for row, (cond, label) in enumerate(zip(order, labels, strict=True)):
        for column, stage in enumerate(("before", "after")):
            ax = axes[row, column]
            raster = rasters[cond, stage]
            _plot_condition_raster(ax_rast=ax, raster=raster)
            ax.set_xlim(0, float(raster["t_ms"]))
            ax.set_yticklabels(
                [f"E ({int(raster['n_e_plot'])})", f"I ({int(raster['n_i_plot'])})"]
            )
            ax.set_title(
                label if column == 0 else "",
                loc="left",
                fontsize=theme.SIZE_LABEL,
                pad=6,
            )
            ax.set_xlabel("Time (ms)" if row == 3 else "")
            ax.tick_params(labelleft=column == 0)
    fig.text(
        0.32,
        0.875,
        "Before · reconstructed initialization",
        ha="center",
        fontsize=theme.SIZE_LABEL,
    )
    fig.text(0.78, 0.875, "After · epoch 50", ha="center", fontsize=theme.SIZE_LABEL)
    save_figure(fig, out_path, formats=("svg", "pdf", "png"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--run-id")
    a = p.parse_args()
    try:
        present(a.source, run_id=a.run_id)
    except (PingstoreError, OSError, KeyError, ValueError) as exc:
        p.exit(1, f"exp049 present: {exc}\n")


COND_COLOURS = {
    "frozen_ping": theme.MUTED,
    "trainable_ping_init": theme.INK_BLACK,
    "trainable_zero_init": theme.DEEP_RED,
    "trainable_small_init": theme.AMBER,
}
COND_MARKERS = {
    "frozen_ping": "o",
    "trainable_ping_init": "s",
    "trainable_zero_init": "^",
    "trainable_small_init": "D",
}


def plot_weight_matrices(
    cond: str,
    data: dict,
    out_path: Path,
    run_id: str,
) -> None:
    """Per-condition weight-distribution card: W^EI and W^IE, init vs trained.

    Two panels side-by-side. Each panel shows the *surviving* (>0) weights as
    overlaid histograms (init outline, trained fill). The fraction of entries
    pruned to zero by Dale's-law clamping is shown as a small bar chart inset
    so the spike-at-zero doesn't dominate the histogram visually.
    """
    theme.apply()
    from matplotlib.gridspec import GridSpec

    label = CONDITIONS[cond]["label"]
    seeds_sorted = data["seeds"]
    canon_ei, canon_ie = 1 / 1024, 2 / 256

    fig = plt.figure(figsize=(6.9, 3.05), dpi=150)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.0, 1.0],
        height_ratios=[0.18, 1.0],
        hspace=0.34,
        wspace=0.42,
        top=0.94,
        bottom=0.17,
        left=0.07,
        right=0.98,
    )
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_ei = fig.add_subplot(gs[1, 0])
    ax_ie = fig.add_subplot(gs[1, 1])

    # --- header ---
    ax_hdr.set_axis_off()
    ax_hdr.text(
        0.0,
        0.72,
        label,
        transform=ax_hdr.transAxes,
        ha="left",
        va="center",
        fontsize=theme.SIZE_TITLE + 1,
        fontweight="semibold",
        color=COND_COLOURS[cond],
    )
    ax_hdr.text(
        0.0,
        0.10,
        f"Recurrent-weight distributions · pooled across {len(seeds_sorted)} seeds · post-projection values",
        transform=ax_hdr.transAxes,
        ha="left",
        va="center",
        fontsize=theme.SIZE_CAPTION,
        color=theme.LABEL,
        fontfamily="monospace",
    )

    def _panel(ax, entry, title, color, canon_mean):
        bins = np.asarray(entry["bins"])
        stats = entry["stats"]
        eff_init = stats["init_mean"]
        eff_trained = stats["trained_mean"]
        frac_pruned_init = stats["init_zero_fraction"]
        frac_pruned_trained = stats["trained_zero_fraction"]

        # Surviving (>0) distributions only — keeps the histogram readable.
        if entry["has_initial"]:
            ax.stairs(entry["initial"], bins, color=color, lw=1.6, label="init")
        if entry["has_trained"]:
            ax.stairs(
                entry["trained"],
                bins,
                fill=True,
                color=color,
                alpha=0.32,
                lw=0.8,
                label="trained",
            )

        # Reference vertical at the canonical biophysical mean.
        ax.axvline(canon_mean, color=theme.GREY_MID, lw=0.9, ls=":")
        y_hi = ax.get_ylim()[1]
        ax.text(
            canon_mean,
            y_hi * 0.5,
            "  canonical",
            ha="left",
            va="center",
            fontsize=theme.SIZE_CAPTION,
            color=theme.GREY_MID,
            rotation=90,
        )

        ax.set_title(title, fontsize=theme.SIZE_LABEL, loc="left", pad=4)
        ax.set_xlabel(
            "conductance magnitude (surviving > 0)", fontsize=theme.SIZE_LABEL
        )
        ax.set_ylabel("entry count", fontsize=theme.SIZE_LABEL)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=theme.SIZE_LABEL - 1, direction="out", length=3)
        ax.set_xlim(0, bins[-1])
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                handles,
                labels,
                fontsize=theme.SIZE_LEGEND,
                frameon=False,
                loc="lower right",
            )

        # Stats box (upper-right): the two key numbers per row.
        stat_text = (
            f"init     mean = {eff_init:.4f}    pruned = {frac_pruned_init:5.1%}\n"
            f"trained  mean = {eff_trained:.4f}    pruned = {frac_pruned_trained:5.1%}"
        )
        ax.text(
            0.99,
            0.78,
            stat_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=theme.SIZE_CAPTION,
            color=theme.LABEL,
            fontfamily="monospace",
            bbox=dict(
                facecolor="white",
                edgecolor=theme.GREY_MID,
                lw=0.5,
                boxstyle="round,pad=0.4",
                alpha=0.95,
            ),
        )

    _panel(
        ax_ei,
        data["weights"]["ei"],
        r"$W^{EI}$  (1024 × 256)",
        theme.INK_BLACK,
        canon_ei,
    )
    _panel(
        ax_ie,
        data["weights"]["ie"],
        r"$W^{IE}$  (256 × 1024)",
        theme.DEEP_RED,
        canon_ie,
    )

    theme.label_panels((ax_ei, ax_ie))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


def _plot_condition_raster(*, ax_rast, raster):
    """Draw the diagnostic raster using the existing display coordinates."""
    if raster is not None:
        n_e, n_i = raster["n_e"], raster["n_i"]
        n_e_plot, n_i_plot = raster["n_e_plot"], raster["n_i_plot"]
        ax_rast.scatter(
            raster["e_t"],
            raster["e_n"],
            s=1.6,
            c=theme.INK_BLACK,
            marker="|",
            linewidths=0.35,
        )
        if n_i > 0:
            divider_y = n_e_plot + 4
            ax_rast.axhline(divider_y, color=theme.GREY_MID, lw=0.5, alpha=0.5)
            ax_rast.scatter(
                raster["i_t"],
                raster["i_n"] + divider_y + 4,
                s=1.6,
                c=theme.DEEP_RED,
                marker="|",
                linewidths=0.35,
            )
            ax_rast.set_ylim(-2, divider_y + 4 + n_i_plot + 2)
            ax_rast.set_yticks([n_e_plot / 2, divider_y + 4 + n_i_plot / 2])
            ax_rast.set_yticklabels(
                [f"E ({n_e})", f"I ({n_i})"],
                fontsize=theme.SIZE_LABEL - 1,
            )
        else:
            ax_rast.set_ylim(-2, n_e_plot + 2)
            ax_rast.set_yticks([n_e_plot / 2])
            ax_rast.set_yticklabels([f"E ({n_e})"], fontsize=theme.SIZE_LABEL - 1)
    ax_rast.set_xlabel("Time (ms)", fontsize=theme.SIZE_LABEL)
    ax_rast.spines["top"].set_visible(False)
    ax_rast.spines["right"].set_visible(False)
    ax_rast.tick_params(labelsize=theme.SIZE_LABEL - 1, direction="out", length=3)
    ax_rast.set_title(
        "Single-trial raster (seed 42)", fontsize=theme.SIZE_LABEL, loc="left", pad=4
    )


def plot_condition_card(
    cond: str,
    data: dict,
    raster: dict | None,
    out_path: Path,
    run_id: str,
) -> None:
    """Per-condition diagnostic card: trajectory strip on top, PSD + raster below."""
    theme.apply()
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    color = COND_COLOURS[cond]
    label = CONDITIONS[cond]["label"]

    header = data["header"]
    acc_final, e_rate_f, i_rate_f, f_gamma_f = [
        float(header[k]) if header[k] is not None else float("nan")
        for k in ("acc", "e_rate_hz", "i_rate_hz", "f_gamma_hz")
    ]

    fig = plt.figure(figsize=(6.9, 5.1), dpi=150)
    gs = GridSpec(
        3,
        4,
        figure=fig,
        height_ratios=[0.32, 1.0, 1.4],
        hspace=0.85,
        wspace=0.40,
        top=0.96,
        bottom=0.07,
        left=0.06,
        right=0.97,
    )
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_wei = fig.add_subplot(gs[1, 0])
    ax_wie = fig.add_subplot(gs[1, 1])
    ax_rate = fig.add_subplot(gs[1, 2])
    ax_acc = fig.add_subplot(gs[1, 3])
    ax_psd = fig.add_subplot(gs[2, 0:2])
    ax_rast = fig.add_subplot(gs[2, 2:4])

    # --- header strip ---
    ax_hdr.set_axis_off()
    ax_hdr.text(
        0.0,
        1.0,
        label,
        transform=ax_hdr.transAxes,
        ha="left",
        va="top",
        fontsize=theme.SIZE_TITLE + 2,
        fontweight="semibold",
        color=color,
    )
    stat_pieces = [
        f"test acc = {acc_final:5.2f}%",
        f"E = {e_rate_f:5.1f} Hz" if e_rate_f == e_rate_f else "E = —",
        f"I = {i_rate_f:5.1f} Hz" if i_rate_f == i_rate_f else "I = —",
        f"mean peak = {f_gamma_f:4.1f} Hz"
        if f_gamma_f == f_gamma_f
        else "mean peak = —",
    ]
    ax_hdr.text(
        0.0,
        0.0,
        "    ".join(stat_pieces),
        transform=ax_hdr.transAxes,
        ha="left",
        va="bottom",
        fontsize=theme.SIZE_LABEL + 1,
        color=theme.LABEL,
        fontfamily="monospace",
    )

    # --- trajectory strip (per-seed alpha + mean) ---
    def _per_seed_curves(key, sub_key=None):
        curve = data["curves"][sub_key or key]
        return curve["ep"], curve

    def _plot_traj(ax, xs, curve, *, ls="-", lw_mean=1.8):
        for row in curve["rows"]:
            ax.plot(xs, row, color=color, lw=0.7, ls=ls, alpha=0.28)
        ax.plot(
            xs, curve["mean"], color=color, lw=lw_mean, ls=ls, solid_capstyle="round"
        )

    def _style_panel(ax, *, ylabel, last_val=None, last_val_fmt="{:.4f}"):
        ax.set_ylabel(ylabel, fontsize=theme.SIZE_LABEL)
        ax.set_xlabel("Epoch", fontsize=theme.SIZE_LABEL)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=theme.SIZE_LABEL - 1, direction="out", length=3)
        if last_val is not None and last_val == last_val:
            ax.text(
                0.99,
                0.97,
                last_val_fmt.format(last_val),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=theme.SIZE_LABEL - 1,
                color=color,
                fontweight="semibold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0),
            )

    def _empty_panel(ax, ylabel, message):
        ax.set_ylabel(ylabel, fontsize=theme.SIZE_LABEL)
        ax.set_xlabel("Epoch", fontsize=theme.SIZE_LABEL)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=theme.SIZE_LABEL - 1, direction="out", length=3)
        ax.set_xlim(0, data["curves"]["acc"]["ep"][-1])
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            message,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=theme.SIZE_LABEL,
            color=theme.GREY_MID,
            fontstyle="italic",
        )

    # ‖W^EI‖
    xs, arr = _per_seed_curves("weight_norms", "W_ei.1")
    if xs is not None and arr["visible"]:
        _plot_traj(ax_wei, xs, arr)
        _style_panel(
            ax_wei,
            ylabel=r"$\|W^{EI}\|_F$",
            last_val=arr["last"],
            last_val_fmt="end={:.3f}",
        )
    else:
        msg = "frozen" if cond == "frozen_ping" else "no positive\nnorm recorded"
        _empty_panel(ax_wei, ylabel=r"$\|W^{EI}\|_F$", message=msg)
    # ‖W^IE‖
    xs, arr = _per_seed_curves("weight_norms", "W_ie.1")
    if xs is not None and arr["visible"]:
        _plot_traj(ax_wie, xs, arr)
        _style_panel(
            ax_wie,
            ylabel=r"$\|W^{IE}\|_F$",
            last_val=arr["last"],
            last_val_fmt="end={:.3f}",
        )
    else:
        msg = "frozen" if cond == "frozen_ping" else "no positive\nnorm recorded"
        _empty_panel(ax_wie, ylabel=r"$\|W^{IE}\|_F$", message=msg)
    # Firing rates: E (solid) + I (dashed)
    xs_e, arr_e = _per_seed_curves("rate_e")
    xs_i, arr_i = _per_seed_curves("rate_i")
    if xs_e is not None:
        _plot_traj(ax_rate, xs_e, arr_e, ls="-")
    if xs_i is not None:
        _plot_traj(ax_rate, xs_i, arr_i, ls="--")
    _style_panel(ax_rate, ylabel="Reference rate (Hz)")
    ax_rate.legend(
        handles=[
            Line2D([0], [0], color=color, lw=1.8, ls="-", label="E"),
            Line2D([0], [0], color=color, lw=1.8, ls="--", label="I"),
        ],
        fontsize=theme.SIZE_LEGEND,
        frameon=False,
        loc="upper left",
    )
    # Accuracy
    xs, arr = _per_seed_curves("acc")
    if xs is not None:
        _plot_traj(ax_acc, xs, arr)
        _style_panel(
            ax_acc,
            ylabel="Validation accuracy (%)",
            last_val=arr["last"],
            last_val_fmt="end={:.1f}%",
        )
        ax_acc.set_ylim(0, 100)
        ax_acc.axhline(10.0, color=theme.GREY_MID, lw=0.6, ls=":", alpha=0.6)
        ax_acc.text(
            0.02,
            0.13,
            "chance",
            transform=ax_acc.transAxes,
            fontsize=theme.SIZE_CAPTION,
            color=theme.GREY_MID,
        )

    # --- final PSD ---
    if data["psd"]:
        freqs = data["psd"]["frequencies"]
        for row in data["psd"]["rows"]:
            ax_psd.plot(freqs, row, color=color, lw=0.7, alpha=0.3)
        ax_psd.plot(freqs, data["psd"]["mean"], color=color, lw=1.8)
        # Mark the retained mean of seed-wise spectral peak bins if defined.
        if (
            f_gamma_f == f_gamma_f
            and F_GAMMA_BAND_HZ[0] <= f_gamma_f <= F_GAMMA_BAND_HZ[1]
        ):
            ax_psd.axvline(f_gamma_f, color=color, lw=0.9, ls="--", alpha=0.55)
            ax_psd.text(
                0.98,
                0.95,
                f"mean peak = {f_gamma_f:.1f} Hz",
                transform=ax_psd.transAxes,
                ha="right",
                va="top",
                fontsize=theme.SIZE_LABEL - 1,
                color=color,
                fontweight="semibold",
            )
    ax_psd.set_xlabel("Frequency (Hz)", fontsize=theme.SIZE_LABEL)
    ax_psd.set_ylabel("Population E PSD (a.u.)", fontsize=theme.SIZE_LABEL)
    ax_psd.set_xlim(F_GAMMA_BAND_HZ)
    ax_psd.spines["top"].set_visible(False)
    ax_psd.spines["right"].set_visible(False)
    ax_psd.tick_params(labelsize=theme.SIZE_LABEL - 1, direction="out", length=3)
    ax_psd.set_title(
        "Trained-network E-population PSD", fontsize=theme.SIZE_LABEL, loc="left", pad=4
    )

    # --- single-trial raster ---
    _plot_condition_raster(ax_rast=ax_rast, raster=raster)

    theme.label_panels((ax_wei, ax_wie, ax_rate, ax_acc, ax_psd, ax_rast))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


def fig_attractor(data, out_path, run_id):
    """Final-checkpoint official-test E/I rates; points retain individual seeds."""
    theme.apply()
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=150)
    ax.axhline(0.0, color=theme.FAINT, lw=0.8, ls=":")
    for cond in COND_ORDER:
        entry = data[cond]
        E, I, acc = entry["e"], entry["i"], entry["acc"]
        ax.scatter(
            E,
            I,
            s=95,
            color=COND_COLOURS[cond],
            marker=COND_MARKERS[cond],
            edgecolor="white",
            linewidths=0.7,
            zorder=5,
            label=f"{CONDITIONS[cond]['label']}  ·  {acc:.1f}%",
        )
    ax.set_xlabel("E firing rate (Hz)", fontsize=theme.SIZE_LABEL)
    ax.set_ylabel("I firing rate (Hz)", fontsize=theme.SIZE_LABEL)
    ax.legend(
        fontsize=theme.SIZE_LEGEND,
        frameon=False,
        loc="upper right",
        title="condition · test acc",
        title_fontsize=theme.SIZE_LEGEND,
    )
    ax.margins(0.13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


def fig_training_curves(data, out_path: Path, run_id: str) -> None:
    """Validation accuracy/rates and reference-image contrast from retained epochs."""
    theme.apply()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the saved 16:9 exact

    panels = [
        ("A", "Validation accuracy (%)", "acc", (0, 100)),
        ("B", "Validation E rate (Hz)", "rate_e", None),
        ("C", "Validation I rate (Hz)", "rate_i", None),
        ("D", "Reference contrast R", "contrast", (-0.02, 1.02)),
    ]
    xmax = data["last_epoch"]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.9, 3.88),
        dpi=200,
        gridspec_kw={"hspace": 0.38, "wspace": 0.38},
    )
    axes = axes.ravel()
    for k, (_letter, ylabel, key, ylim) in enumerate(panels):
        ax = axes[k]
        for cond in COND_ORDER:
            entry = data["trajectories"][cond]["panels"].get(key)
            if entry is None:
                continue
            ep, mean, lo, hi = (entry[k] for k in ("ep", "mean", "lo", "hi"))
            color = COND_COLOURS.get(cond, theme.INK_BLACK)
            frozen = cond == "frozen_ping"
            ax.fill_between(ep, lo, hi, color=color, alpha=0.13, lw=0)
            ax.plot(ep, mean, color=color, lw=2.0, ls="--" if frozen else "-")
        ax.set_ylabel(ylabel, fontsize=theme.SIZE_LABEL)
        if ylim is None:
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(*ylim)
        ax.set_xlim(0, xmax)
        ax.tick_params(labelsize=theme.SIZE_TICK)
        if k >= 2:
            ax.set_xlabel("training epoch", fontsize=theme.SIZE_LABEL)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    # One legend entry per condition, mean-line style, in the accuracy panel.
    for cond in COND_ORDER:
        if cond in data["trajectories"]:
            axes[0].plot(
                [],
                [],
                color=COND_COLOURS.get(cond, theme.INK_BLACK),
                lw=2.0,
                ls="--" if cond == "frozen_ping" else "-",
                label=CONDITIONS[cond]["label"],
            )
    axes[0].legend(frameon=False, fontsize=theme.SIZE_LEGEND - 1, loc="lower right")
    theme.label_panels(axes)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.14, top=0.97)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Crop surrounding whitespace — this is a standalone publication figure, so
    # trim to content rather than holding the fixed 16:9 frame. save_figure takes
    # no kwargs, so the crop is applied via rcParams here.
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["savefig.pad_inches"] = 0.04
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


def fig_phase_portrait(data, out_path: Path, run_id: str) -> None:
    """Unsmoothed validation E-rate/reference-contrast trajectories; frozen endpoint cluster."""
    theme.apply()
    plt.rcParams["savefig.bbox"] = "standard"

    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba

    fig, ax = plt.subplots(figsize=(5.6, 3.15), dpi=200)

    e_max = 0.0
    final_accs: dict[str, float] = {}

    for cond in COND_ORDER:
        entry = data["trajectories"][cond]["phase"]
        if entry is None:
            continue
        e_mean, p_mean, a_mean = (np.asarray(entry[k]) for k in ("e", "p", "a"))
        e_max = max(e_max, entry["max_e"])
        final_accs[cond] = entry["final_acc"]

        color = COND_COLOURS.get(cond, theme.INK_BLACK)
        marker = COND_MARKERS.get(cond, "o")
        frozen = cond == "frozen_ping"
        label = f"{CONDITIONS[cond]['label']}  ·  {final_accs[cond]:.1f}%"

        if frozen:
            # Show individual frozen endpoints and their mean, not a trajectory.
            ax.scatter(
                entry["final_e"],
                entry["final_p"],
                s=55,
                color=color,
                marker=marker,
                alpha=0.40,
                edgecolor="none",
                zorder=6,
            )
            ax.scatter(
                e_mean[-1],
                p_mean[-1],
                s=170,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidths=1.3,
                zorder=10,
                label=label,
            )
        else:
            # Faded-to-saturated trajectory: alpha encodes epoch progress.
            points = np.array([e_mean, p_mean]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            alphas = np.linspace(0.22, 1.0, len(segments))
            seg_colors = [to_rgba(color, alpha=a) for a in alphas]
            lc = LineCollection(
                segments.tolist(), colors=seg_colors, linewidths=1.6, zorder=4
            )
            ax.add_collection(lc)
            # Start marker — hollow
            ax.scatter(
                e_mean[0],
                p_mean[0],
                s=70,
                facecolor="white",
                edgecolor=color,
                marker=marker,
                linewidths=1.4,
                zorder=10,
            )
            # End marker — filled
            ax.scatter(
                e_mean[-1],
                p_mean[-1],
                s=70,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidths=0.9,
                zorder=10,
                label=label,
            )

    ax.set_xlabel("Validation E rate (Hz)", fontsize=theme.SIZE_LABEL)
    ax.set_ylabel("Reference contrast R", fontsize=theme.SIZE_LABEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, max(e_max * 1.08, 60.0))
    ax.tick_params(labelsize=theme.SIZE_TICK)
    ax.legend(
        fontsize=theme.SIZE_LEGEND - 1,
        frameon=False,
        loc="center right",
        title="condition · final validation acc",
        title_fontsize=theme.SIZE_LEGEND - 1,
    )
    ax.text(
        1.0,
        -0.16,
        "Trainable: ○ epoch 1   ● final epoch",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=theme.SIZE_CAPTION,
        color=theme.GREY_MID,
    )

    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["savefig.pad_inches"] = 0.04
    fig.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


def fig_acc_rate_trajectory(data, out_path: Path, run_id: str) -> None:
    """Validation accuracy versus E rate, coloured by retained reference-image contrast."""
    theme.apply()
    plt.rcParams["savefig.bbox"] = "standard"

    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    fig, ax = plt.subplots(figsize=(5.6, 3.15), dpi=200)

    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=0.0, vmax=1.0)

    e_max = 0.0
    final_pings: dict[str, float] = {}

    for cond in COND_ORDER:
        entry = data["trajectories"][cond]["phase"]
        if entry is None:
            continue
        e_mean, p_mean, a_mean = (np.asarray(entry[k]) for k in ("e", "p", "a"))
        e_max = max(e_max, entry["max_e"])
        final_pings[cond] = p_mean[-1]

        marker = COND_MARKERS.get(cond, "o")
        # Per-segment pingness colour: average of the segment's two endpoint pingnesses.
        points = np.array([e_mean, a_mean]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        seg_pings = np.asarray(entry["segment_pings"])
        lc = LineCollection(
            segments.tolist(),
            cmap=cmap,
            norm=norm,
            array=seg_pings,
            linewidths=2.2,
            zorder=4,
        )
        ax.add_collection(lc)

        # Start (epoch 1) and end (final epoch) markers, coloured by their pingness.
        start_color = cmap(norm(p_mean[0]))
        end_color = cmap(norm(p_mean[-1]))
        ax.scatter(
            e_mean[0],
            a_mean[0],
            s=70,
            facecolor="white",
            edgecolor=start_color,
            marker=marker,
            linewidths=1.6,
            zorder=10,
        )
        label = f"{CONDITIONS[cond]['label']}  ·  final R {final_pings[cond]:.2f}"
        ax.scatter(
            e_mean[-1],
            a_mean[-1],
            s=85,
            color=end_color,
            marker=marker,
            edgecolor="white",
            linewidths=0.9,
            zorder=10,
            label=label,
        )

    # Colorbar for pingness — the third dimension.
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.045, aspect=22)
    cbar.set_label("Reference contrast R", fontsize=theme.SIZE_LABEL)
    cbar.ax.tick_params(labelsize=theme.SIZE_TICK)

    ax.set_xlabel("Validation E rate (Hz)", fontsize=theme.SIZE_LABEL)
    ax.set_ylabel("Validation accuracy (%)", fontsize=theme.SIZE_LABEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(60, 100)
    ax.set_xlim(0, max(e_max * 1.08, 60.0))
    ax.tick_params(labelsize=theme.SIZE_TICK)
    ax.legend(
        fontsize=theme.SIZE_LEGEND - 1,
        frameon=False,
        loc="lower right",
        title="condition · final reference contrast",
        title_fontsize=theme.SIZE_LEGEND - 1,
    )
    ax.text(
        1.0,
        -0.16,
        "○ epoch 1   ● final epoch",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=theme.SIZE_CAPTION,
        color=theme.GREY_MID,
    )

    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["savefig.pad_inches"] = 0.04
    fig.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


def fig_training_summary(data, out_path: Path, run_id: str) -> None:
    """Seven-panel endpoint and recurrent-weight comparison from saved analysis."""
    from matplotlib.patches import Patch
    from snnlab import viz as snnviz

    conds = [
        "frozen_ping",
        "trainable_ping_init",
        "trainable_small_init",
        "trainable_zero_init",
    ]
    x = np.arange(4)
    theme.set_paper_mode(True)
    theme.apply()
    grid = snnviz.FigureGrid(
        rows=2, columns=1, bounds=(0.09, 0.16, 0.88, 0.70), row_gap=0.14
    )
    grid.place("top", row=0, column=0)
    grid.place("bottom", row=1, column=0)
    top = grid.subgrid("top", rows=1, columns=3, column_gap=0.075)
    bottom = grid.subgrid("bottom", rows=1, columns=4, column_gap=0.075)
    for i in range(3):
        top.place(str(i), row=0, column=i)
    for i in range(4):
        bottom.place(str(i), row=0, column=i)
    fig = grid.figure(figsize=(180 / 25.4, 4.8), dpi=240)
    theme.apply()
    axes = [top.add_axes(fig, str(i)) for i in range(3)] + [
        bottom.add_axes(fig, str(i)) for i in range(4)
    ]
    fig.legend(
        handles=[
            Patch(facecolor=theme.GREY_LIGHT, label="Weights before"),
            Patch(facecolor=theme.DEEP_RED, edgecolor="none", label="Weights after"),
        ],
        bbox_to_anchor=(0.09, 0.525),
        loc="upper left",
        ncol=2,
        frameon=False,
        borderaxespad=0,
        fontsize=theme.SIZE_LEGEND,
    )
    for ax, title, letter in zip(
        axes,
        [
            "Test accuracy",
            "E/I firing rates",
            "Lobe–trough contrast",
            "E→I non-zero",
            "I→E non-zero",
            "E→I mean",
            "I→E mean",
        ],
        "ABCDEFG",
        strict=True,
    ):
        ax.set_title(
            title, fontsize=theme.SIZE_LABEL, fontweight="semibold", loc="left", pad=6
        )
        theme.label_panel(ax, letter)
        ax.set_xlim(-0.6, 3.6)
        ax.set_xticks(
            x,
            ["Frozen", "Std.", "10%", "Zero"],
            fontsize=theme.SIZE_ANNOTATION,
            rotation=25,
            ha="right",
        )
        ax.tick_params(axis="x", length=0, pad=4)
        ax.tick_params(
            axis="y", labelsize=theme.SIZE_TICK, direction="in", length=3, width=0.8
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)

    def bars(ax, key, positions, color, width=0.6, label=None):
        m = [data["outcomes"][c][key]["mean"] for c in conds]
        sem = [data["outcomes"][c][key]["sem"] for c in conds]
        ax.bar(
            positions,
            m,
            width=width,
            color=color,
            edgecolor="none",
            label=label,
            zorder=2,
        )
        ax.errorbar(
            positions,
            m,
            yerr=sem,
            fmt="none",
            ecolor=theme.INK_BLACK,
            elinewidth=0.8,
            capsize=2,
            capthick=0.8,
            zorder=4,
        )
        return m, sem

    m, se = bars(axes[0], "acc", x, theme.INK_BLACK)
    axes[0].set_ylim(0, 104)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Accuracy (%)")
    bars(axes[1], "e_rate_hz", x - 0.17, theme.INK_BLACK, width=0.30, label="E")
    bars(axes[1], "i_rate_hz", x + 0.17, theme.DEEP_RED, width=0.30, label="I")
    axes[1].set_ylim(0, 125)
    axes[1].set_yticks([0, 40, 80, 120])
    axes[1].set_ylabel("Rate (Hz)")
    axes[1].legend(loc="upper right", frameon=False, ncol=2, fontsize=theme.SIZE_LEGEND)
    m, se = bars(axes[2], "contrast", x, theme.INK_BLACK)
    axes[2].set_ylim(0, 1.13)
    axes[2].set_yticks([0, 0.5, 1])
    axes[2].set_ylabel("Contrast R")
    for ax, dr, kind in [
        (axes[3], "ei", "fraction"),
        (axes[4], "ie", "fraction"),
        (axes[5], "ei", "mean"),
        (axes[6], "ie", "mean"),
    ]:
        before = []
        after = []
        per_network = []
        for cond in conds:
            entry = data["weights"][cond]["weights"][dr]
            s = entry["stats"]
            if kind == "fraction":
                before.append(100 * (1 - s["init_zero_fraction"]))
                after.append(100 * (1 - s["trained_zero_fraction"]))
                per_network.append(
                    [
                        (
                            100 * (1 - row["init_zero_fraction"]),
                            100 * (1 - row["trained_zero_fraction"]),
                        )
                        for row in entry["per_network"]
                    ]
                )
            else:
                before.append(1000 * s["init_mean"])
                after.append(1000 * s["trained_mean"])
                per_network.append(
                    [
                        (1000 * row["init_mean"], 1000 * row["trained_mean"])
                        for row in entry["per_network"]
                    ]
                )
        ax.bar(
            x,
            before,
            width=0.72,
            color=theme.GREY_LIGHT,
            edgecolor="none",
            zorder=1,
        )
        ax.bar(
            x,
            after,
            width=0.43,
            facecolor=theme.DEEP_RED,
            edgecolor="none",
            linewidth=0,
            zorder=3,
        )
        for xx, rows, pooled_before, pooled_after in zip(
            x, per_network, before, after, strict=True
        ):
            network_before = np.asarray([row[0] for row in rows], dtype=float)
            network_after = np.asarray([row[1] for row in rows], dtype=float)
            sem_before = network_before.std(ddof=1) / np.sqrt(network_before.size)
            sem_after = network_after.std(ddof=1) / np.sqrt(network_after.size)
            ax.errorbar(
                xx - 0.13,
                pooled_before,
                yerr=sem_before,
                fmt="none",
                ecolor=theme.INK_BLACK,
                elinewidth=0.8,
                capsize=2,
                capthick=0.8,
                zorder=5,
            )
            ax.errorbar(
                xx + 0.13,
                pooled_after,
                yerr=sem_after,
                fmt="none",
                ecolor=theme.INK_BLACK,
                elinewidth=0.8,
                capsize=2,
                capthick=0.8,
                zorder=5,
            )
        if kind == "fraction":
            ax.set_ylim(0, 116)
            ax.set_yticks([0, 50, 100])
            ax.set_ylabel("Non-zero (%)")
        else:
            ax.set_ylim(0, 1.22 if dr == "ei" else 11.4)
            ax.set_ylabel("Mean weight (×10⁻³)")
            ax.set_yticks([0, 0.5, 1] if dr == "ei" else [0, 5, 10])
        for xx, v0, v1 in zip(x, before, after, strict=True):
            if abs(v1 - v0) >= 0.05 * abs(v0) and not np.isclose(
                v0, v1, rtol=1e-7, atol=1e-12
            ):
                ax.annotate(
                    "",
                    xy=(xx, v1),
                    xytext=(xx, v0),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=theme.INK_BLACK,
                        lw=0.7,
                        shrinkA=0,
                        shrinkB=0,
                        mutation_scale=5,
                    ),
                    zorder=6,
                )
    for ax in axes[3:]:
        ax.set_xticks(
            x,
            ["Frozen", "Std.", "10%", "Zero"],
            fontsize=theme.SIZE_ANNOTATION,
            rotation=25,
            ha="right",
        )
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


if __name__ == "__main__":
    if any(arg.startswith("--redraw-from") for arg in sys.argv[1:]):
        parser = argparse.ArgumentParser(
            description="Refresh only diagrams of an explicit presentation."
        )
        parser.add_argument("--redraw-from", dest="presentation", required=True)
        parser.add_argument("--run-id")
        print(redraw_networks(**vars(parser.parse_args())))
    else:
        main()
