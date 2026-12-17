"""Render saved exp038 analysis; never simulate, aggregate or publish.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed Pingstore run.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import argparse
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from experiments import theme
from experiments.exp038.code import recipe
from experiments.exp038.code.analyse import MEASUREMENT
from experiments.exp038.code.custom.network_artifacts import copy_circuits
from experiments.exp038.code.recipe import (
    EI_RASTER_N_E_PLOT,
    EI_RASTER_N_I_PLOT,
    MODELS,
)
from pingstore.library import (
    PingstoreError,
    load_json,
    source_run,
    stage_run,
    write_json_atomic,
)
from snnlab import viz

DEFAULT_FORMATS = ("svg", "pdf")


def schematic_diagrams():
    """Lay out the documented model; these are illustrations, not execution evidence."""
    specifications = [
        {
            "name": "coba",
            "title": "COBA classifier",
            "nodes": [
                ("X", "Poisson spikes", "input", (-360, 0)),
                ("E", "Excitatory neurons", "population", (0, 0)),
                ("R", "Class readout", "population", (360, 0)),
            ],
            "edges": [("X", "E", "excitatory"), ("E", "R", "signal")],
        },
        {
            "name": "ping",
            "title": "PING classifier",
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
            name="exp038_" + spec["name"],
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


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


def present(identity, *, run_id=None):

    source = source_run(
        REPO / "experiments", identity, experiment=recipe.SLUG, stage="analyse"
    )
    refs = source.details["inputs"]
    if refs["compute"]["run_id"] not in source.record["depends_on"]:
        raise PingstoreError("analysis must pin its computation")
    compute = source_run(
        REPO / "experiments",
        refs["compute"]["run_id"],
        experiment=recipe.SLUG,
        stage="compute",
        reference=refs["compute"],
    )
    envelope = load_json(compute.file("evidence.json"))
    cfg, contract = envelope["recipe"], envelope["training_contract"]
    result = load_json(source.export / "results.json")
    if (
        envelope.get("schema") != "exp038.compute/v1"
        or result.get("schema") != "exp038.analysis/v2"
        or result.get("recipe") != cfg
        or result.get("measurement") != MEASUREMENT
        or source.details["execution"].get("configuration") != MEASUREMENT
        or result.get("checkpoint_policy") != recipe.CHECKPOINT_POLICY
        or result.get("checkpoint_provenance") != contract["checkpoints"]
    ):
        raise PingstoreError("analysis evidence or bank pin differs")
    jobs = [j for j in recipe.jobs(cfg) if "sample_index" in j]
    if result.get("rasters") != [
        {"job": j, "file": f"raster-{i:03d}.npz"} for i, j in enumerate(jobs)
    ]:
        raise PingstoreError("analysis raster grid differs")
    for key, count in (
        ("baseline_results", 36),
        ("frontier_summary", 12),
        ("ei_sweep", len(cfg["ei_strengths"]) * 3),
        ("ei_sweep_summary", len(cfg["ei_strengths"])),
        ("fi_sweep_uniform", len(cfg["uniform_rates"]) * 2),
    ):
        if not isinstance(result.get(key), list) or len(result[key]) != count:
            raise PingstoreError(f"analysis grid incomplete: {key}")
    rates, ei = [], []
    for entry in result["rasters"]:
        with np.load(source.export / entry["file"], allow_pickle=False) as raw:
            data = {
                k: np.array(raw[k]) if raw[k].ndim else raw[k].item() for k in raw.files
            }
        (rates if entry["job"]["kind"] == "rate_raster" else ei).append(data)
    started = time.monotonic()
    with stage_run(
        REPO,
        recipe.SLUG,
        "present",
        inputs={"analysis": source, "compute": compute},
        run_id=run_id,
        configuration={
            "schema": "exp038.presentation/v2",
            "labels": "recorded image class; bidirectional loop strength; explicit population-mean sum",
        },
    ) as run:
        theme.set_paper_mode(True)
        out, rid = run.export, run.run_id
        plot_rate_rasters(rates, out / "rate_rasters__ping", rid)
        plot_fi_curve(rates, out / "fi_curve__ping", rid)
        plot_fi_curve_uniform(
            result["plot_data"]["uniform"], out / "fi_curve_uniform", rid
        )
        plot_ei_rasters(ei, out / "ei_rasters", rid)
        fig_loop_transfer_compound(
            result["ei_sweep_summary"],
            ei[0],
            ei[-1],
            out / "loop_transfer_compound",
            rid,
            rhythmicity=result["rhythmicity"]["rows"],
        )
        duration = time.monotonic() - started
        write_json_atomic(
            out / "numbers.json",
            {
                **{key: value for key, value in result.items() if key != "rasters"},
                "illustrative_labels": {
                    "rate_rasters": [sample["label"] for sample in rates],
                    "ei_rasters": [sample["label"] for sample in ei],
                },
                "run_id": rid,
                "duration_s": duration,
                "duration": format_duration(duration),
                "git_sha": run.details["provenance"]["git_commit"],
                "circuit_files": copy_circuits(run),
            },
        )
    return run.run_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--run-id")
    a = p.parse_args()
    try:
        print(present(a.source, run_id=a.run_id))
    except (PingstoreError, OSError, KeyError, ValueError) as exc:
        p.exit(1, f"exp038 present: {exc}\n")


def plot_rate_rasters(samples: list[dict], out_path: Path, run_id: str) -> None:
    """One row per input-rate value; same E-over-I stacked layout as
    plot_ei_rasters so the two figures are visually comparable."""
    theme.apply()
    n = len(samples)
    n_e = EI_RASTER_N_E_PLOT
    n_i = EI_RASTER_N_I_PLOT
    gap = 6
    fig, axes = plt.subplots(
        n,
        1,
        figsize=(7.2, max(3.15, 0.62 * n + 0.7)),
        sharex=True,
        gridspec_kw={"hspace": 0.18},
    )
    if n == 1:
        axes = [axes]
    for i, (ax, s) in enumerate(zip(axes, samples, strict=True)):
        T = s["e"].shape[0]
        t_axis = np.arange(T) * s["dt"]
        e_t, e_n = np.where(s["e"])
        i_t, i_n = np.where(s["i"])
        ax.scatter(
            t_axis[e_t],
            e_n,
            s=2.0,
            c=theme.INK_BLACK,
            marker="|",
            linewidths=0.4,
        )
        ax.scatter(
            t_axis[i_t],
            i_n + n_e + gap,
            s=2.0,
            c=theme.DEEP_RED,
            marker="|",
            linewidths=0.4,
        )
        ax.set_ylim(-2, n_e + n_i + gap + 2)
        ax.set_yticks([n_e / 2, n_e + gap + n_i / 2])
        ax.set_yticklabels(["E", "I"])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, s["t_ms"])
        i_rate_str = f"\nI = {s['i_rate_hz']:.1f} Hz" if "i_rate_hz" in s else ""
        ax.text(
            1.012,
            0.5,
            f"input = {s['spike_rate']:.1f} Hz\nE = {s['e_rate_hz']:.1f} Hz"
            + i_rate_str,
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=theme.SIZE_ANNOTATION,
        )
        if i == 0:
            ax.set_title(
                f"Trained PING input-rate sweep — MNIST label {s['label']}\n"
                "E spikes black; I spikes red",
                fontsize=theme.SIZE_TITLE,
            )
        if i < n - 1:
            ax.tick_params(axis="x", labelbottom=False)
    axes[-1].set_xlabel("time (ms)")
    theme.label_panels(axes)
    fig.subplots_adjust(left=0.07, right=0.76, top=0.9, bottom=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


def plot_fi_curve_uniform(
    rows: list[dict],
    out_path: Path,
    run_id: str,
    zoom_rows: list[dict] | None = None,
) -> None:
    """Two-panel f-I figure under spatially uniform Poisson input:
    COBA (E + I) on the left, PING (E + I) on the right. If `zoom_rows`
    is provided, a third panel below adds the 0-10 Hz zoom overlaying
    both models' E curves to expose the recruitment cliff."""
    theme.apply()
    if zoom_rows is None:
        fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.1))
        top_axes = list(axes)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.2))
        top_axes = list(axes[0])
    titles = {"ping": "PING (I-loop active)", "coba": "COBA (no I-loop)"}
    for ax, model in zip(top_axes, MODELS, strict=True):
        msel = sorted(
            [r for r in rows if r["model"] == model],
            key=lambda r: r["input_rate_hz"],
        )
        xs = [r["input_rate_hz"] for r in msel]
        e_ys = [r["e_rate_hz"] for r in msel]
        i_ys = [r["i_rate_hz"] for r in msel]
        ax.plot(xs, e_ys, marker="o", color=theme.INK_BLACK, lw=1.5, label="E")
        ax.plot(xs, i_ys, marker="s", color=theme.DEEP_RED, lw=1.5, label="I")
        if model == "ping":
            ax.plot(
                xs,
                [r["e_plus_i_rate_hz"] for r in msel],
                marker="^",
                color=theme.AMBER,
                lw=1.5,
                ls="--",
                label="E + I (sum)",
            )
        ax.set_xlabel("Input Poisson rate (Hz, per channel)", fontsize=theme.SIZE_LABEL)
        ax.set_ylabel("Per-cell firing rate (Hz)", fontsize=theme.SIZE_LABEL)
        ax.set_title(titles[model], fontsize=theme.SIZE_TITLE)
        ax.legend(fontsize=theme.SIZE_LABEL, frameon=False, loc="upper left")

    # share the y-axis across the two panels so COBA's saturation and PING's
    # compression are read on one scale (the whole point of the comparison)
    top_max = max(
        (
            max(
                r["e_rate_hz"],
                r["i_rate_hz"],
                r["e_plus_i_rate_hz"] if r["model"] == "ping" else 0.0,
            )
            for r in rows
        ),
        default=1.0,
    )
    for ax in top_axes:
        ax.set_ylim(0, top_max * 1.05)

    if zoom_rows is not None:
        # Bottom row: zoom 0-10 Hz, one panel per model, same scheme
        # as the top row.
        for ax, model in zip(axes[1], MODELS, strict=True):
            msel = sorted(
                [r for r in zoom_rows if r["model"] == model],
                key=lambda r: r["input_rate_hz"],
            )
            xs = [r["input_rate_hz"] for r in msel]
            e_ys = [r["e_rate_hz"] for r in msel]
            i_ys = [r["i_rate_hz"] for r in msel]
            ax.plot(xs, e_ys, color=theme.INK_BLACK, lw=1.5, label="E")
            ax.plot(xs, i_ys, color=theme.DEEP_RED, lw=1.5, label="I")
            if model == "ping":
                ax.plot(
                    xs,
                    [r["e_plus_i_rate_hz"] for r in msel],
                    color=theme.AMBER,
                    lw=1.5,
                    ls="--",
                    label="E + I (sum)",
                )
            ax.set_xlabel(
                "Input Poisson rate (Hz, per channel)", fontsize=theme.SIZE_LABEL
            )
            ax.set_ylabel("Per-cell firing rate (Hz)", fontsize=theme.SIZE_LABEL)
            ax.set_title(
                f"{titles[model]} — 0–10 Hz zoom",
                fontsize=theme.SIZE_TITLE,
            )
            ax.set_xlim(0, 10)
            ax.legend(fontsize=theme.SIZE_LABEL, frameon=False, loc="upper left")

    fig.suptitle(
        "Population f-I curves: trained PING and COBA, uniform Poisson input",
        fontsize=theme.SIZE_TITLE,
    )
    theme.label_panels(axes.flat if zoom_rows is not None else axes)
    fig.tight_layout()
    save_figure(fig, out_path)  # line/curve plot: SVG + PDF
    plt.close(fig)


def plot_fi_curve(samples: list[dict], out_path: Path, run_id: str) -> None:
    """f-I curve from the same data that plot_rate_rasters consumed.
    x-axis: input Poisson rate (Hz, per channel). y-axis: per-cell mean
    firing rate of E (black) and I (red) populations across the trial."""
    theme.apply()
    fig, ax = plt.subplots(figsize=(5.6, 3.15))
    xs = [s["spike_rate"] for s in samples]
    e_ys = [s["e_rate_hz"] for s in samples]
    i_ys = [s["i_rate_hz"] for s in samples]
    ax.plot(xs, e_ys, marker="o", color=theme.INK_BLACK, lw=1.5, label="E")
    ax.plot(xs, i_ys, marker="s", color=theme.DEEP_RED, lw=1.5, label="I")
    ax.set_xlabel("Input Poisson rate (Hz, per channel)", fontsize=theme.SIZE_LABEL)
    ax.set_ylabel("Per-cell firing rate (Hz)", fontsize=theme.SIZE_LABEL)
    ax.legend(fontsize=theme.SIZE_LABEL, frameon=False)
    fig.suptitle(
        f"Trained PING f-I curve (MNIST label {samples[0]['label']})",
        fontsize=theme.SIZE_TITLE,
    )
    fig.tight_layout()
    save_figure(fig, out_path)  # line/curve plot: SVG + PDF
    plt.close(fig)


def plot_ei_rasters(samples: list[dict], out_path: Path, run_id: str) -> None:
    """One row per ei value; I units stack over E units so the PING-style
    E-then-I cadence reads as alternating bursts when it appears."""
    theme.apply()
    n = len(samples)
    n_e = EI_RASTER_N_E_PLOT
    n_i = EI_RASTER_N_I_PLOT
    gap = 6
    fig, axes = plt.subplots(
        n,
        1,
        figsize=(5.6, 3.15),
        sharex=True,
        gridspec_kw={"hspace": 0.18},
    )
    if n == 1:
        axes = [axes]
    for i, (ax, s) in enumerate(zip(axes, samples, strict=True)):
        T = s["e"].shape[0]
        t_axis = np.arange(T) * s["dt"]
        e_t, e_n = np.where(s["e"])
        i_t, i_n = np.where(s["i"])
        ax.scatter(
            t_axis[e_t],
            e_n,
            s=2.0,
            c=theme.INK_BLACK,
            marker="|",
            linewidths=0.4,
        )
        ax.scatter(
            t_axis[i_t],
            i_n + n_e + gap,
            s=2.0,
            c=theme.DEEP_RED,
            marker="|",
            linewidths=0.4,
        )
        ax.set_ylim(-2, n_e + n_i + gap + 2)
        ax.set_yticks([n_e / 2, n_e + gap + n_i / 2])
        ax.set_yticklabels(["E", "I"])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, s["t_ms"])
        ax.text(
            1.012,
            0.5,
            f"s = {s['ei_strength']:g}",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=theme.SIZE_LABEL,
        )
        if i < n - 1:
            ax.tick_params(axis="x", labelbottom=False)
    axes[-1].set_xlabel("time (ms)")
    theme.label_panels(axes)
    fig.subplots_adjust(left=0.07, right=0.88, top=0.98, bottom=0.12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg", "pdf"))
    plt.close(fig)


def _despine(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def fig_loop_transfer_compound(
    points, raster_lo, raster_hi, out_path, run_id, *, rhythmicity
):
    """Two illustrative rasters with saved mean and sample-SD transfer curves."""
    theme.apply()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the saved 16:9 exact
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(180 / 25.4, 4.2))  # 16:9, full text width
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[3.0, 2.6],
        hspace=0.8,
        wspace=0.62,
        top=0.93,
        bottom=0.1,
        left=0.07,
        right=0.97,
    )

    n_e, n_i, gap = EI_RASTER_N_E_PLOT, EI_RASTER_N_I_PLOT, 6
    raster_axes = []
    for col, s in enumerate((raster_lo, raster_hi)):
        ax = fig.add_subplot(gs[0, col])
        raster_axes.append(ax)
        T = s["e"].shape[0]
        t_axis = np.arange(T) * s["dt"]
        e_t, e_n = np.where(s["e"])
        i_t, i_n = np.where(s["i"])
        ax.scatter(
            t_axis[e_t], e_n, s=1.6, c=theme.INK_BLACK, marker="|", linewidths=0.4
        )
        ax.scatter(
            t_axis[i_t],
            i_n + n_e + gap,
            s=1.6,
            c=theme.DEEP_RED,
            marker="|",
            linewidths=0.4,
        )
        ax.set_ylim(-2, n_e + n_i + gap + 2)
        ax.set_yticks([n_e / 2, n_e + gap + n_i / 2])
        ax.set_yticklabels(["E", "I"])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, s["t_ms"])
        ax.set_xlabel("time (ms)")
        tag = "loop off" if s["ei_strength"] == 0 else "loop on after training"
        ax.set_title(
            f"s = {s['ei_strength']:g}: {tag}", loc="left", fontweight="semibold"
        )
        _despine(ax)

    summary = points

    eis = np.asarray([p["ei_strength"] for p in summary])
    ax_r = fig.add_subplot(gs[1, 0])
    hid = np.asarray([p["hid_rate_hz"] for p in summary])
    inh = np.asarray([p["inh_rate_hz"] for p in summary])
    hid_sd = np.asarray([p["hid_rate_hz_sd"] for p in summary])
    inh_sd = np.asarray([p["inh_rate_hz_sd"] for p in summary])
    ax_r.plot(eis, hid, marker="o", ms=3, color=theme.INK_BLACK, label="E")
    ax_r.plot(eis, inh, marker="s", ms=3, color=theme.DEEP_RED, label="I")
    ax_r.fill_between(
        eis, hid - hid_sd, hid + hid_sd, color=theme.INK_BLACK, alpha=0.15, linewidth=0
    )
    ax_r.fill_between(
        eis, inh - inh_sd, inh + inh_sd, color=theme.DEEP_RED, alpha=0.15, linewidth=0
    )
    ax_r.set_xlabel("inference E↔I strength s")
    ax_r.set_ylabel("rate (Hz)")
    ax_r.legend(fontsize=theme.SIZE_LEGEND, frameon=False)
    _despine(ax_r)
    rhythm = ax_r.twinx()
    rhythm.plot(
        [row["ei_strength"] for row in rhythmicity],
        [np.nan if row["contrast"] is None else row["contrast"] for row in rhythmicity],
        color=theme.ELECTRIC_CYAN,
        marker="^",
        ms=3,
        ls="--",
        label="Rhythmicity (one image)",
    )
    rhythm.set_ylabel("rhythmicity contrast", color=theme.ELECTRIC_CYAN)
    rhythm.set_ylim(0, 1.05)
    rhythm.tick_params(axis="y", colors=theme.ELECTRIC_CYAN)
    rhythm.spines["top"].set_visible(False)
    lines = ax_r.lines + rhythm.lines
    ax_r.legend(
        lines,
        [line.get_label() for line in lines],
        fontsize=theme.SIZE_LEGEND - 1,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=3,
        handlelength=1.5,
        columnspacing=0.8,
        borderaxespad=0,
    )

    ax_a = fig.add_subplot(gs[1, 1])
    accs = np.asarray([p["acc"] for p in summary])
    acc_sds = np.asarray([p["acc_sd"] for p in summary])
    base_acc = summary[0]["acc"]
    ax_a.axhline(
        base_acc,
        color=theme.LABEL,
        lw=1.0,
        ls="--",
        label=f"COBA baseline {base_acc:.0f}%",
    )
    ax_a.plot(eis, accs, marker="s", ms=3, color=theme.GREY_MID, label="transfer")
    ax_a.fill_between(
        eis,
        accs - acc_sds,
        accs + acc_sds,
        color=theme.GREY_MID,
        alpha=0.15,
        linewidth=0,
    )
    ax_a.set_ylim(0, 100)
    ax_a.set_xlabel("inference E↔I strength s")
    ax_a.set_ylabel("test accuracy (%)")
    ax_a.legend(fontsize=theme.SIZE_LEGEND, frameon=False, loc="lower left")
    _despine(ax_a)

    theme.label_panels((*raster_axes, ax_r, ax_a))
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
