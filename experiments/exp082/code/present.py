"""Render explicit saved analysis and its pinned recordings; no upstream execution.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed Pingstore run.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import argparse
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from experiments import theme
from experiments.exp082.code import recipe
from experiments.exp082.code.custom import evidence, inputs
from experiments.exp082.code.custom.network_artifacts import copy_circuits
from experiments.exp082.code.recipe import (
    CLASS_PROBABILITY_TICKS,
    DT_MS,
    N_CLASSES,
    SINGLE_TRIAL_TRANSITION_WINDOW_MS,
)
from matplotlib.patches import Rectangle
from pingstore.library import PingstoreError, load_json, write_json_atomic
from snnlab import viz


def schematic_diagrams():
    """Lay out the documented model; these are illustrations, not execution evidence."""
    specifications = [
        {
            "name": "ping",
            "title": "PING stream classifier",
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
        }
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
            name="exp082_" + spec["name"],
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


def build_continuous_stream_compound(stream, summary, output_stem: Path) -> None:
    """Draw the compound directly from saved scientific arrays."""
    plot_continuous_stream_compound(stream, summary, output_stem)


def present(identity, *, run_id=None):
    source = inputs.source(REPO, identity, "analyse")
    if set(source.details["inputs"]) not in (
        {"compute", "bank"},
        {"compute", "showcase", "bank"},
    ):
        raise PingstoreError("analysis must pin evaluation, showcase and bank")
    pin = source.details["inputs"]["compute"]
    compute = inputs.source(REPO, pin["run_id"], "compute", reference=pin)
    cfg, bank, _ = inputs.compute_evidence(REPO, compute)
    if source.details["inputs"]["bank"] != bank.reference:
        raise PingstoreError("analysis bank differs from compute ancestry")
    showcase_pin = source.details["inputs"].get("showcase")
    showcase = (
        inputs.source(REPO, showcase_pin["run_id"], "compute", reference=showcase_pin)
        if showcase_pin is not None
        else compute
    )
    showcase_bank, showcase_record = evidence.showcase_evidence(REPO, showcase)
    if showcase_bank.reference != bank.reference:
        raise PingstoreError("showcase and evaluation use different banks")
    result = load_json(source.export / "numbers.json")
    expected = [
        {k: j[k] for k in ("seed", "duration_ms", "rate_hz")} for j in recipe.jobs(cfg)
    ]
    if (
        result.get("schema") != "exp082.analysis/v2"
        or [
            {k: r.get(k) for k in ("seed", "duration_ms", "rate_hz")}
            for r in result.get("grid_per_seed", [])
        ]
        != expected
    ):
        raise PingstoreError("analysis grid incomplete or inconsistent")
    arrays = evidence.arrays(source.export / "display.npz")
    streams = {}
    for name in ("matched", "variable"):
        raw, _ = evidence.stream(compute, name)
        streams[name] = {**raw, **result[name + "_stream"]}
    for name in recipe.SHOWCASE_TARGETS:
        raw, _ = evidence.stream(
            showcase, name, conditions=showcase_record["configuration"]["conditions"]
        )
        streams[name] = {**raw, **result[name + "_stream"]}
    if result.get("showcase_selection") != {
        key: showcase_record[key] for key in ("configuration", "candidates", "selected")
    }:
        raise PingstoreError("analysis showcase selection differs")
    index = result["single_trial_segment_index"]
    matched = streams["matched"]
    if (
        type(index) is not int
        or not 0 <= index < 5
        or matched["correct"][index] != 1
        or any(matched["correct"][:index])
    ):
        raise PingstoreError("analysis explanatory-trial selection differs")
    start, stop = matched["boundaries"][index : index + 2]
    streams["single_trial"] = {
        **result["single_trial"],
        "pixels": matched["pixels"][index : index + 1],
        **{k: matched[k][start:stop] for k in ("spikes_e", "spikes_i", "spikes_out")},
    }
    for name, stream in streams.items():
        for key in ("probabilities", "counts", "final_counts"):
            stream[key] = arrays[name + "_" + key]
        n = len(stream["spikes_out"])
        if (
            stream["probabilities"].shape != (n, 10)
            or stream["counts"].shape != (n, 10)
            or stream["final_counts"].shape != (10,)
        ):
            raise PingstoreError("analysis display dimensions differ")
        if not np.isfinite(stream["probabilities"]).all():
            raise PingstoreError("nonfinite display values")
    with inputs.execution(
        REPO,
        "present",
        sources={"analysis": source},
        run_id=run_id,
        configuration={"schema": "exp082.presentation/v3"},
    ) as run:
        out, rid = run.export, run.run_id
        plot_variable_headline(streams["hero"], out / "hero_stream.svg", rid)
        plot_variable_headline(
            streams["alternative"], out / "alternative_stream.svg", rid
        )
        plot_single_trial(streams["single_trial"], out / "single_trial.svg", rid)
        plot_single_trial_transition(
            streams["single_trial"], out / "single_trial_transition.svg", rid
        )
        plot_stream(streams["matched"], out / "matched_stream.svg", rid)
        plot_variable_headline(streams["variable"], out / "variable_stream.svg", rid)
        plot_psychometric(result["plot_data"], out / "psychometric_200ms.svg", rid)
        plot_duration_rate_summary(
            result["plot_data"], out / "duration_rate_summary.svg", rid
        )
        build_continuous_stream_compound(
            streams["hero"],
            result["plot_data"],
            out / "continuous_stream_compound",
        )
        write_json_atomic(
            out / "numbers.json",
            {**result, "run_id": rid, "circuit_files": copy_circuits(run)},
        )
    return run.run_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--run-id")
    a = p.parse_args()
    try:
        present(a.source, run_id=a.run_id)
    except (PingstoreError, OSError, KeyError, ValueError, RuntimeError) as exc:
        p.exit(1, f"exp082 present: {exc}\n")


def _rate_alpha(rate_hz: float, rates_hz: np.ndarray) -> float:
    """Map the displayed log-rate range onto a visible opacity range."""
    log_rates = np.log(np.asarray(rates_hz, dtype=float))
    if log_rates.max() == log_rates.min():
        return 1.0
    return float(
        0.2
        + 0.8
        * (np.log(rate_hz) - log_rates.min())
        / (log_rates.max() - log_rates.min())
    )


def plot_stream(result: dict[str, Any], path: Path, run_id: str) -> None:
    theme.apply()
    spikes_e = result["spikes_e"]
    spikes_i = result["spikes_i"]
    probabilities = result["probabilities"]
    time_ms = np.arange(len(spikes_e)) * DT_MS
    fig, axes = plt.subplots(
        3, 1, figsize=(6.5, 5.4), sharex=True, constrained_layout=True
    )
    e_t, e_n = np.nonzero(spikes_e[:, :200])
    i_t, i_n = np.nonzero(spikes_i[:, :64])
    axes[0].scatter(e_t * DT_MS, e_n, s=1, color=theme.INK_BLACK)
    axes[1].scatter(i_t * DT_MS, i_n, s=2, color=theme.DEEP_RED)
    for label in range(N_CLASSES):
        axes[2].plot(time_ms, probabilities[:, label], lw=0.9, label=str(label))
    for boundary in result["boundaries"][1:-1]:
        for axis in axes:
            axis.axvline(boundary * DT_MS, color=theme.GREY_MID, lw=0.7, ls=":")
    axes[0].set_ylabel("E neuron")
    axes[1].set_ylabel("I neuron")
    axes[2].set(xlabel="time (ms)", ylabel="softmax count share", ylim=(0, 1))
    axes[2].legend(ncol=5, frameon=False, fontsize=7)
    theme.label_panels(axes)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def plot_stream_headline(
    result: dict[str, Any],
    path: Path,
    run_id: str,
    *,
    annotate_final_counts: bool = False,
    segment_band_thumbnails: bool = False,
) -> None:
    """Exp048-Figure-1-style streaming headline for one or more trials."""
    theme.apply()
    conditions = result["conditions"]
    boundaries = np.asarray(result["boundaries"], dtype=int)
    starts = boundaries[:-1]
    stops = boundaries[1:]
    starts_ms = starts * DT_MS
    stops_ms = stops * DT_MS
    total_ms = stops_ms[-1]
    time_ms = np.arange(len(result["spikes_e"])) * DT_MS
    labels = result["labels"]
    predictions = result["predictions"]

    fig = plt.figure(figsize=(6.9, 5.33), dpi=150)
    grid = fig.add_gridspec(
        4,
        1,
        height_ratios=[1.35, 2.2, 1.2, 2.0],
        hspace=0.18,
    )

    thumbnail_axis = fig.add_subplot(grid[0])
    thumbnail_axis.set(xlim=(0, total_ms), ylim=(0, 1))
    thumbnail_axis.set_xticks([])
    thumbnail_axis.set_yticks([])
    for spine in thumbnail_axis.spines.values():
        spine.set_visible(False)
    rates = np.asarray([condition[1] for condition in conditions], dtype=float)
    for index, ((duration_ms, rate_hz), start_ms, stop_ms) in enumerate(
        zip(conditions, starts_ms, stops_ms, strict=True)
    ):
        axis_box = thumbnail_axis.get_position()
        if segment_band_thumbnails:
            width = (stop_ms - start_ms) / total_ms * axis_box.width * 0.88
            left = axis_box.x0 + start_ms / total_ms * axis_box.width
            bottom = axis_box.y0 + 0.005
            height = axis_box.height - 0.02
            aspect = "auto"
            badge_y = 0.95
        else:
            centers = (starts_ms + stops_ms) / 2
            spacing = np.diff(centers).min() if len(centers) > 1 else total_ms
            width = min(0.085, spacing / total_ms * axis_box.width * 0.8)
            width = min(
                width,
                (axis_box.height - 0.045) * fig.get_figheight() / fig.get_figwidth(),
            )
            height = width * fig.get_figwidth() / fig.get_figheight()
            left = (
                axis_box.x0
                + (start_ms + stop_ms) / 2 / total_ms * axis_box.width
                - width / 2
            )
            bottom = axis_box.y0 + 0.035
            aspect = "equal"
            badge_y = -0.05
        inset = fig.add_axes(  # ty: ignore[no-matching-overload]
            [left, bottom, width, height]
        )
        inset.imshow(
            np.asarray(result["pixels"])[index].reshape(28, 28),
            cmap="Greys",
            interpolation="nearest",
            aspect=aspect,
            alpha=_rate_alpha(rate_hz, rates),
        )
        inset.set_xticks([])
        inset.set_yticks([])
        colour = (
            theme.INK_BLACK if predictions[index] == labels[index] else theme.DEEP_RED
        )
        inset.text(
            0.05,
            badge_y,
            f"{labels[index]}→{predictions[index]}",
            transform=inset.transAxes,
            ha="left",
            va="top",
            fontsize=theme.SIZE_LABEL,
            color="white",
            weight="bold",
            bbox=dict(
                facecolor=colour,
                edgecolor="none",
                boxstyle="round,pad=0.2",
                alpha=0.95,
            ),
        )
        thumbnail_axis.text(
            (start_ms + stop_ms) / 2,
            1.02 if index % 2 == 0 else 1.15,
            f"{duration_ms:g} ms · {rate_hz:g} Hz",
            transform=thumbnail_axis.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=theme.SIZE_LABEL - 2,
            color=theme.MUTED,
            clip_on=False,
        )

    panel_axes = [thumbnail_axis]
    raster_specs = (
        (result["spikes_e"][:, :200], "E cell", theme.INK_BLACK, 2.0, 200),
        (result["spikes_i"][:, :64], "I cell", theme.DEEP_RED, 2.0, 64),
    )
    for row, (spikes, label, colour, size, population) in enumerate(
        raster_specs, start=1
    ):
        axis = fig.add_subplot(grid[row])
        panel_axes.append(axis)
        spike_times, neurons = np.nonzero(spikes)
        axis.scatter(
            spike_times * DT_MS,
            neurons,
            s=size,
            c=colour,
            marker="|",
            linewidths=0.4,
        )
        axis.set(xlim=(0, total_ms), ylim=(0, spikes.shape[1]))
        axis.set_yticks([0, spikes.shape[1]], ["0", f"{population}"])
        axis.set_ylabel(label, fontsize=theme.SIZE_LABEL)
        axis.tick_params(axis="x", labelbottom=False)
        axis.spines[["top", "right"]].set_visible(False)
        for boundary in starts_ms[1:]:
            axis.axvline(boundary, color=theme.GREY_MID, lw=0.5, ls=":", alpha=0.7)

    evidence_axis = fig.add_subplot(grid[3])
    probabilities = result["probabilities"]
    for class_index in range(N_CLASSES):
        evidence_axis.plot(
            time_ms,
            probabilities[:, class_index],
            color=theme.GREY_MID,
            lw=0.6,
            alpha=0.45,
        )
    final_counts = np.asarray(result["final_counts"])
    final_winner = result["winner"]
    if annotate_final_counts and final_winner not in set(labels):
        evidence_axis.plot(
            time_ms,
            probabilities[:, final_winner],
            color=theme.INK_BLACK,
            lw=1.5,
        )
    for index, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        evidence_axis.plot(
            time_ms[start:stop],
            probabilities[start:stop, labels[index]],
            color=theme.DEEP_RED,
            lw=2.2,
        )
    for boundary in starts_ms[1:]:
        evidence_axis.axvline(
            boundary,
            color=theme.GREY_MID,
            lw=0.5,
            ls=":",
            alpha=0.7,
        )
    evidence_axis.axhline(0.5, color=theme.GREY_MID, lw=0.5, ls="--", alpha=0.6)
    evidence_axis.set(
        xlim=(0, total_ms),
        ylim=(0, 1),
        xlabel="time (ms)",
        ylabel="softmax share\n" + r"$p_c(u)$",
    )
    evidence_axis.set_yticks(CLASS_PROBABILITY_TICKS)
    evidence_axis.spines[["top", "right"]].set_visible(False)
    if annotate_final_counts:
        true_class = int(labels[0])
        runner_up_class = result["runner_up"]
        margin = result["margin"]
        if true_class == final_winner:
            summary = (
                f"correct class {true_class}: {final_counts[true_class]} spikes · "
                f"runner-up {runner_up_class}: {final_counts[runner_up_class]} spikes · "
                f"margin {margin}"
            )
        else:
            summary = (
                f"true {true_class}: {final_counts[true_class]} spikes · "
                f"winner {final_winner}: {final_counts[final_winner]} spikes · "
                f"margin {margin}"
            )
        evidence_axis.text(
            0.01,
            0.98,
            summary,
            transform=evidence_axis.transAxes,
            ha="left",
            va="top",
            fontsize=theme.SIZE_ANNOTATION,
            color=theme.INK_BLACK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82),
        )

    panel_axes.append(evidence_axis)
    theme.label_panels(panel_axes)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def plot_variable_headline(result: dict[str, Any], path: Path, run_id: str) -> None:
    """Plot the variable-condition stream used as the exp048 successor."""
    plot_stream_headline(result, path, run_id, segment_band_thumbnails=True)


def plot_single_trial(result: dict[str, Any], path: Path, run_id: str) -> None:
    """Plot one selected presentation to explain spike-count evidence."""
    plot_stream_headline(result, path, run_id, annotate_final_counts=True)


def plot_single_trial_transition(
    result: dict[str, Any],
    path: Path,
    run_id: str,
) -> None:
    """Resolve the output spikes behind the selected evidence transition."""
    theme.apply()
    start_ms, stop_ms = SINGLE_TRIAL_TRANSITION_WINDOW_MS
    start = int(round(start_ms / DT_MS))
    stop = int(round(stop_ms / DT_MS)) + 1
    spikes_out = np.asarray(result["spikes_out"])
    counts = np.asarray(result["counts"])
    probabilities = np.asarray(result["probabilities"])
    time_ms = np.arange(len(spikes_out)) * DT_MS
    true_class = int(result["labels"][0])
    winner = result["winner"]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(6.9, 4.8),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": (1.0, 1.4, 1.7)},
    )
    spike_times, spike_classes = np.nonzero(spikes_out[start:stop])
    spike_times_ms = (spike_times + start) * DT_MS
    spike_colours = [
        theme.DEEP_RED
        if class_index == true_class
        else theme.INK_BLACK
        if class_index == winner
        else theme.GREY_MID
        for class_index in spike_classes
    ]
    axes[0].scatter(
        spike_times_ms,
        spike_classes,
        c=spike_colours,
        marker="|",
        s=48,
        linewidths=1.2,
    )
    axes[0].set_ylabel("output class")
    axes[0].set_yticks(range(N_CLASSES))

    for class_index in range(N_CLASSES):
        colour = theme.GREY_MID
        width = 0.7
        alpha = 0.45
        if class_index == winner:
            colour, width, alpha = theme.INK_BLACK, 1.6, 1.0
        if class_index == true_class:
            colour, width, alpha = theme.DEEP_RED, 2.0, 1.0
        axes[1].step(
            time_ms[start:stop],
            counts[start:stop, class_index],
            where="post",
            color=colour,
            lw=width,
            alpha=alpha,
        )
        axes[2].step(
            time_ms[start:stop],
            probabilities[start:stop, class_index],
            where="post",
            color=colour,
            lw=width,
            alpha=alpha,
        )
    axes[1].set_ylabel(r"output count $z_c(u)$")
    axes[2].set(
        xlabel="time (ms)",
        ylabel="softmax share\n" + r"$p_c(u)$",
        ylim=(0, 1),
    )
    axes[2].set_yticks(CLASS_PROBABILITY_TICKS)
    axes[2].axhline(0.5, color=theme.GREY_MID, lw=0.5, ls="--", alpha=0.6)
    for axis in axes:
        axis.set_xlim(start_ms, stop_ms)
        axis.spines[["top", "right"]].set_visible(False)
    title = (
        f"true and winning class {true_class} (red)"
        if true_class == winner
        else f"true class {true_class} (red) · eventual winner {winner} (black)"
    )
    axes[0].set_title(title, loc="left", fontsize=theme.SIZE_LABEL)
    theme.label_panels(axes)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def plot_psychometric(rows: dict[str, Any], path: Path, run_id: str) -> None:
    theme.apply()
    plt.rcParams["svg.hashsalt"] = "pinglab-exp082"
    rates, means, sems = rows["rates"], rows["means"], rows["sems"]
    fig, axis = plt.subplots(figsize=(6.5, 3.66), constrained_layout=True)
    axis.errorbar(rates, means, yerr=sems, color=theme.INK_BLACK, marker="o", capsize=3)
    axis.set_xscale("log")
    axis.set_xticks(rates)
    axis.set_xticklabels([f"{rate:g}" for rate in rates])
    axis.set(xlabel="maximum-pixel input rate (Hz)", ylabel="accuracy", ylim=(0, 1))
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def plot_duration_rate_summary(
    rows: dict[str, Any],
    path: Path,
    run_id: str,
) -> None:
    """Exp048-Figure-2-style duration×rate map plus the 200-ms psychometric."""
    theme.apply()
    durations, rates = rows["durations"], rows["rates"]
    grid, sem = np.asarray(rows["grid"]), np.asarray(rows["grid_sem"])
    grid_percent = 100 * grid
    fig, (map_axis, curve_axis) = plt.subplots(
        1,
        2,
        figsize=(8.0, 3.5),
        constrained_layout=True,
        gridspec_kw={"width_ratios": (1.15, 1)},
    )
    image = map_axis.imshow(
        grid_percent,
        origin="lower",
        aspect="auto",
        vmin=0,
        vmax=100,
        cmap="magma",
    )
    map_axis.set_xticks(range(len(durations)), [f"{value:g}" for value in durations])
    map_axis.set_yticks(range(len(rates)), [f"{value:g}" for value in rates])
    map_axis.set(
        xlabel="presentation = readout duration (ms)",
        ylabel="maximum-pixel input rate (Hz)",
    )
    for rate_index in range(len(rates)):
        for duration_index in range(len(durations)):
            value = grid_percent[rate_index, duration_index]
            map_axis.text(
                duration_index,
                rate_index,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=theme.SIZE_LABEL - 1,
                color="white" if value < 55 else theme.INK_BLACK,
            )
    fig.colorbar(image, ax=map_axis, label="accuracy (%)", shrink=0.85)
    curve_axis.errorbar(
        rates, grid[:, -1], yerr=sem, color=theme.INK_BLACK, marker="o", capsize=3
    )
    curve_axis.set_xscale("log")
    curve_axis.set_xticks(rates, [f"{value:g}" for value in rates])
    curve_axis.tick_params(axis="x", labelrotation=60, labelsize=7)
    for label in curve_axis.get_xticklabels():
        label.set_horizontalalignment("right")
    curve_axis.set(xlabel="input rate (Hz)", ylabel="accuracy at 200 ms", ylim=(0, 1))
    curve_axis.spines[["top", "right"]].set_visible(False)
    theme.label_panels((map_axis, curve_axis))
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def plot_continuous_stream_compound(
    stream: dict[str, Any], rows: dict[str, Any], output_stem: Path
) -> None:
    """Render saved evidence on one 180 × 120 mm canvas, without image crops."""
    theme.apply()
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "savefig.bbox": None,
        }
    ):
        fig = plt.figure(figsize=(180 / 25.4, 120 / 25.4))
        left = fig.add_gridspec(
            4,
            1,
            left=0.09,
            right=0.61,
            bottom=0.105,
            top=0.94,
            height_ratios=(1.15, 2.2, 1.1, 2.0),
            hspace=0.25,
        )
        axes = [fig.add_subplot(left[i]) for i in range(4)]
        map_axis = fig.add_axes((0.755, 0.48, 0.18, 0.46))
        curve_axis = fig.add_axes((0.755, 0.105, 0.21, 0.25))
        color_axis = fig.add_axes((0.95, 0.48, 0.01, 0.46))
        boundaries = np.asarray(stream["boundaries"]) * DT_MS
        rates = np.asarray([condition[1] for condition in stream["conditions"]])
        total_ms = boundaries[-1]
        time_ms = np.arange(len(stream["probabilities"])) * DT_MS
        thumbnail_axis = axes[0]
        thumbnail_axis.set(xlim=(0, total_ms), ylim=(0, 1))
        thumbnail_axis.axis("off")
        for index, ((duration, rate), start, stop) in enumerate(
            zip(stream["conditions"], boundaries[:-1], boundaries[1:], strict=True)
        ):
            # Duration bands share the raster time axis; digit pixels remain square.
            thumbnail_axis.add_patch(
                Rectangle(
                    (start, 0),
                    stop - start,
                    0.56,
                    fill=False,
                    edgecolor=theme.INK_BLACK,
                    linewidth=0.6,
                    clip_on=False,
                )
            )
            box = thumbnail_axis.get_position()
            side = min(
                box.height * fig.get_figheight() * 0.50,
                (stop - start) / total_ms * box.width * fig.get_figwidth() * 0.82,
            )
            width, height = side / fig.get_figwidth(), side / fig.get_figheight()
            center = box.x0 + (start + stop) / 2 / total_ms * box.width
            inset = fig.add_axes(
                (center - width / 2, box.y0 + box.height * 0.03, width, height)
            )
            inset.imshow(
                np.asarray(stream["pixels"])[index].reshape(28, 28),
                cmap="Greys",
                interpolation="nearest",
                alpha=_rate_alpha(rate, rates),
            )
            inset.axis("off")
            thumbnail_axis.text(
                (start + stop) / 2,
                1.0,
                f"{duration:g} ms\n{rate:g} Hz",
                ha="center",
                va="top",
                fontsize=7,
                linespacing=1.2,
            )
            thumbnail_axis.text(
                (start + stop) / 2,
                -0.10,
                f"{stream['labels'][index]}→{stream['predictions'][index]}",
                ha="center",
                va="top",
                fontsize=7,
            )
        for axis, key, count, color, label in (
            (axes[1], "spikes_e", 200, theme.INK_BLACK, "E neuron"),
            (axes[2], "spikes_i", 64, theme.DEEP_RED, "I neuron"),
        ):
            times, neurons = np.nonzero(stream[key][:, :count])
            axis.scatter(
                times * DT_MS,
                neurons,
                marker="|",
                s=2.5,
                linewidths=0.35,
                color=color,
                rasterized=True,
            )
            axis.set(ylim=(0, count), ylabel=label)
            axis.set_yticks((0, count))
            axis.tick_params(axis="x", bottom=False, labelbottom=False)
        evidence_axis = axes[3]
        shares = stream["probabilities"]
        for index, (start, stop) in enumerate(
            zip(stream["boundaries"][:-1], stream["boundaries"][1:], strict=True)
        ):
            # Do not connect count resets across supplied digit boundaries.
            evidence_axis.plot(
                time_ms[start:stop], shares[start:stop], color=theme.GREY_LIGHT, lw=0.45
            )
            evidence_axis.plot(
                time_ms[start:stop],
                shares[start:stop, stream["labels"][index]],
                color=theme.DEEP_RED,
                lw=1.2,
            )
        evidence_axis.set(
            xlabel="time (ms)", ylabel="softmax count share", ylim=(0, 1.02)
        )
        evidence_axis.set_yticks((0, 0.5, 1), ("0", "0.5", "1"))
        from matplotlib.lines import Line2D

        evidence_axis.legend(
            handles=[
                Line2D([], [], color=theme.DEEP_RED, lw=1.2, label="True class"),
                Line2D([], [], color=theme.GREY_LIGHT, lw=1.2, label="Other classes"),
            ],
            loc="lower right",
            bbox_to_anchor=(1, 1.02),
            ncol=2,
            frameon=False,
            fontsize=7,
            borderaxespad=0,
        )
        evidence_axis.axhline(0.5, color=theme.GREY_LIGHT, lw=0.4, ls="--")
        for axis in axes[1:]:
            axis.set_xlim(0, total_ms)
            axis.spines[["top", "right"]].set_visible(False)
            for boundary in boundaries[1:-1]:
                axis.axvline(boundary, color=theme.GREY_MID, lw=0.45, ls=":")

        durations, rates = rows["durations"], rows["rates"]
        grid_percent = 100 * np.asarray(rows["grid"])
        image = map_axis.imshow(
            grid_percent, origin="lower", aspect="auto", vmin=0, vmax=100, cmap="magma"
        )
        map_axis.set_xticks(range(len(durations)), [f"{v:g}" for v in durations])
        map_axis.set_yticks(range(len(rates)), [f"{v:g}" for v in rates])
        map_axis.set(xlabel="duration (ms)", ylabel="max. input rate (Hz)")
        for (rate_index, duration_index), value in np.ndenumerate(grid_percent):
            map_axis.text(
                duration_index,
                rate_index,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value < 55 else theme.INK_BLACK,
            )
        colorbar = fig.colorbar(image, cax=color_axis, ticks=(0, 50, 100))
        colorbar.ax.set_title("%", fontsize=7, pad=5)
        curve_axis.errorbar(
            rates,
            100 * np.asarray(rows["grid"])[:, -1],
            yerr=100 * np.asarray(rows["grid_sem"]),
            color=theme.INK_BLACK,
            marker="o",
            markersize=2.8,
            lw=0.8,
            elinewidth=0.65,
            capsize=2,
            capthick=0.65,
        )
        curve_axis.set_xscale("log")
        curve_axis.set_xticks(
            (0.5, 1, 2, 5, 10, 25), ("0.5", "1", "2", "5", "10", "25")
        )
        curve_axis.set(
            xlabel="max. input rate (Hz)", ylabel="test accuracy (%)", ylim=(0, 100)
        )
        curve_axis.set_yticks((0, 50, 100))
        curve_axis.set_title("200 ms", fontsize=theme.SIZE_LABEL, loc="left")
        curve_axis.spines[["top", "right"]].set_visible(False)
        for axis, label in zip((*axes, map_axis, curve_axis), "ABCDEF", strict=True):
            box = axis.get_position()
            fig.text(
                0.022 if axis in axes else 0.68,
                box.y1,
                label,
                fontsize=10,
                weight="bold",
                va="top",
            )
        fig.savefig(output_stem.with_suffix(".svg"), dpi=600, facecolor="white")
        fig.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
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
