"""Present one HCO as a four-panel dynamics figure from explicit run evidence.

Run custom/plots.py --source ANALYSE_ID. Both voltages, directional conductances,
the voltage phase portrait and injected currents come from the same 200 ms
trajectory. The native compiled circuit is retained for the appendix.
"""

import argparse
import shutil
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from snnlab import lang, viz

from experiments import theme
from experiments.archive.exp147.code.recipe import validate_configuration
from experiments.recordings import (
    describe_trial,
    selected_input,
    trial_summary,
)
from libraries.atomic import load_json, replacement, write_json_atomic


def network_diagram(bundle):
    """Resolve the saved circuit with explicit routes and target-first weight labels."""
    native = lang.diagram(bundle, view="circuit")
    symbols = {"n1": "N_1", "n2": "N_2"}
    diagram = replace(
        native,
        title="Reciprocal graded inhibition",
        nodes=tuple(
            replace(
                node,
                detail=node.detail.splitlines()[0].replace("1 neurons", "1 neuron"),
            )
            for node in native.nodes
            if node.id in symbols
        ),
        edges=tuple(edge for edge in native.edges if edge.role != "output"),
        groups=(),
    )
    positions = {"n1": (0, 0), "n2": (500, 0)}
    routes = dict(
        n1_to_n2=viz.EdgeLayout(source_port="upper_right", target_port="upper_left"),
        n2_to_n1=viz.EdgeLayout(source_port="lower_left", target_port="lower_right"),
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
        },
        edges={
            edge.id: replace(
                routes[edge.id],
                label=viz.DiagramLabel(
                    rf"$W_{{{symbols[edge.target]} , {symbols[edge.source]}}}$"
                ),
            )
            for edge in diagram.edges
        },
        defaults=viz.LayoutDefaults(
            node=viz.NodeLayout(content_align="center", padding=16), gap=30
        ),
    )
    # Embedded math must keep its measured size independently of plot cropping.
    with matplotlib.rc_context({"savefig.bbox": None}):
        return viz.resolve_diagram(
            diagram, layout=layout, theme=viz.DiagramTheme(secondary_size=13)
        )


def figure(data, cfg):
    theme.apply()
    fig = plt.figure(figsize=(12, 9), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=(2.2, 1), height_ratios=(1.5, 1, 0.8))
    voltage_ax = fig.add_subplot(grid[0, 0])
    conductance_ax = fig.add_subplot(grid[1, 0], sharex=voltage_ax)
    phase_ax = fig.add_subplot(grid[:, 1])
    current_ax = fig.add_subplot(grid[2, 0], sharex=voltage_ax)
    initial = cfg["neuron"]["initial_voltage_mv"]
    time = np.r_[0.0, data["time_ms"]]
    for name, target, color in (
        ("n1", "n2", theme.INK_BLACK),
        ("n2", "n1", theme.DEEP_RED),
    ):
        voltage_ax.plot(
            time, np.r_[initial, data[f"{name}_voltage_mv"]], color=color, label=name
        )
        spikes = data[f"{name}_spikes"].astype(bool)
        voltage_ax.scatter(
            data["time_ms"][spikes],
            data[f"{name}_voltage_mv"][spikes],
            color=color,
            s=8,
            zorder=3,
        )
        synapse = cfg["synapse"]
        initial_g = synapse["g_max_us"] / (
            1
            + np.exp(
                -synapse["gamma_per_mv"]
                * (synapse["initial_gate_mv"] - synapse["bias_mv"])
            )
        )
        conductance_ax.plot(
            time,
            np.r_[initial_g, data[f"{name}_to_{target}_conductance_us"]],
            color=color,
            label=f"{name} → {target}",
        )
        current_ax.stairs(
            data[f"{name}_current_na"],
            np.r_[data["input_time_ms"], cfg["duration_ms"]],
            color=color,
            label=name,
            linestyle="-" if name == "n1" else "--",
        )
    x = np.r_[initial, data["n1_voltage_mv"]]
    y = np.r_[initial, data["n2_voltage_mv"]]
    phase_ax.plot(x, y, color=theme.GREY_MID, linewidth=0.8)
    phase_ax.scatter(x[0], y[0], color=theme.INK_BLACK, s=35, label="Start", zorder=4)
    phase_ax.scatter(
        x[-1], y[-1], color=theme.DEEP_RED, marker="s", s=30, label="End", zorder=4
    )
    # Arrows follow actual movement where the trajectory has resolvable extent.
    candidates = np.arange(0, len(x) - 100, 100)
    movement = np.hypot(
        x[candidates + 100] - x[candidates], y[candidates + 100] - y[candidates]
    )
    active = candidates[movement > 10]
    if len(active):
        for index in active[np.linspace(0, len(active) - 1, 4, dtype=int)]:
            phase_ax.annotate(
                "",
                xy=(x[index + 100], y[index + 100]),
                xytext=(x[index], y[index]),
                arrowprops=dict(arrowstyle="->", color=theme.GREY_DARK, lw=1.1),
            )
    voltage_ax.set(ylabel="Membrane voltage (mV)", xlim=(0, cfg["duration_ms"]))
    conductance_ax.set(ylabel="Inhibitory g (µS)")
    current_ax.set(ylabel="Current (nA)", xlabel="Time (ms)", ylim=(-0.08, 1.15))
    phase_ax.set(xlabel="n1 voltage (mV)", ylabel="n2 voltage (mV)", aspect="equal")
    for letter, ax in zip(
        "ABCD", (voltage_ax, conductance_ax, phase_ax, current_ax), strict=True
    ):
        ax.text(
            -0.1 if ax != phase_ax else -0.18,
            1.04,
            letter,
            transform=ax.transAxes,
            fontsize=theme.SIZE_PANEL,
            weight="bold",
            va="bottom",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", fontsize=8)
    for ax in (voltage_ax, conductance_ax, current_ax):
        for onset in (5, 10):
            ax.axvline(onset, color=theme.GREY_LIGHT, linestyle=":", linewidth=0.7)
    voltage_ax.tick_params(labelbottom=False)
    conductance_ax.tick_params(labelbottom=False)
    return fig


def present(*, source, run_id=None):
    analysed = selected_input(
        REPO / "experiments", source, experiment="exp147", stage="analyse"
    )
    ref = analysed.details["inputs"]["compute"]
    computed = selected_input(
        REPO / "experiments",
        ref["run_id"],
        experiment="exp147",
        stage="compute",
        reference=ref,
    )
    cfg = analysed.details["execution"]["configuration"]
    validate_configuration(cfg)
    if (
        cfg != computed.details["execution"]["configuration"]
        or not load_json(analysed.file("results.json"))["independent_euler_passed"]
    ):
        raise ValueError("presentation requires matching validated evidence")
    target_dir = REPO / ".build/figures" / "exp147"
    stage_inputs = {"analyse": analysed, "compute": computed}
    with replacement(target_dir) as candidate:
        result_dir = candidate
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(
            "exp147", "present", cfg, stage_inputs, identity=str(target_dir)
        )
        (result_dir / ".scratch").mkdir()
        with np.load(analysed.file("traces.npz")) as data:
            fig = figure(data, cfg)
        for suffix in ("svg", "png"):
            fig.savefig(result_dir / f"hco.{suffix}", dpi=180)
        plt.close(fig)
        bundle = lang.load_bundle(
            computed.restore_bundle(
                "simulation/network.bundle",
                (result_dir / ".scratch") / "diagram.bundle",
            )
        )
        circuit = network_diagram(bundle)
        with matplotlib.rc_context({"savefig.bbox": None}):
            for extension in ("svg", "png"):
                viz.render_diagram(circuit, result_dir / f"circuit.{extension}")
        trial_metadata["execution"]["snnlab_version"] = version("snnlab")
        shutil.copyfile(analysed.file("results.json"), result_dir / "numbers.json")
        shutil.rmtree(result_dir / ".scratch")
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        write_json_atomic(result_dir / "details.json", trial_metadata)
        write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
    return trial_metadata["run_id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.set_defaults(run_id=None)
    present(**vars(parser.parse_args()))
