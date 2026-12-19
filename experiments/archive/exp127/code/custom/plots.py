"""Prepare a recorded classifier replay from explicitly selected SNNLab evidence.

The CLI requires explicit completed analysis evidence. Figures and browser
replays are written to a local figure preview; upstream execution is never
launched automatically.
"""

import argparse
import shutil
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]


import numpy as np
from snnlab import lang, viz

from experiments.archive.exp127.code.recipe import SLUG
from experiments.recordings import (
    describe_trial,
    selected_input,
    trial_summary,
)
from libraries.atomic import load_json, replacement, write_json_atomic


def circuit_diagram(bundle):
    """Lay out native weighted projections; omit recording and scoring aliases."""
    import matplotlib

    native = lang.diagram(bundle, view="circuit")
    known = {node.id for node in native.nodes if node.kind in ("input", "population")}
    symbols = dict(inputs="X", outputs="R")
    positions = dict(inputs=(0, 0), outputs=(420, 0))
    routes = {}
    title = "Three-input, two-output spike classifier"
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


def redraw_networks(presentation, *, run_id=None):
    """Preserve an explicit presentation's evidence and replace only its diagrams."""
    previous = selected_input(
        REPO / "experiments", presentation, experiment="exp127", stage="present"
    )
    sources = {
        role: selected_input(REPO / "experiments", pin["run_id"], reference=pin)
        for role, pin in previous.details["inputs"].items()
    }
    specs = [(sources["compute"], "classifier.bundle", "circuit")]
    target_dir = REPO / ".build/figures" / previous.details["experiment"]
    stage_inputs = {**sources, "figure_source": previous}
    with replacement(target_dir) as candidate:
        result_dir = candidate
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(
            previous.details["experiment"],
            "present",
            previous.details["execution"]["configuration"],
            stage_inputs,
            identity=str(target_dir),
        )
        (result_dir / ".scratch").mkdir()
        shutil.copytree(previous.export, result_dir, dirs_exist_ok=True)
        for source, prefix, stem in specs:
            bundle_path = (
                source.restore_bundle(
                    prefix, (result_dir / ".scratch") / (stem + ".bundle")
                )
                if source.details.get("scientific_artifacts", {}).get("native_paths")
                else source.unit(*prefix.split("/"))
            )
            save_circuit(lang.load_bundle(bundle_path), result_dir / (stem + ".svg"))
        trial_metadata["execution"]["snnlab_version"] = version("snnlab")
        previous.check_unchanged()
        shutil.rmtree(result_dir / ".scratch")
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        write_json_atomic(result_dir / "details.json", trial_metadata)
        write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
    return trial_metadata["run_id"]


def events(array, dt):
    steps, channels = np.nonzero(array)
    return [
        [float(step * dt), int(channel)]
        for step, channel in zip(steps, channels, strict=True)
    ]


def present(identity):
    source = selected_input(
        REPO / "experiments", identity, stage="analyse", experiment=SLUG
    )
    compute = selected_input(
        REPO / "experiments",
        source.details["inputs"]["compute"]["run_id"],
        stage="compute",
        experiment=SLUG,
    )
    if compute.reference != source.details["inputs"]["compute"]:
        raise ValueError("analysis input digest does not match compute evidence")
    numbers = load_json(source.file("numbers.json"))
    cfg = numbers["configuration"]
    replay = {
        "schema": "exp127.classifier/v2",
        "dt_ms": cfg["dt_ms"],
        "duration_ms": cfg["duration_ms"],
        "delay_ms": cfg["delay_ms"],
        "selected_epoch": numbers["selected_epoch"],
        "test_samples": cfg["test_samples"],
        "class_names": ["A", "B"],
        "weight_unit": "nA",
        "decision_min_spikes": cfg["decision_min_spikes"],
        "decision_min_lead": cfg["decision_min_lead"],
        "modes": {},
        "examples": [],
    }
    graph = load_json(compute.file("classifier.bundle/graph.json"))
    neuron = graph["populations"][0]["neuron"]
    replay["rest_mv"] = neuron["resting_mv"]
    replay["reset_mv"] = neuron["reset_mv"]
    replay["threshold_mv"] = neuron["threshold_mv"]
    with (
        np.load(compute.file("dataset.npz")) as dataset,
        np.load(compute.file("recording.npz")) as recording,
    ):
        for mode in ("before", "after"):
            replay["modes"][mode] = {
                "accuracy": numbers["test"][mode]["accuracy"],
                "weights": recording[f"{mode}_weights"].tolist(),
            }
        for index in numbers["example_indices"]:
            example = {
                "index": index,
                "label": int(dataset["test_labels"][index]),
                "rates_hz": dataset["test_rates"][index].tolist(),
                "inputs": events(dataset["test_spikes"][:, index], cfg["dt_ms"]),
                "modes": {},
            }
            for mode in ("before", "after"):
                metrics = numbers["test"][mode]
                example["modes"][mode] = {
                    "outputs": events(
                        recording[f"{mode}_output_spikes"][:, index], cfg["dt_ms"]
                    ),
                    "voltages_mv": recording[f"{mode}_output_voltage"][
                        :, index
                    ].tolist(),
                    "counts": metrics["counts"][index],
                    "prediction": metrics["predictions"][index],
                    "output_spikes": metrics["output_spikes"][index],
                    "latency_ms": metrics["latency_ms"][index],
                    "decision_class": metrics["decision_class"][index],
                }
            replay["examples"].append(example)
    teaching = {
        "schema": "exp127.training/v1",
        "dt_ms": cfg["dt_ms"],
        "duration_ms": cfg["duration_ms"],
        "rest_mv": replay["rest_mv"],
        "threshold_mv": replay["threshold_mv"],
        **numbers["training_trace"],
        "examples": [],
        "steps": [],
    }
    with (
        np.load(compute.file("training_trace.npz")) as trace,
        np.load(compute.file("dataset.npz")) as dataset,
    ):
        for index in trace["indices"]:
            teaching["examples"].append(
                {
                    "label": int(dataset["train_labels"][index]),
                    "rates_hz": dataset["train_rates"][index].tolist(),
                    "inputs": events(dataset["train_spikes"][:, index], cfg["dt_ms"]),
                }
            )
        start = teaching["window_start"]
        for step in range(start, start + teaching["window_length"]):
            teaching["steps"].append(
                {
                    "iteration": step + 1,
                    "loss": float(trace["losses"][step]),
                    "weights_before": trace["weights"][step].tolist(),
                    "weights_after": trace["weights"][step + 1].tolist(),
                    "gradients": trace["gradients"][step].tolist(),
                    "examples": [
                        {
                            "outputs": events(
                                trace["outputs"][step, :, example], cfg["dt_ms"]
                            ),
                            "voltages_mv": trace["voltages"][step, :, example].tolist(),
                        }
                        for example in range(2)
                    ],
                }
            )
    target_dir = REPO / ".build/figures" / SLUG
    stage_inputs = {"analyse": source, "compute": compute}
    with replacement(target_dir) as candidate:
        result_dir = candidate
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(
            SLUG, "present", cfg, stage_inputs, identity=str(target_dir)
        )
        (result_dir / ".scratch").mkdir()
        if compute.details.get("scientific_artifacts", {}).get("native_paths"):
            bundle_path = compute.restore_bundle(
                "classifier.bundle", (result_dir / ".scratch") / "classifier.bundle"
            )
        else:
            bundle_path = compute.unit("classifier.bundle")
        save_circuit(lang.load_bundle(bundle_path), result_dir / "circuit.svg")
        write_json_atomic(result_dir / "numbers.json", numbers)
        write_json_atomic(result_dir / "classifier.json", replay)
        write_json_atomic(result_dir / "training.json", teaching)
        shutil.rmtree(result_dir / ".scratch")
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        write_json_atomic(result_dir / "details.json", trial_metadata)
        write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
    print(trial_metadata["run_id"])
    return trial_metadata["run_id"]


if __name__ == "__main__":
    if any(arg.startswith("--redraw-from") for arg in sys.argv[1:]):
        parser = argparse.ArgumentParser(
            description="Refresh only the circuit diagrams of an explicit presentation."
        )
        parser.add_argument("--redraw-from", dest="presentation", required=True)
        parser.set_defaults(run_id=None)
        print(redraw_networks(**vars(parser.parse_args())), flush=True)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--source", required=True)
        present(parser.parse_args().source)
