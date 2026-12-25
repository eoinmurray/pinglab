"""Native SNNLab execution evidence for exp022.

Retain only the bundle, snapshot lifecycle and parameter readers used by this
experiment. SNNLab owns snapshot metadata and parameter serialization."""

from pathlib import Path

import torch
from snnlab import lang, sim


def save_bundle(bundle, directory, *, visualise=False):
    """Write and authenticate the complete authoring product, including assets."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"network bundle already exists: {directory}")
    bundle.write(directory, visualise=visualise)
    lang.load_bundle(directory)
    return directory


def parameter_file(bundle, parameters, destination, *, seed, device, performance):
    """Adapt the four active weights to the receiving graph's state dict."""
    built = sim.build(bundle=bundle, seed=seed, device=device, performance=performance)
    if set(built.model.parameter_map()) != set(parameters):
        raise ValueError("Unexpected native parameter membership")
    with torch.no_grad():
        for name, value in built.model.parameter_map().items():
            source = torch.as_tensor(parameters[name], device=value.device)
            if value.shape != source.shape or value.dtype != source.dtype:
                raise ValueError(f"Different shape or precision for {name}")
            value.copy_(source)
    torch.save(built.model.state_dict(), destination)


def save_selected_snapshot(bundle, result, directory):
    """Export the selected epoch without rerunning or mutating the final model."""
    selected = result.selected_checkpoint
    save_bundle(bundle, directory / "network.bundle")
    metadata = result.snapshots["end"].metadata
    execution = dict(
        metadata["execution"],
        completed_updates=selected.completed_updates,
        selected_epoch=selected.data_state["epoch"],
        role="best_validation",
    )
    sim.write_run_snapshot(
        directory / "end",
        sim.RunSnapshot(dict(metadata, execution=execution), selected.parameters),
    )


def _base_artifacts(root, filename):
    # Each TR-02 student records its own circuits and start/end snapshot policy.
    for path in root.rglob(filename):
        if not path.is_relative_to(root / "students"):
            yield path


def record_snapshot_policy(run):
    """Declare native retention before the stage completes."""
    import json

    policies = run.details.setdefault("scientific_artifacts", {}).setdefault(
        "snapshot_stages", {}
    )
    for path in _base_artifacts(run.export, "snapshot.json"):
        metadata = json.loads(path.read_text())
        if metadata.get("schema") != "snnlab.run-snapshot/v1":
            continue
        root = path.parent.parent.relative_to(run.export).as_posix()
        policies[root] = ["end"] if metadata["kind"] == "train" else ["start"]
    save_circuits(run)


def save_circuits(run):
    """Render once per topology from the saved compiled execution bundles."""
    import hashlib
    import json

    layouts = set()
    for path in sorted(_base_artifacts(run.export, "manifest.json")):
        metadata = json.loads(path.read_text())
        if metadata.get("schema") != "snnlang.bundle/v1":
            continue
        bundle = lang.load_bundle(path.parent)
        graph = bundle.graph
        topology = dict(
            inputs=[(row["id"], row["shape"]) for row in graph["inputs"]],
            populations=[
                (row["id"], row["size"], row["neuron"]["kind"])
                for row in graph["populations"]
            ],
            projections=[
                (
                    row["source"],
                    row["target"],
                    row["synapse"]["kind"],
                    row["connection"],
                )
                for row in graph["projections"]
            ],
        )
        identity = hashlib.sha256(
            json.dumps(topology, sort_keys=True).encode()
        ).hexdigest()[:12]
        if identity not in layouts:
            bundle.visualise(run.export / f"circuit-{identity}.svg", view="circuit")
            layouts.add(identity)
