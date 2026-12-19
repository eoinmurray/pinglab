"""Execute a shared-input COBA probe with 50 ms burn-in in a new stage.

Run compute.py with optional --seed, --device, --measurement-ms. Native recording
retains all E/I spikes plus sampled voltages and projection conductances.
The bundle, start snapshot, common external spikes and execution metrics are saved;
no training, analysis or presentation is launched automatically.
"""

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]


import numpy as np
import torch
from snnlab.sim import (
    DenseArrayBinding,
    NPZRecordingSink,
    Performance,
    RecordingSpec,
    SignalRecording,
    SnapshotSpec,
    simulate,
)

from experiments.archive.exp145.code import dataset, recipe
from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    trial_summary,
)
from libraries.atomic import replacement, write_json_atomic


def recording_signals(cfg):
    signals = [SignalRecording(f"{p}.spikes") for p in ("E", "I")]
    for p in ("E", "I"):
        cells = tuple(
            np.linspace(
                0,
                cfg[f"n_{p.lower()}"] - 1,
                min(cfg["recording_cells"], cfg[f"n_{p.lower()}"]),
                dtype=int,
            ).tolist()
        )
        signals.append(SignalRecording(f"{p}.voltage", cells=cells))
        for source in ("E", "I", "X"):
            for quantity in ("conductance",):
                signals.append(
                    SignalRecording(f"{source}_to_{p}.{quantity}", cells=cells)
                )
    return tuple(signals)


def compute(args):
    cfg = recipe.configuration(
        seed=args.seed, device=args.device, measurement_ms=args.measurement_ms
    )
    torch.set_num_threads(cfg["torch_threads"])
    bundle = recipe.author_network(cfg)
    external = dataset.encode_drive(cfg)
    target_dir = REPO / "experiments/archive" / "exp145" / "data/live"
    stage_inputs = {}
    with replacement(target_dir) as candidate:
        result_dir = candidate / "compute"
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial("exp145", "compute", cfg, stage_inputs)
        trial_metadata["execution"]["snnlab_version"] = version("snnlab")
        trial_metadata["scientific_artifacts"] = dict(
            snapshot_stages={"simulation": ["start"]}
        )
        np.savez_compressed(
            result_dir / "external.npz", spikes=external.numpy().astype(bool)
        )
        bundle.write(result_dir / "simulation" / "network.bundle", visualise=False)
        bundle.visualise(result_dir / "circuit.svg", view="circuit")
        sink = NPZRecordingSink(result_dir / "recording")
        result = simulate(
            bundle=bundle,
            input_bindings=(DenseArrayBinding("X", external),),
            seed=cfg["seed"],
            device=cfg["device"],
            performance=Performance(**cfg["performance"]),
            diagnostics=False,
            recording=RecordingSpec(
                signals=recording_signals(cfg),
                sink=sink,
                sink_id=sink.identity,
                block_steps=cfg["recording_block_steps"],
            ),
            snapshot=SnapshotSpec(
                path=result_dir / "simulation" / "start", stage="start", parameters=True
            ),
            retain_outputs=False,
            retain_parameters=False,
            retain_final_state=False,
            retain_runtime_state=False,
        )
        result.write_metrics(result_dir / "metrics.json")
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        write_json_atomic(result_dir / "details.json", trial_metadata)
        write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
    return trial_metadata["run_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--measurement-ms", type=float, default=1000.0)
    parser.set_defaults(run_id=None)
    print(compute(parser.parse_args()))


if __name__ == "__main__":
    main()
