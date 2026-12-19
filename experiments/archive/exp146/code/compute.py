"""Execute the proposal's single-neuron protocol in a new stage.

Run compute.py from the repository root. Save the compiled bundle, circuit,
native simulation-start snapshot, float64 traces and native execution metrics.
Analysis and plotting are separate commands with explicit source run IDs.
"""

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]


import numpy as np
import torch

from experiments.archive.exp146.code import recipe
from experiments.archive.exp146.code.custom.execution import execute
from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    trial_summary,
)
from libraries.atomic import replacement, write_json_atomic


def compute(*, run_id=None):
    cfg = recipe.configuration()
    torch.set_num_threads(cfg["torch_threads"])
    bundle = recipe.author_network(cfg)
    drive = recipe.current_waveform(cfg)
    target_dir = REPO / "experiments/archive" / "exp146" / "data/live"
    stage_inputs = {}
    with replacement(target_dir) as candidate:
        result_dir = candidate / "compute"
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial("exp146", "compute", cfg, stage_inputs)
        trial_metadata["scientific_artifacts"] = dict(
            snapshot_stages={"simulation": ["start"]}
        )
        trial_metadata["execution"].update(
            snnlab_version=version("snnlab"), device=cfg["device"], dtype=cfg["dtype"]
        )
        bundle.write(result_dir / "simulation" / "network.bundle", visualise=False)
        bundle.visualise(result_dir / "circuit.svg", view="circuit")
        result, elapsed = execute(
            bundle, drive, cfg, snapshot_path=result_dir / "simulation" / "start"
        )
        arrays = {
            key: value[:, 0].copy()
            for key, value in result.numpy(batch=0).outputs.items()
        }
        steps = len(drive)
        arrays["time_ms"] = (np.arange(steps) + 1) * cfg["dt_ms"]
        arrays["input_time_ms"] = np.arange(steps) * cfg["dt_ms"]
        np.testing.assert_array_equal(arrays["current_na"], drive[:, 0, 0].numpy())
        np.savez_compressed(result_dir / "traces.npz", **arrays)
        result.write_metrics(result_dir / "metrics.json")
        write_json_atomic(
            result_dir / "timing.json",
            dict(
                execution_seconds=elapsed,
                scope="GraphExecutor call; excludes build, snapshot and export",
            ),
        )
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        write_json_atomic(result_dir / "details.json", trial_metadata)
        write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
    return trial_metadata["run_id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(run_id=None)
    compute(**vars(parser.parse_args()))
