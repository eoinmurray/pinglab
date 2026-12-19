"""Retain untrained-network native sparse rasters; never analyse or plot.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed stage.
"""

import argparse
import os
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    trial_summary,
)
from libraries.atomic import replacement, write_json_atomic

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import numpy as np
import torch
from snnlab.lang import duration_steps
from snnlab.sim import GraphExecutor, plan_graph, poisson_spikes

from experiments.exp054.code import recipe
from experiments.exp054.code.custom import evidence
from experiments.exp054.code.custom.network_artifacts import (
    model_execution,
    record_snapshot_policy,
)


def simulate_probe(cfg, item, destination, device):
    bundle = recipe.author_network(cfg, item)
    model = GraphExecutor(plan_graph(bundle.graph), seed=cfg["seed"])
    parameters = model.parameter_map()
    values = recipe.initial_parameters(cfg, item)
    if set(parameters) != set(values):
        raise ValueError("exp054 graph parameter roles differ from recipe")
    with torch.no_grad():
        for name, value in values.items():
            if parameters[name].shape != value.shape:
                raise ValueError(f"exp054 graph matrix shape mismatch: {name}")
            parameters[name].copy_(value)
    model.to(device).eval()
    steps = duration_steps(cfg["sim_ms"], cfg["dt_ms"])
    channels = cfg["n_e"] if item["private"] else cfg["shared_n_in"]
    drive = poisson_spikes(
        item["rate_hz"],
        (steps, 1, channels),
        cfg["dt_ms"],
        torch.Generator().manual_seed(cfg["encoder_seed"]),
        device=device,
    )
    started = perf_counter()
    with (
        model_execution(
            model,
            bundle,
            destination.parent / f"{item['id']}--simulation",
            seed=cfg["seed"],
            settings={"recipe": cfg, "job": item},
        ),
        torch.inference_mode(),
    ):
        # No continuation: each probe resets voltage, conductance, refractory
        # counters and delay history, including before the unrecorded burn-in.
        result = model(
            {"drive": drive}, diagnostics=False, recording=recipe.recording(cfg)
        )
    arrays = {
        "dt": np.float32(cfg["dt_ms"]),
        "T": np.int32(steps),
        "n_trials": np.int32(1),
        "n_e": np.int32(cfg["n_e"]),
        "n_i": np.int32(cfg["n_i"]),
        "recording_start_step": np.int32(duration_steps(cfg["burn_ms"], cfg["dt_ms"])),
    }
    for prefix, label in (("e", "E"), ("i", "I")):
        coordinates = result.recorded_signals[f"{label}.spikes"].cpu().numpy()
        for field, axis in (("t", 0), ("trial", 1), ("cell", 2)):
            arrays[f"{prefix}_{field}"] = coordinates[:, axis].astype(np.int32)
    np.savez_compressed(destination, **arrays)
    evidence.raster(destination, cfg)
    return {
        "job": item,
        "graph_digest": bundle.manifest["graph_digest"],
        "duration_seconds": perf_counter() - started,
    }


def compute():
    cfg = recipe.configuration(smoke=os.environ.get("PINGLAB_SMOKE") == "1")
    device = torch.device(
        os.environ.get("PINGLAB_DEVICE")
        or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    )
    target_dir = REPO / "experiments" / recipe.SLUG / "data/live"
    stage_inputs = {}
    with (
        replacement(target_dir) as candidate,
    ):
        result_dir = candidate / "compute"
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(recipe.SLUG, "compute", cfg, stage_inputs)
        run = SimpleNamespace(
            directory=result_dir,
            export=result_dir,
            scratch=result_dir / ".scratch",
            details=trial_metadata,
            run_id=trial_metadata["run_id"],
        )
        run.scratch.mkdir()
        run.details["execution"].update(
            environment={
                "PINGLAB_SMOKE": "1" if cfg["profile"] == "smoke" else "0",
                **(
                    {"PINGLAB_DEVICE": os.environ["PINGLAB_DEVICE"]}
                    if os.environ.get("PINGLAB_DEVICE")
                    else {}
                ),
            },
            executor=cfg["executor"],
            device=str(device),
            snnlab_version=version("snnlab"),
            torch_version=str(torch.__version__),
            trials=[],
        )
        for item in recipe.jobs(cfg):
            destination = run.export / f"probe--{item['id']}--rasters.npz"
            run.details["execution"]["trials"].append(
                simulate_probe(cfg, item, destination, device)
            )
        write_json_atomic(
            run.export / "recordings.json",
            {
                "schema": "exp054.recordings/v1",
                "recipe": cfg,
                "jobs": recipe.jobs(cfg),
            },
        )
        record_snapshot_policy(run)
        shutil.rmtree(run.scratch, ignore_errors=False)
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        write_json_atomic(result_dir / "details.json", run.details)
        write_json_atomic(result_dir / "run.json", trial_summary(run.details))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
    return run.run_id


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(compute())


if __name__ == "__main__":
    main()
