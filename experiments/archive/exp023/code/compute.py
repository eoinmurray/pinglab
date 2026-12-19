"""Execute two raster trials and fourteen f–I trials through native graphs.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed stage.
"""

from __future__ import annotations

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]


import numpy as np
import torch
from snnlab.lang import duration_steps
from snnlab.sim import Performance, PoissonInputBinding, SnapshotSpec, simulate

from experiments.archive.exp023.code import recipe
from experiments.recordings import describe_trial, metadata_hashes, trial_summary
from libraries.atomic import replacement, write_json_atomic


def recording(result, cfg, point, *, traces):
    """Adapt named graph tensors to the retained measurement interface."""
    steps = duration_steps(point["t_ms"], point["dt_ms"])
    data = {"dt": point["dt_ms"], "T": steps, "n_e": cfg["n_e"], "n_i": cfg["n_i"]}
    if not traces:
        for population in ("e", "i"):
            values = result.outputs[f"spk_{population}_count"].detach().cpu().numpy()
            if (
                values.shape != (1, cfg[f"n_{population}"])
                or not np.isfinite(values).all()
                or not np.equal(values, np.floor(values)).all()
                or (values < 0).any()
                or (values > steps).any()
            ):
                raise ValueError("invalid graph spike-count reduction")
            data[f"spk_{population}_count"] = np.int64(values.sum())
        return data
    signals = {
        name: tensor.detach().cpu().numpy()[:, 0]
        for name, tensor in result.diagnostics.items()
    }
    for population in ("e", "i"):
        spikes = signals[f"spk_{population}"]
        if (
            spikes.shape != (steps, cfg[f"n_{population}"])
            or not np.isin(spikes, (0, 1)).all()
        ):
            raise ValueError("invalid graph population spikes")
        data[f"spk_{population}"] = spikes.astype(bool)
        index = int(spikes.sum(axis=0).argmax())
        data[f"{population}_trace_index"] = index
        for signal in ("v", "ge", "gi") if population == "e" else ("v", "ge"):
            values = signals[f"{signal}_{population}"]
            if (
                values.shape != spikes.shape
                or not np.isfinite(values).all()
                or (signal.startswith("g") and (values < 0).any())
            ):
                raise ValueError("invalid graph voltage/conductance recording")
            data[f"{signal}_{population}_selected"] = values[:, index]
    data["has_gi_e"] = np.bool_(signals["gi_e"].any())
    return data


def compute(*, run_id: str | None = None) -> str:
    smoke = os.environ.get("PINGLAB_SMOKE") == "1"
    cfg = recipe.configuration(smoke=smoke)
    target_dir = REPO / "experiments/archive" / recipe.SLUG / "data/live"
    stage_inputs = {}
    with replacement(target_dir) as candidate:
        result_dir = candidate / "compute"
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(recipe.SLUG, "compute", cfg, stage_inputs)
        trial_metadata["execution"].update(
            environment={"PINGLAB_SMOKE": "1" if smoke else "0"},
            executor="snnlab.sim.GraphExecutor",
            snnlab_version=version("snnlab"),
            trials=[],
        )
        trial_metadata["scientific_artifacts"] = {"snapshot_stages": {}}
        networks = {}
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for relative, cell, point, traces in recipe.trials(smoke=smoke):
                key = f"{cell}-network"
                if key not in networks:
                    bundle = recipe.author_network(cfg, point, traces=True)
                    directory = result_dir / key
                    bundle.write(directory, visualise=False)
                    if not networks:
                        bundle.visualise(result_dir / "circuit.svg", view="circuit")
                    (directory / "reports" / "summary.md").rename(
                        directory / "summary.md"
                    )
                    (directory / "reports").rmdir()
                    networks[key] = bundle
                bundle = networks[key]
                trial_metadata["scientific_artifacts"]["snapshot_stages"][
                    f"{relative}/simulation"
                ] = ["start"]
                started = perf_counter()
                with torch.inference_mode():
                    result = simulate(
                        bundle=bundle,
                        seed=point["seed"],
                        device="cpu",
                        diagnostics=traces,
                        input_bindings=(
                            PoissonInputBinding(
                                input_id="drive",
                                steps_count=duration_steps(
                                    point["t_ms"], point["dt_ms"]
                                ),
                                batch_size=1,
                                rates_hz=(point["input_rate_hz"],),
                                seed=point["seed"],
                            ),
                        ),
                        performance=Performance(**cfg["performance"]),
                        snapshot=SnapshotSpec(
                            result_dir / relative / "simulation" / "start",
                            stage="start",
                            parameters=True,
                        ),
                    )
                seconds = perf_counter() - started
                destination = result_dir / relative
                destination.mkdir(parents=True, exist_ok=True)
                filename = "recording.npz" if traces else "spikes.npz"
                np.savez_compressed(
                    destination / filename,
                    **recording(result, cfg, point, traces=traces),
                )
                weights = {
                    name: value.detach().cpu().numpy()
                    for name, value in result.parameters.items()
                }
                weights_path = result_dir / key / "weights.npz"
                if weights_path.exists():
                    with np.load(weights_path, allow_pickle=False) as retained:
                        if set(retained.files) != set(weights) or any(
                            not np.array_equal(retained[name], value)
                            for name, value in weights.items()
                        ):
                            raise ValueError(
                                "weights changed between raster and drive-response trials"
                            )
                else:
                    np.savez_compressed(weights_path, **weights)
                trial_metadata["execution"]["trials"].append(
                    {
                        "unit": relative,
                        "network_unit": key,
                        "graph_digest": bundle.manifest["graph_digest"],
                        "point": point,
                        "duration_seconds": seconds,
                        "metrics": result.metrics,
                    }
                )
                print(f"{relative}: {seconds:.2f} s", flush=True)
        finally:
            torch.set_num_threads(previous_threads)
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        write_json_atomic(result_dir / "details.json", trial_metadata)
        write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
    return trial_metadata["run_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(run_id=None)
    args = parser.parse_args()
    compute(run_id=args.run_id)


if __name__ == "__main__":
    main()
