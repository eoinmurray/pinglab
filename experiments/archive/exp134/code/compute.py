"""Generate paired recordings for frozen-network membrane interventions.

Run compute.py --source TRAINING_RUN, optionally
setting --images-per-digit, --batch-images. Inputs are a validated
training run and the official MNIST test split; the recipe resolves all scientific settings before execution.

A custom batched loop reuses encodings and frozen weights across conditions.
The run retains recordings, one circuit diagram, bundles and native start
snapshots. Analysis and presentation are independently invoked stages."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import numpy as np
import torch
from snnlab.sim import Performance, build, encode_images_poisson

from experiments.archive.exp134.code import recipe
from experiments.archive.exp134.code.custom.snapshots import snapshot_start
from experiments.recordings import (
    describe_trial,
    file_sha256,
    metadata_hashes,
    selected_input,
    trial_summary,
)
from libraries.atomic import load_json, replacement, write_json_atomic


def training_input(source, cfg):
    unit = source.unit(cfg["checkpoint_unit"])
    record = (
        load_json(unit / "metrics.json")
        .get("checkpoints", {})
        .get(cfg["checkpoint_role"])
    )
    filename = cfg["checkpoint_file"]
    if not isinstance(record, dict) or record.get("filename") != filename:
        raise ValueError(
            f"Checkpoint role {cfg['checkpoint_role']!r} does not name {filename!r}"
        )
    if Path(filename).name != filename:
        raise ValueError("Checkpoint filename must be a single path component")
    checkpoint = unit / filename
    if (
        record.get("sha256") != cfg["checkpoint_sha256"]
        or file_sha256(checkpoint) != cfg["checkpoint_sha256"]
    ):
        raise ValueError(f"Checkpoint identity mismatch: {checkpoint}")
    config = json.loads((unit / "config.json").read_text())
    for key, value in cfg["checkpoint_contract"].items():
        if config.get(key) != value:
            raise ValueError(f"unsupported checkpoint setting: {key}")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if weights["W_ee.1"].count_nonzero() or weights["W_ii.1"].count_nonzero():
        raise ValueError("same-population recurrence must be absent")
    return weights, checkpoint


def image_bank():
    """Reconstruct the archived balanced pool from the official test split."""
    from torchvision.datasets import MNIST

    dataset = MNIST(
        os.environ.get("PINGLAB_DATASET_CACHE", "/tmp/mnist"),
        train=False,
        download=False,
    )
    rng = np.random.default_rng(123)
    labels = dataset.targets.numpy()
    indices = sorted(
        int(i)
        for digit in range(10)
        for i in rng.choice(np.flatnonzero(labels == digit), 50, replace=False)
    )
    digest = hashlib.sha256()
    images = {}
    for index in indices:
        pixels = dataset.data[index].numpy()
        label = int(labels[index])
        digest.update(index.to_bytes(4, "little") + bytes([label]) + pixels.tobytes())
        images[index] = (pixels.astype(np.float32) / 255, label)
    if (
        digest.hexdigest()
        != "111948bb3949e11281b9a37ce546fb4479d7d14aaf82950d7cd9592f527918de"
    ):
        raise ValueError("MNIST test images differ from the original 500-image pool")
    return images


def encode(pixels, index, cfg):
    pixels = torch.from_numpy(pixels).reshape(1, cfg["n_input"]).float()
    return torch.cat(
        [
            encode_images_poisson(
                pixels,
                round(cfg["duration_ms"] / cfg["dt_ms"]),
                cfg["dt_ms"],
                cfg["input_rate_hz"],
                generator=torch.Generator().manual_seed(1000 * index + seed),
            )
            for seed in cfg["seeds"]
        ],
        dim=1,
    )


def frozen_model(condition, weights, cfg):
    bundle = recipe.author_network(condition, cfg)
    built = build(
        bundle=bundle,
        device=cfg["device"],
        seed=cfg["model_seed"],
        performance=Performance(**cfg["performance"]),
    )
    model = built.model
    with torch.inference_mode():
        for name, target in model.parameter_map().items():
            value = weights[cfg["parameter_mapping"][name]]
            if (
                value.shape != target.shape
                or not torch.isfinite(value).all()
                or (value < 0).any()
            ):
                raise ValueError("checkpoint shape or polarity mismatch")
            target.copy_(value)
    return bundle, model, built.metrics["performance"]


def check_weights(model, weights, cfg):
    if any(
        not torch.equal(value, weights[cfg["parameter_mapping"][name]])
        for name, value in model.parameter_map().items()
    ):
        raise ValueError("frozen weights changed")


def compute(identity, *, run_id=None, images_per_digit=None, batch_images=None):
    cfg = recipe.configuration(
        images_per_digit=images_per_digit, batch_images=batch_images
    )
    bank = selected_input(
        REPO / "experiments", identity, stage="compute", experiment="exp022"
    )
    weights, checkpoint = training_input(bank, cfg)
    images = image_bank()
    cfg = recipe.configuration(
        images, images_per_digit=images_per_digit, batch_images=batch_images
    )
    torch.set_num_threads(cfg["torch_threads"])
    target_dir = REPO / "experiments/archive" / recipe.SLUG / "data/live"
    stage_inputs = {"trained_network": bank}
    with replacement(target_dir) as candidate:
        result_dir = candidate / "compute"
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(recipe.SLUG, "compute", cfg, stage_inputs)
        trial_metadata["execution"]["software"] = dict(
            snnlab=version("snnlab"), torch=torch.__version__
        )
        encoded = {}
        hashes = {}
        for index in cfg["image_indices"]:
            pixels, _ = images[index]
            spikes = encode(pixels, index, cfg)
            encoded[index] = spikes.numpy().astype(bool)
            hashes[str(index)] = {
                str(seed): hashlib.sha256(spikes[:, b].numpy().tobytes()).hexdigest()
                for b, seed in enumerate(cfg["seeds"])
            }
            # Encodings are generated once, then reused for every intervention.
            unit = result_dir / f"image{index:05d}"
            unit.mkdir()
        trial_metadata["scientific_artifacts"] = {
            "snapshot_stages": {
                f"{condition['condition_id']}-execution": ["start"]
                for condition in cfg["conditions"]
            }
        }
        performance = {}
        for condition_number, condition in enumerate(cfg["conditions"], start=1):
            name = condition["condition_id"]
            bundle, model, performance[name] = frozen_model(condition, weights, cfg)
            bundle.write(result_dir / f"{name}.bundle", visualise=False)
            # Parameter sweeps share one circuit topology.
            if name == "baseline":
                bundle.visualise(result_dir / "network.svg", view="circuit")
            snapshot_start(model, bundle, result_dir / f"{name}-execution", cfg)
            with torch.inference_mode():
                for start in range(0, len(cfg["image_indices"]), cfg["batch_images"]):
                    indices = cfg["image_indices"][start : start + cfg["batch_images"]]
                    batch = torch.from_numpy(
                        np.concatenate([encoded[i] for i in indices], axis=1)
                    ).float()
                    # A fresh call resets all dynamic state; batch lanes are independent.
                    result = model({"image": batch}, diagnostics=True)
                    signals = {
                        key: result.diagnostics[key].cpu().numpy().astype(bool)
                        for key in cfg["recording_signals"]
                    }
                    for j, index in enumerate(indices):
                        selection = slice(
                            j * len(cfg["seeds"]), (j + 1) * len(cfg["seeds"])
                        )
                        np.savez_compressed(
                            result_dir / f"image{index:05d}" / f"{name}--spikes.npz",
                            **{
                                key: value[:, selection]
                                for key, value in signals.items()
                            },
                            dt_ms=cfg["dt_ms"],
                            image_index=index,
                            seeds=cfg["seeds"],
                        )
                    del result, signals, batch
                check_weights(model, weights, cfg)
            print(
                f"{name}: complete ({condition_number}/{len(cfg['conditions'])} conditions)",
                flush=True,
            )
            del model, bundle
        if file_sha256(checkpoint) != cfg["checkpoint_sha256"]:
            raise ValueError("checkpoint changed")
        trial_metadata["execution"].update(
            encoding_sha256=hashes,
            performance=performance,
            observations=dict(
                presentations=cfg["presentations"],
                weights_frozen=True,
                paired_across_both_sweeps=True,
            ),
        )
        result = trial_metadata["run_id"]
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        write_json_atomic(result_dir / "details.json", trial_metadata)
        write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.set_defaults(run_id=None)
    parser.add_argument("--images-per-digit", type=int)
    parser.add_argument("--batch-images", type=int)
    args = parser.parse_args()
    compute(
        args.source,
        run_id=args.run_id,
        images_per_digit=args.images_per_digit,
        batch_images=args.batch_images,
    )
