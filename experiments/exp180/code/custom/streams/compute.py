"""Streams scientific adapter, based on exp082."""

from pathlib import Path

from experiments.exp180.code.custom.inference import bind_model, checkpoint_tensors

REPO = Path(__file__).resolve().parents[5]

import hashlib
import os

import numpy as np
import torch
from libraries import scientific_precision as precision
from snnlab.sim import (
    BoundarySchedule,
    DecisionSegments,
    RecordingSpec,
    ResetVoltage,
    SignalRecording,
    resolve_device,
)

from experiments.exp180.code.custom.checkpoints import (
    resolve_checkpoint,
)
from experiments.exp180.code.custom.snapshots import model_execution
from experiments.exp180.code.custom.streams import evidence, inputs, recipe
from experiments.exp180.code.custom.streams.datasets import load_mnist_split
from experiments.exp180.code.custom.streams.recipe import DT_MS, N_CLASSES, N_INPUT
from experiments.recordings import file_sha256
from libraries.atomic import load_json, write_json_atomic


def _run_jobs(bank, directory, jobs, contract):
    cfg = recipe.environment_configuration()
    worker = Inference(bank, directory, cfg)
    for job in jobs:
        if (directory / "export" / job["path"]).exists() or (
            directory / ".scratch/simulations" / job["path"]
        ).exists():
            raise ValueError(
                "incomplete job exists; explicit recovery or a fresh run required"
            )
        worker.condition(job)
        write_json_atomic(
            directory / ".scratch/simulations" / job["path"] / "dataset.json",
            worker.dataset,
        )
        retained = evidence.counts(
            directory / "export" / job["path"] / "counts.npz", cfg
        )
        if not (retained["labels"] == worker.image_stream_labels).all():
            raise ValueError("condition labels differ from shared image bank")


def compute(identity, *, run_id=None):
    bank = inputs.source(REPO, identity, "compute", experiment="exp022")
    contract = evidence.training_contract(bank)
    cfg = recipe.environment_configuration()
    with inputs.execution(
        REPO, "compute", sources={"bank": bank}, run_id=run_id, configuration=cfg
    ) as run:
        environment = {
            "PINGLAB_SMOKE": "1" if cfg["profile"] == "smoke" else "0",
            **{
                k: os.environ[k]
                for k in (
                    "PINGLAB_EXP082_STREAMS_PER_CELL",
                    "PINGLAB_EXP082_DIGITS_PER_STREAM",
                    "PINGLAB_EXP082_STREAM_BATCH_SIZE",
                )
                if k in os.environ
            },
        }
        run.details["execution"]["environment"] = environment
        _run_jobs(bank, run.directory, recipe.jobs(cfg), contract)
        worker = Inference(bank, run.directory, cfg)
        for job in recipe.jobs(cfg):
            if (
                load_json(run.scratch / "simulations" / job["path"] / "dataset.json")
                != worker.dataset
            ):
                raise ValueError("inference workers used different dataset bytes")
        for name in ("matched", "variable"):
            worker.stream(name)
        write_json_atomic(run.scratch / "dataset.json", worker.dataset)
        from experiments.exp180.code.custom.streams import illustrate

        showcase = illustrate.write_showcase(
            bank, run, contract, inference_configuration=cfg
        )
        run.details["showcase_configuration"] = showcase["configuration"]
        write_json_atomic(
            run.export / "evidence.json",
            {
                "schema": "exp082.compute/v3",
                "recipe": cfg,
                "training_contract": contract,
                "jobs": recipe.jobs(cfg),
                "image_stream_bank": worker.image_stream_bank,
                "showcase": showcase,
            },
        )
        evidence.validate_compute(run.export, cfg)
        evidence.validate_showcase(run.export)
    return run.run_id


def encode_segment(
    pixels: np.ndarray,
    duration_ms: float,
    rate_hz: float,
    generator: torch.Generator,
) -> torch.Tensor:
    steps = int(round(duration_ms / DT_MS))
    images = torch.as_tensor(pixels, dtype=torch.float32).reshape(-1, N_INPUT)
    probability = images * rate_hz * DT_MS / 1000.0
    return (
        torch.rand(steps, len(images), N_INPUT, generator=generator)
        < probability.unsqueeze(0)
    ).to(torch.float32)


def encode_stream(
    pixels: np.ndarray,
    conditions: tuple[tuple[float, float], ...],
    generator: torch.Generator,
) -> torch.Tensor:
    if len(pixels) != len(conditions):
        raise ValueError("one (duration, rate) condition is required per digit")
    return torch.cat(
        [
            encode_segment(pixels[i : i + 1], duration, rate, generator)
            for i, (duration, rate) in enumerate(conditions)
        ],
        dim=0,
    )


def pick_digits(
    x_test: np.ndarray, y_test: np.ndarray, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = rng.permutation(N_CLASSES)[:n]
    indices = [int(rng.choice(np.flatnonzero(y_test == label))) for label in classes]
    return x_test[indices], y_test[indices]


def shared_image_stream_indices(n_images: int, cfg: dict) -> np.ndarray:
    """Select one image-stream bank shared by every quantitative condition."""
    if n_images < cfg["digits_per_stream"]:
        raise ValueError("image bank is smaller than one exp082 stream")
    rng = np.random.default_rng(cfg["image_sampling_seed"])
    return np.stack(
        [
            rng.choice(n_images, cfg["digits_per_stream"], replace=False)
            for _ in range(cfg["streams_per_cell"])
        ]
    )


def array_record(array):
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
    }


class Inference:
    def __init__(self, bank, directory, cfg):
        self.bank, self.directory, self.cfg = bank, directory, cfg
        _, self.images, _, self.labels = load_mnist_split(max_samples=7000)
        self.image_stream_indices = shared_image_stream_indices(len(self.labels), cfg)
        self.image_stream_labels = self.labels[self.image_stream_indices]
        self.dataset = {
            "partition": "official_mnist_test",
            "images": array_record(self.images),
            "labels": array_record(self.labels),
        }
        self.image_stream_bank = {
            "policy": cfg["image_stream_policy"],
            "sampling_seed": cfg["image_sampling_seed"],
            "indices": self.image_stream_indices.tolist(),
            "labels": self.image_stream_labels.tolist(),
            "dataset": self.dataset,
        }

    def simulate(self, train, spikes, resets, attachments, output_kind):
        attachments.mkdir(parents=True)
        training = load_json(train / "config.json")
        checkpoint = resolve_checkpoint(train, recipe.CHECKPOINT_ROLE)
        state = checkpoint_tensors(checkpoint["path"], training)
        bundle = recipe.author_network(training)
        device = resolve_device(os.environ.get("PINGLAB_DEVICE", "auto"))
        model = bind_model(bundle, training, state, device=device)
        schedule = BoundarySchedule(tuple(map(int, resets)))
        segments = DecisionSegments(
            schedule,
            len(spikes),
            population_totals=("E", "I"),
            output_spike_counts=("readout",),
        )
        recording = (
            RecordingSpec(
                tuple(
                    SignalRecording(f"{label}.spikes", kind="spike_events")
                    for label in ("E", "I", "readout")
                )
            )
            if output_kind == "rasters"
            else None
        )
        with (
            model_execution(
                model,
                bundle,
                self.directory
                / "export"
                / attachments.relative_to(self.directory / ".scratch/simulations")
                / "inference",
                kind="infer",
                seed=training["seed"],
                settings={
                    "recipe": self.cfg,
                    "reset_steps": list(map(int, resets)),
                    "recording": output_kind,
                    "input_array": array_record(spikes.cpu().numpy()),
                },
            ),
            torch.inference_mode(),
        ):
            result = precision.forward(
                model,
                {"drive": spikes.to(device)},
                diagnostics=False,
                recording=recording,
                resets=(ResetVoltage("readout", schedule),),
                decisions=segments,
            )
        starts, stops = list(resets), [*list(resets)[1:], len(spikes)]
        raw = {
            "dt": np.float32(DT_MS),
            "T": np.int32(len(spikes)),
            "n_trials": np.int32(spikes.shape[1]),
            "n_e": np.int32(training["n_hidden"]),
            "n_i": np.int32(training["n_inh"]),
        }
        if output_kind == "spike_summary":
            raw.update(
                segment_starts=np.array(starts, dtype=np.int64),
                segment_stops=np.array(stops, dtype=np.int64),
                e_counts=np.zeros((spikes.shape[1], len(resets)), dtype=np.int64),
                i_counts=np.zeros((spikes.shape[1], len(resets)), dtype=np.int64),
                out_counts=np.zeros(
                    (spikes.shape[1], len(resets), N_CLASSES), dtype=np.int64
                ),
            )
            seen = set()
            for row in result.decisions:
                index = starts.index(row["start_step"])
                batch = row["batch"]
                if row["end_step"] != stops[index] or (batch, index) in seen:
                    raise ValueError(
                        "decision coverage differs from requested boundaries"
                    )
                seen.add((batch, index))
                raw["e_counts"][batch, index] = row["population_totals"]["E"]
                raw["i_counts"][batch, index] = row["population_totals"]["I"]
                raw["out_counts"][batch, index] = row["output_spike_counts"]["readout"]
            if len(seen) != spikes.shape[1] * len(resets):
                raise ValueError("missing decision segment")
        else:
            for prefix, label in (("e", "E"), ("i", "I"), ("out", "readout")):
                coordinates = result.recorded_signals[f"{label}.spikes"].cpu().numpy()
                for field, axis in (("t", 0), ("trial", 1), ("cell", 2)):
                    raw[f"{prefix}_{field}"] = coordinates[:, axis].astype(np.int32)
        write_json_atomic(
            attachments / "request.json",
            {
                "recipe": self.cfg,
                "training": training,
                "checkpoint": {k: v for k, v in checkpoint.items() if k != "path"},
                "input_array": array_record(spikes.cpu().numpy()),
                "readout_reset_steps": list(map(int, resets)),
                "reset_policy": "readout voltage only; preserve output synapse, hidden state and delays",
                "recording": output_kind,
                "dataset": self.dataset,
                "graph_digest": bundle.manifest["graph_digest"],
                "device": device,
            },
        )
        if file_sha256(checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError("checkpoint changed during streaming inference")
        return raw

    def condition(self, job):
        cfg = self.cfg
        conditions = tuple(
            (job["duration_ms"], job["rate_hz"])
            for _ in range(cfg["digits_per_stream"])
        )
        resets = tuple(
            i * int(round(job["duration_ms"] / DT_MS))
            for i in range(cfg["digits_per_stream"])
        )
        values = {k: [] for k in ("out_counts", "e_counts", "i_counts", "labels")}
        pixels, labels = [], []
        for index in range(cfg["streams_per_cell"]):
            ids = self.image_stream_indices[index]
            pixels.append(
                encode_stream(
                    self.images[ids],
                    conditions,
                    torch.Generator().manual_seed(recipe.encoding_seed(job, index)),
                )
            )
            labels.append(self.labels[ids])
            if (
                len(pixels) == cfg["stream_batch_size"]
                or index == cfg["streams_per_cell"] - 1
            ):
                raw = self.simulate(
                    self.bank.unit(job["cell_name"]),
                    torch.cat(pixels, dim=1),
                    resets,
                    self.directory
                    / ".scratch/simulations"
                    / job["path"]
                    / f"batch-{index + 1 - len(pixels):03d}",
                    "spike_summary",
                )
                for k in ("out_counts", "e_counts", "i_counts"):
                    values[k].append(np.asarray(raw[k], dtype=np.int64))
                values["labels"].append(np.stack(labels))
                pixels, labels = [], []
        output = self.directory / "export" / job["path"]
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output / "counts.npz", **{k: np.concatenate(v) for k, v in values.items()}
        )

    def stream(self, name):
        conditions = (
            tuple((200.0, 5.0) for _ in range(5))
            if name == "matched"
            else recipe.VARIABLE_STREAM
        )
        seed = 82 if name == "matched" else 83
        pixels, labels = pick_digits(self.images, self.labels, len(conditions), seed)
        spikes = encode_stream(
            pixels, conditions, torch.Generator().manual_seed(seed + 1)
        )
        boundaries = np.cumsum(
            [0, *[int(round(d / DT_MS)) for d, _ in conditions]]
        ).tolist()
        train = self.bank.unit(recipe.training_cell_name(recipe.SEEDS[0]))
        raw = self.simulate(
            train,
            spikes,
            tuple(boundaries[:-1]),
            self.directory / ".scratch/simulations/streams" / name,
            "rasters",
        )
        arrays: dict = {"pixels": pixels}
        for prefix, key, width in (
            ("e", "spikes_e", 1024),
            ("i", "spikes_i", 256),
            ("out", "spikes_out", 10),
        ):
            keep = raw[prefix + "_trial"] == 0
            dense = np.zeros((len(spikes), width), dtype=np.int8)
            dense[raw[prefix + "_t"][keep], raw[prefix + "_cell"][keep]] = 1
            arrays[key] = dense
        output = self.directory / "export/streams" / name
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "recording.npz", **arrays)
        write_json_atomic(
            output / "stream.json",
            {
                "labels": labels.tolist(),
                "boundaries": boundaries,
                "conditions": [list(c) for c in conditions],
            },
        )
