"""Streams scientific adapter, based on exp082."""

from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
from experiments.exp180.code.custom.streams import evidence, recipe
from experiments.exp180.code.custom.streams.compute import (
    Inference,
    encode_stream,
    pick_digits,
)
from libraries.atomic import write_json_atomic


def _dense(raw, steps) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for prefix, key, width in (
        ("e", "spikes_e", 1024),
        ("i", "spikes_i", 256),
        ("out", "spikes_out", 10),
    ):
        keep = raw[prefix + "_trial"] == 0
        value = np.zeros((steps, width), dtype=np.int8)
        value[raw[prefix + "_t"][keep], raw[prefix + "_cell"][keep]] = 1
        arrays[key] = value
    return arrays


def _predictions(spikes_out, boundaries):
    return [
        int(spikes_out[start:stop].sum(axis=0).argmax())
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]


def write_showcase(bank, run, contract, *, inference_configuration=None):
    """Generate showcase recordings inside an existing compute execution."""
    conditions = recipe.SHOWCASE_CONDITIONS
    boundaries = np.cumsum(
        [0, *[int(round(duration / recipe.DT_MS)) for duration, _ in conditions]]
    ).tolist()
    configuration = evidence.showcase_configuration()
    worker = Inference(
        bank, run.directory, inference_configuration or recipe.configuration()
    )
    train = bank.unit(recipe.training_cell_name(recipe.SEEDS[0]))
    candidates, selected = [], {}
    for index in range(recipe.SHOWCASE_CANDIDATE_LIMIT):
        digit_seed = recipe.SHOWCASE_DIGIT_SEED_BASE + index
        encoding_seed = recipe.SHOWCASE_ENCODING_SEED_BASE + index
        pixels, labels = pick_digits(
            worker.images, worker.labels, len(conditions), digit_seed
        )
        spikes = encode_stream(
            pixels,
            conditions,
            torch.Generator().manual_seed(encoding_seed),
        )
        raw = worker.simulate(
            train,
            spikes,
            tuple(boundaries[:-1]),
            run.scratch / "simulations" / "candidates" / f"candidate-{index:03d}",
            "rasters",
        )
        arrays: dict[str, np.ndarray] = {
            "pixels": pixels,
            **_dense(raw, len(spikes)),
        }
        predictions = _predictions(arrays["spikes_out"], boundaries)
        correct = [int(a == b) for a, b in zip(labels, predictions, strict=True)]
        summary = {
            "candidate_index": index,
            "digit_seed": digit_seed,
            "encoding_seed": encoding_seed,
            "labels": labels.tolist(),
            "predictions": predictions,
            "correct": correct,
            "n_correct": sum(correct),
        }
        candidates.append(summary)
        print(f"Candidate {index}: {sum(correct)}/5", flush=True)
        # Candidate zero is the published example. Keep it even if its score changes.
        targets = {**recipe.SHOWCASE_TARGETS, "original": summary["n_correct"]}
        for name, target in targets.items():
            if name not in selected and summary["n_correct"] == target:
                folder = run.export / "streams" / name
                folder.mkdir(parents=True)
                np.savez_compressed(
                    folder / "recording.npz",
                    **arrays,
                )
                write_json_atomic(
                    folder / "stream.json",
                    {
                        "labels": summary["labels"],
                        "boundaries": boundaries,
                        "conditions": configuration["conditions"],
                    },
                )
                selected[name] = index
        if recipe.SHOWCASE_TARGETS.keys() <= selected.keys():
            break
    for name in recipe.SHOWCASE_TARGETS:
        selected.setdefault(name, None)
    saved = {
        "schema": configuration["schema"],
        "configuration": configuration,
        "training_contract": contract,
        "candidates": candidates,
        "selected": selected,
    }
    write_json_atomic(run.scratch / "dataset.json", worker.dataset)
    return saved
