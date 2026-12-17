"""Compute deterministic exp082 showcase candidates without rerunning the grid.

The owning experiment calls these local definitions from its explicit stages.
Inputs and outputs retain that stage’s validated scientific contract; importing
this module does not start computation or select a scientific run.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]
from experiments.exp082.code import recipe
from experiments.exp082.code.compute import Inference, encode_stream, pick_digits
from experiments.exp082.code.custom import evidence, inputs
from pingstore.library import PingstoreError, write_json_atomic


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
    train = bank.export / recipe.training_cell_name(recipe.SEEDS[0])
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
            run.scratch / "candidates" / f"candidate-{index:03d}",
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
        for name, target in recipe.SHOWCASE_TARGETS.items():
            if name not in selected and summary["n_correct"] == target:
                folder = run.export / "streams" / name
                folder.mkdir(parents=True)
                np.savez_compressed(
                    folder / "recording.npz",
                    **arrays,  # ty: ignore[invalid-argument-type]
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
        if set(selected) == set(recipe.SHOWCASE_TARGETS):
            break
    if set(selected) != set(recipe.SHOWCASE_TARGETS):
        raise RuntimeError("showcase candidate limit did not satisfy both targets")
    saved = {
        "schema": configuration["schema"],
        "configuration": configuration,
        "training_contract": contract,
        "candidates": candidates,
        "selected": selected,
    }
    write_json_atomic(run.scratch / "dataset.json", worker.dataset)
    return saved


def compute(identity, *, run_id=None):
    """Explicit standalone showcase generation for older split workflows."""
    bank = inputs.source(REPO, identity, "compute", experiment="exp022")
    contract = evidence.training_contract(bank.export)
    with inputs.execution(
        REPO,
        "compute",
        sources={"bank": bank},
        run_id=run_id,
        configuration=evidence.showcase_configuration(),
        operation="showcase-selection",
    ) as run:
        saved = write_showcase(bank, run, contract)
        write_json_atomic(run.export / "evidence.json", saved)
        evidence.validate_showcase(run.export)
    return run.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="explicit exp022 bank run")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    try:
        print(compute(args.source, run_id=args.run_id))
    except (PingstoreError, OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"exp082 illustrate: {exc}\n")


if __name__ == "__main__":
    main()
