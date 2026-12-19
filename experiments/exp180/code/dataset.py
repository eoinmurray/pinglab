"""Resolve pinned bank generations and the common held-out MNIST test subset."""

from pathlib import Path

import numpy as np
from pingstore.library import PingstoreError, source_run
from pingstore.live import fingerprint

from experiments.exp180.code import recipe

ROOT = Path(__file__).resolve().parents[3] / "experiments"


def sources():
    records = {}
    for experiment, pins in recipe.SOURCES.items():
        for identity in pins:
            source = source_run(
                ROOT, identity, experiment=experiment, stage=identity.rsplit("-", 1)[1]
            )
            if fingerprint(source.directory) != recipe.FINGERPRINTS[identity]:
                raise PingstoreError(f"Scientific source changed: {identity}")
            records[identity] = source
    return records


def test_indices(protocol):
    return np.random.RandomState(protocol["subset_seed"]).choice(
        10000, protocol["samples"], replace=False
    )


def test_frontier(evaluation, controls, records):
    from pingstore.library import load_json

    from experiments.exp180.code.custom.artificial import recipe as artificial
    from experiments.exp180.code.custom.artificial.analyse import native_history

    protocol = artificial.test_configuration()
    document = load_json(evaluation.file("test-results.json"))
    if document["protocol"] != protocol:
        raise PingstoreError("Test protocol mismatch")
    with np.load(evaluation.file("test-subset.npz"), allow_pickle=False) as subset:
        labels = subset["labels"]
        ids = subset["indices"]
        np.testing.assert_array_equal(ids, test_indices(protocol))
    results = []
    by_cell = {row["cell_name"]: row for row in controls}
    cases = {row["label"]: row for row in document["cases"]}
    if len(cases) != len(recipe.TRAINING) or len(controls) != 12:
        raise PingstoreError("Incomplete test frontier")
    for identity in recipe.TRAINING:
        training = records[identity]
        cfg = training.details["execution"]["configuration"]
        label = artificial.target_label(cfg["rate_target_hz"])
        case = cases[label]
        matched = {}
        for kind in ("coba", "ping"):
            row = by_cell[cfg[kind + "_cell"]]
            matched[kind] = dict(
                accuracy_pct=row["final_acc"],
                e_rate_hz=row["rate_e"],
                seed=row["seed"],
                samples=row["evaluation_samples"],
            )
        with np.load(evaluation.file(label, "dataset.npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids)
            np.testing.assert_array_equal(data["labels"], labels)
        with np.load(
            evaluation.file(label, "measurements.npz"), allow_pickle=False
        ) as data:
            scores, counts = data["scores"], data["e_counts"]
        if (
            scores.shape != (1000, 10)
            or counts.shape != (1000, cfg["n_e"])
            or not np.isfinite(scores).all()
            or not np.isfinite(counts).all()
            or (counts < 0).any()
        ):
            raise PingstoreError(f"Invalid test data for {label}")
        correct = int((scores.argmax(-1) == labels).sum())
        if (
            case["checkpoint_epoch"] != cfg["epochs"]
            or case["correct"] != correct
            or case["target_hz"] != cfg["rate_target_hz"]
        ):
            raise PingstoreError(f"Test checkpoint or score mismatch: {label}")
        rate = float(counts.mean() / (cfg["duration_ms"] / 1000))
        np.testing.assert_allclose(rate, case["e_rate_hz"], rtol=1e-6)
        results.append(
            dict(
                target_hz=cfg["rate_target_hz"],
                test=dict(accuracy_pct=100 * correct / len(ids), e_rate_hz=rate),
                controls=matched,
            )
        )
    history = native_history(
        load_json(records[recipe.TRAINING[0]].file("native-metrics.json"))
    )
    return dict(
        test_protocol=protocol,
        test_frontier=results,
        history=history,
        execution_backend="snnlab.sim.train",
    )
