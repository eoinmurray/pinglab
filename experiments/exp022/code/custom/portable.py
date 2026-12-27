"""Portable exp022 evidence. All writes operate on an unpublished candidate."""

import shutil
from pathlib import Path

import numpy as np

from experiments.exp022.code import recipe
from experiments.recordings import file_sha256
from libraries.atomic import load_json, write_json_atomic
from libraries.portable_snapshots import array_record, reference_snapshot
from libraries.rerun_evidence import selected_checkpoint, tree_digest

SUMMARY = "calibration-summary.npz"
SAMPLE = "audit-sample.npz"
RETENTION = "exp022.calibration/v1"
SAMPLED = {"features", "poisson_rate_hz", "amplitude", "target_mean", "target_sd"}
FULL = {
    "ids",
    "labels",
    "source_train",
    "source_validation",
    "teacher_i_spike_count",
    "teacher_i_rate_hz",
    "max_relative_sd_error",
}


def sample_indices(labels, train):
    """Preserve split order, including the original first replay batch and zero."""
    rows = [np.flatnonzero(labels[:train] == digit)[:5] for digit in range(10)]
    zeros = np.flatnonzero(labels[train:] == 0)
    if (
        any(len(part) != 5 for part in rows)
        or not len(zeros)
        or len(labels) - train < 20
    ):
        raise ValueError("Insufficient digit coverage for calibration audit")
    validation = list(dict.fromkeys([*range(16), int(zeros[0]), *range(16, 20)]))[:20]
    return np.concatenate((np.sort(np.concatenate(rows)), train + np.sort(validation)))


def retain_calibration(root, data, cal, cfg):
    """Validate all rows, then record full-array hashes and an exact stratified sample."""
    from experiments.exp022.code.custom.artificial_analyse import (
        rate_summary,
        validate_native_arrays,
    )
    from experiments.exp022.code.custom.artificial_compute import relative_moment_error

    if (
        cfg["inhibition_method"] != recipe.ARTIFICIAL_POISSON_METHOD
        or cfg["replay_batch_size"] != 16
        or (cfg["train_images"], cfg["validation_images"])
        != recipe.student_split(cfg.get("training_run_id", "TR-02"))
    ):
        raise ValueError("Unexpected portable student calibration protocol")
    count = cfg["train_images"] + cfg["validation_images"]
    labels = data["labels"]
    if (
        data["features"].shape != (count, cfg["n_input"])
        or labels.shape != (count,)
        or not np.isin(labels, range(10)).all()
        or not np.array_equal(
            data["ids"],
            np.concatenate((data["source_train"], data["source_validation"])),
        )
    ):
        raise ValueError("Invalid training features, labels or split order")
    errors = validate_native_arrays(data, cal, cfg)
    arrays = {**data, **cal}
    if set(arrays) != FULL | SAMPLED | {"expected_mean", "expected_sd"}:
        raise ValueError("Unknown calibration arrays, review retention policy")
    indices = sample_indices(data["labels"], cfg["train_images"])
    summary = {k: arrays[k] for k in sorted(FULL)}
    summary["max_relative_mean_error"] = relative_moment_error(
        cal["expected_mean"], cal["target_mean"]
    ).max(axis=1)
    np.testing.assert_array_equal(
        summary["max_relative_sd_error"],
        relative_moment_error(cal["expected_sd"], cal["target_sd"]).max(axis=1),
    )
    sample = {k: arrays[k][indices] for k in sorted(SAMPLED | {"ids", "labels"})}
    np.savez_compressed(root / SUMMARY, **summary)
    np.savez_compressed(root / SAMPLE, indices=indices, **sample)
    write_json_atomic(
        root / "retention.json",
        dict(
            schema=RETENTION,
            full_validation=dict(
                images=len(data["ids"]),
                max_mean_error=errors[0],
                max_sd_error=errors[1],
            ),
            generator={
                key: cfg[key]
                for key in (
                    "inhibition_method",
                    "inhibition_prehistory_steps",
                    "encoding_method",
                    "dt_ms",
                    "tau_gaba_ms",
                    "steps",
                    "training_seed",
                    "validation_seed",
                    "sensory_seed",
                    "calibration_seed",
                    "input_rate_hz",
                    "calibration_std_tolerance",
                )
            },
            poisson_rate_summary=rate_summary(data["poisson_rate_hz"], cfg),
            sample=dict(
                training=50,
                validation=20,
                selection="first five per digit, first 16 validation and first zero, fill in split order",
            ),
            arrays={
                key: dict(
                    **array_record(value),
                    retained=(
                        "full"
                        if key in FULL
                        else "sample"
                        if key in SAMPLED
                        else "hash_only"
                    ),
                )
                for key, value in arrays.items()
            },
            files={name: file_sha256(root / name) for name in (SUMMARY, SAMPLE)},
        ),
    )
    validate_audit(root, cfg)


def validate_audit(root, cfg):
    """Validate retained rows only. Full-run errors come from the writer."""
    from experiments.exp022.code.custom.artificial_analyse import (
        validate_teacher_activity,
    )
    from experiments.exp022.code.custom.artificial_compute import (
        check_parent_split,
        poisson_expected_moments,
        validate_poisson_parameters,
    )

    record = load_json(root / "retention.json")
    if (
        record["schema"] != RETENTION
        or record["files"]
        != {name: file_sha256(root / name) for name in (SUMMARY, SAMPLE)}
        or any(cfg[k] != v for k, v in record["generator"].items())
    ):
        raise ValueError("Calibration audit files or settings changed")
    with np.load(root / SUMMARY) as summary, np.load(root / SAMPLE) as sample:
        nt = cfg["train_images"]
        ids = summary["ids"]
        if len(ids) != nt + cfg["validation_images"] or len(np.unique(ids)) != len(ids):
            raise ValueError("Incomplete ordered calibration identities")
        if cfg.get("training_run_id") == "TR-01":
            if (
                record["full_validation"]["images"] != recipe.CANONICAL_MAX_SAMPLES
                or not np.array_equal(
                    np.sort(ids), np.arange(recipe.CANONICAL_MAX_SAMPLES)
                )
                or not np.array_equal(ids[:nt], summary["source_train"])
                or not np.array_equal(ids[nt:], summary["source_validation"])
            ):
                raise ValueError("Missing or reordered full-MNIST calibration rows")
            check_parent_split(cfg, ids[:nt], ids[nt:])
        for key in FULL:
            if (
                dict(**array_record(summary[key]), retained="full")
                != record["arrays"][key]
            ):
                raise ValueError(f"Calibration summary changed for {key}")
        validate_teacher_activity(summary, cfg)
        indices = sample_indices(summary["labels"], nt)
        np.testing.assert_array_equal(indices, sample["indices"])
        for key in ("ids", "labels"):
            np.testing.assert_array_equal(summary[key][indices], sample[key])
        for key in SAMPLED:
            spec = record["arrays"][key]
            if sample[key].dtype.str != spec["dtype"] or sample[key].shape != (
                len(indices),
                *spec["shape"][1:],
            ):
                raise ValueError(f"Calibration sample changed for {key}")
        rates, amplitudes = sample["poisson_rate_hz"], sample["amplitude"]
        validate_poisson_parameters(rates, amplitudes)
        mean, sd = poisson_expected_moments(rates, amplitudes, cfg)
        np.testing.assert_allclose(mean, sample["target_mean"], rtol=1e-6, atol=0)
        np.testing.assert_allclose(sd, sample["target_sd"], rtol=1e-6, atol=0)
        for key in ("mean", "sd"):
            if (
                summary[f"max_relative_{key}_error"].max()
                != record["full_validation"][f"max_{key}_error"]
            ):
                raise ValueError("Full calibration error summary changed")
    return record


def replay_rows(root, indices):
    """Map original split positions to retained rows by original MNIST identity."""
    if not (root / "retention.json").is_file():
        return root / "dataset.npz", indices
    with np.load(root / SUMMARY) as summary, np.load(root / SAMPLE) as sample:
        rows = {int(image): i for i, image in enumerate(sample["ids"])}
        if len(rows) != len(sample["ids"]):
            raise ValueError("Duplicate calibration sample ID")
        positions = [rows.get(int(image), -1) for image in summary["ids"][indices]]
        if (
            -1 in positions
            or not np.array_equal(sample["indices"][positions], indices)
            or not np.array_equal(
                sample["labels"][positions], summary["labels"][indices]
            )
        ):
            raise ValueError("Requested image missing from calibration sample")
    return root / SAMPLE, positions


def first_validation_zero(root, cfg):
    path = root / (SUMMARY if (root / "retention.json").is_file() else "dataset.npz")
    start = cfg["train_images"]
    with np.load(path) as data:
        position = int(
            np.flatnonzero(
                data["labels"][start : start + cfg["validation_images"]] == 0
            )[0]
        )
        image = int(data["ids"][start + position])
    path, (row,) = replay_rows(root, [start + position])
    return path, row, image, position


def retain_selected(root):
    """Never remove a distinct selected checkpoint or the native nested copy."""
    from snnlab import sim

    best = root / "best.checkpoint"
    final = root / "final.checkpoint"
    nested = final / "selected"
    sim.load_training_checkpoint(final)
    sim.load_training_checkpoint(best)
    sha = tree_digest(best)
    if (
        nested.is_dir()
        and sha == tree_digest(nested)
        and load_json(final / "manifest.json")
        .get("selection_metadata", {})
        .get("best_manifest_digest")
        == "sha256:" + file_sha256(nested / "manifest.json")
    ):
        write_json_atomic(
            root / "selected-checkpoint.json",
            dict(
                source="final.checkpoint/selected",
                sha256=sha,
            ),
        )
        shutil.rmtree(best)
    return selected_checkpoint(root)


def retain_probe(output, raw, *, scores, **stimulus):
    """Keep actual events and outputs. Discard only the known dense traces."""
    traces = {
        "v_e",
        "v_i",
        "ge_e",
        "gi_e",
        "ge_i",
        "gi_i",
        "v_out",
        "v_e_1",
        "v_i_1",
        "ge_e_1",
        "gi_e_1",
        "ge_i_1",
        "gi_i_1",
    }
    omitted = sorted(raw.keys() & traces)
    arrays = {key: value for key, value in raw.items() if key not in traces}
    arrays.update(stimulus, class_scores=scores)
    np.savez_compressed(output / "recording.npz", **arrays)
    write_json_atomic(
        output / "retention.json",
        dict(
            schema="exp022.probe/v1",
            full=sorted(arrays),
            omitted=omitted,
        ),
    )


def check_probe(root, cfg):
    from snnlab.lang import duration_steps

    steps = duration_steps(cfg["t_ms"], cfg["dt"])
    with np.load(root / "recording.npz") as data:
        if (
            sorted(data.files) != load_json(root / "retention.json")["full"]
            or data["dt"] != np.float32(cfg["dt"])
            or data["label"] != 0
            or data["image_index"] != load_json(root / "config.json")["image_index"]
            or data["n_e"] != cfg["n_hidden"]
            or data["n_i"] != cfg["n_inh"]
            or data["class_scores"].shape != (cfg["n_out"],)
            or not np.isfinite(data["class_scores"]).all()
        ):
            raise ValueError(f"Invalid probe metadata or scores: {root}")
        for key, width in (
            ("spk_e", "n_hidden"),
            ("spk_i", "n_inh"),
            ("input_spikes", "n_in"),
        ):
            spikes = data[key]
            if (
                spikes.shape != (steps, cfg[width])
                or not ((spikes == 0) | (spikes == 1)).all()
            ):
                raise ValueError(f"Invalid probe {key}: {root}")
        return int(data["image_index"]), array_record(data["input_spikes"])


def compact_bank(run, *, additions=None):
    """Resolve paths only after grouping. Preserve unique native snapshots intact."""
    from snnlab import sim

    root = run.export
    paths = run.details["unit_paths"]
    previous = run.details["retention"] if additions is not None else {}
    referenced = list(previous.get("snapshot_references", ()))
    native = list(previous.get("native_snapshots", ()))

    def capture(directory, source, mode):
        if (
            mode in ("identity", "probe")
            and not (directory.parent / "network.bundle/manifest.json").is_file()
        ):
            raise ValueError(f"Missing network definition for {directory}")
        mapping = recipe.ARTIFICIAL_MAPPING if mode != "native" else None
        duplicate = reference_snapshot(root, directory, source, mode, mapping)
        (referenced if duplicate else native).append(
            directory.relative_to(root).as_posix()
        )

    paired = []
    base_cells = recipe.CANONICAL_CELLS if additions is None else ()
    for cell in base_cells:
        name = cell["name"]
        unit = root / paths[name]
        metrics = load_json(unit / "metrics.json")
        if set(metrics.get("checkpoint_tensors", {})) != {
            "best_validation",
            "final_epoch",
        }:
            raise ValueError(f"Missing lossless checkpoint verification for {name}")
        final = unit / "weights_final.pth"
        capture(unit / "training/end", final, "identity")
        capture(unit / "best-validation/end", unit / "weights.pth", "identity")
        if cell["seed"] == 42:
            probe = unit / "probe"
            info = check_probe(probe, metrics["config"])
            if cell["training_run_id"] == "TR-01":
                paired.append(info)
            capture(probe / "inference/start", final, "probe")
    if additions is None and (len(paired) != 2 or paired[0] != paired[1]):
        raise ValueError("Canonical probes need paired sensory inputs")

    for key, cfg in run.details["students"].items():
        if additions is not None and key not in additions:
            continue
        unit = root / paths["students/" + key]
        if any((unit / name).exists() for name in ("dataset.npz", "calibration.npz")):
            raise ValueError("Working calibration found in portable output")
        for filename in ("timings.json", "calibration-timing.json", "raster.json"):
            load_json(unit / filename)
        validate_audit(unit, cfg)
        start = cfg["train_images"]
        path, rows = replay_rows(
            unit, list(range(start, start + cfg["replay_batch_size"]))
        )
        with np.load(unit / "raster.npz") as replay, np.load(path) as sample:
            for field in (
                "g_artificial",
                "batch_artificial_counts",
                "prehistory_events",
                "artificial_events",
                "batch_scores",
                "batch_rates_hz",
                "E_spikes",
                "I_spikes",
                "sensory_packed",
            ):
                if field not in replay.files:
                    raise ValueError(f"Incomplete student replay for {key}")
            np.testing.assert_array_equal(replay["batch_indices"], sample["ids"][rows])
            np.testing.assert_array_equal(
                replay["batch_labels"], sample["labels"][rows]
            )
        selected = retain_selected(unit)
        parent = root / paths[cfg["coba_cell"]] / "weights_final.pth"
        capture(unit / "training/start", parent, "student_initial")
        capture(unit / "training/end", unit / "final.checkpoint", "native")
        capture(unit / "best-validation/end", selected, "native")
        sim.NetworkSnapshot.read(
            unit / "teacher/start", parameters=True
        ).load_parameters()
        native.append((unit / "teacher/start").relative_to(root).as_posix())

    stages = {}
    for location in sorted(referenced + native, reverse=True):
        path = Path(location)
        stages.setdefault(path.parent.as_posix(), []).append(path.name)
    run.details.setdefault("scientific_artifacts", {})["snapshot_stages"] = stages
    run.details["retention"] = dict(
        schema="exp022.portable/v1",
        snapshot_references=sorted(referenced),
        native_snapshots=sorted(native),
        student_replays="full",
        calibration=(
            "60000 validated per TR-01 student, 7000 per TR-02 student, 70 sampled per student"
            if any(
                c.get("training_run_id") == "TR-01"
                for c in run.details["students"].values()
            )
            else "7000 validated, 70 retained per student"
        ),
        weights="FP32, positive-zero matrices expanded from one scalar",
    )


def inventory(root, details):
    """Record relative checksums and sizes, excluding self-referential metadata."""
    files = {}
    tree_digest(
        root, exclude=("run.json", "details.json", "integrity.json"), files=files
    )
    write_json_atomic(
        root / "integrity.json", dict(schema="exp022.integrity/v1", files=files)
    )
    details["retention"]["payload_bytes"] = sum(
        item["bytes"] for item in files.values()
    )
