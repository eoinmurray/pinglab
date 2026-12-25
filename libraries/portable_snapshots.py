"""Lossless local references for repeated exp022 SNNLab parameter snapshots."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from experiments.recordings import file_sha256, safe_file
from libraries.atomic import load_json, write_json_atomic
from libraries.rerun_evidence import tree_digest

REFERENCE = "snapshot-reference.json"
SCHEMA = "exp022.snapshot-reference/v1"


def array_record(array):
    return dict(
        dtype=array.dtype.str,
        shape=list(array.shape),
        sha256=hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest(),
    )


def save_weights(path, weights):
    """Expand a single positive zero only when all FP32 bits are zero."""
    compact = {}
    for key, tensor in weights.items():
        if tensor.dtype != torch.float32 or tensor.ndim != 2:
            raise ValueError(f"Expected an FP32 matrix for {key}")
        value = tensor.detach().cpu().contiguous()
        if not torch.count_nonzero(value.view(torch.int32)):
            value = value.new_zeros(()).expand(value.shape)
        compact[key] = value
    torch.save(compact, path)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    if restored.keys() != weights.keys():
        raise ValueError("Checkpoint matrix names changed")
    records = {}
    for name, original in weights.items():
        saved = restored[name]
        if saved.dtype != original.dtype or not torch.equal(
            saved.contiguous().view(torch.int32),
            original.detach().cpu().contiguous().view(torch.int32),
        ):
            raise ValueError(f"Checkpoint changed bits for {name}")
        records[name] = array_record(saved.numpy())
    return records


def _source_digest(path):
    return tree_digest(path) if path.is_dir() else file_sha256(path)


def _parameters(root, reference):
    from snnlab import sim

    relative = Path(reference["source"])
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or reference["schema"] != SCHEMA
    ):
        raise ValueError("Invalid snapshot reference")
    path = safe_file(root, relative)
    if _source_digest(path) != reference["source_sha256"]:
        raise ValueError("Snapshot parameter source changed")
    mode = reference["transform"]
    if mode == "native":
        params = sim.load_training_checkpoint(path).parameters
    else:
        if mode not in ("identity", "probe", "student_initial"):
            raise ValueError("Unknown parameter transformation")
        state = torch.load(path, map_location="cpu", weights_only=True)
        params = {}
        for name, key in reference["mapping"].items():
            value = state[key]
            if mode == "student_initial" or (
                mode == "probe" and key.startswith("W_ff")
            ):
                value = value.clamp(min=0)
            params[name] = value
        if mode == "student_initial":
            params["artificial_to_E.weight"] = torch.ones(
                1, state["W_ff.0"].shape[1], dtype=torch.float32
            )
    return {key: value.detach().cpu().numpy() for key, value in params.items()}


def _encode(metadata, values):
    arrays = {}
    for name, spec in sorted(metadata["parameters"].items()):
        if (
            spec["file"] != "parameters.npz"
            or spec["key"] != f"parameter_{len(arrays):04d}"
        ):
            raise ValueError("Invalid native parameter inventory")
        arrays[spec["key"]] = values[name]
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def reference_snapshot(root, directory, source, transform, mapping=None):
    """Replace only a verified duplicate in a private, unpublished candidate."""
    metadata = load_json(directory / "snapshot.json")
    archive = directory / "parameters.npz"
    if file_sha256(archive) != metadata["parameter_file_sha256"]:
        raise ValueError(f"Invalid parameter archive in {directory}")
    reference = dict(
        schema=SCHEMA,
        source=source.relative_to(root).as_posix(),
        source_sha256=_source_digest(source),
        transform=transform,
        mapping=mapping,
        snapshot=metadata,
    )
    values = _parameters(root, reference)
    inventory = metadata["parameters"]
    if values.keys() != inventory.keys():
        return False
    with np.load(archive) as original:
        if set(original.files) != {spec["key"] for spec in inventory.values()}:
            return False
        for name, spec in inventory.items():
            value = values[name]
            saved = original[spec["key"]]
            if (
                saved.dtype != value.dtype
                or saved.shape != value.shape
                or saved.tobytes() != value.tobytes()
            ):
                return False
    if _encode(metadata, values) != archive.read_bytes():
        return False
    reference["tensors"] = {key: array_record(v) for key, v in values.items()}
    write_json_atomic(directory / REFERENCE, reference)
    archive.unlink()
    (directory / "snapshot.json").unlink()
    return True


def restore_snapshot(root, directory, destination):
    """Materialise a checked native snapshot without writing into the bank."""
    reference = load_json(directory / REFERENCE)
    values = _parameters(root, reference)
    if reference["tensors"] != {key: array_record(v) for key, v in values.items()}:
        raise ValueError("Snapshot parameters differ from captured values")
    metadata = reference["snapshot"]
    packed = _encode(metadata, values)
    # A different zlib can encode the same verified tensors differently.
    metadata["parameter_file_sha256"] = hashlib.sha256(packed).hexdigest()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "parameters.npz").write_bytes(packed)
    (destination / "snapshot.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return destination
