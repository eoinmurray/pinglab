"""Validate the map's grid coverage, paired inputs and native start snapshots.

Compute uses the saved reference matrices to expand input channels; analysis and
presentation check the retained evidence before measuring or drawing the map."""

import hashlib

import numpy as np
from experiments.exp133.code import recipe
from pingstore.library import PingstoreError, load_json
from snnlab.sim import NetworkSnapshot, load_runtime_state

from . import inputs


def parameter_reference(source):
    """Read the fixed 128-channel comparison's full-strength native parameters."""
    cfg = source.details["execution"].get("configuration", {})
    legacy = cfg.get("schema") == "exp133.recipe/v1"
    expected = recipe.configuration(
        legacy=legacy,
        historical_attention_hz=cfg["attention"]["rate_hz"]
        if cfg.get("schema") == "exp133.recipe/v2"
        else None,
    )
    excluded = {"input_channels", "bundle_digest"}
    if {k: v for k, v in cfg.items() if k not in excluded} != {
        k: v for k, v in expected.items() if k not in excluded
    }:
        raise PingstoreError("parameter reference differs beyond input channel count")
    values = {
        name: tensor.numpy()
        for name, tensor in NetworkSnapshot.read(
            source.file(
                f"{recipe.label(recipe.BASE_K_US)}-execution", "start", "snapshot.json"
            )
        )
        .load_parameters()
        .items()
    }
    if any(
        values[f"PING_{name}_input_to_E.weight"].shape != (128, recipe.N_E)
        for name in ("A", "B")
    ):
        raise PingstoreError("parameter reference must have 128 input channels")
    return values


def configuration(source):
    cfg = source.details["execution"].get("configuration")
    if not isinstance(cfg, dict) or cfg.get("schema") not in {
        "exp133.recipe/v1",
        "exp133.recipe/v2",
        "exp133.recipe/v3",
    }:
        raise PingstoreError("unsupported exp133 grid configuration")
    if cfg != recipe.configuration(
        legacy=cfg["schema"] == "exp133.recipe/v1",
        historical_attention_hz=cfg["attention"]["rate_hz"]
        if cfg["schema"] == "exp133.recipe/v2"
        else None,
    ):
        raise PingstoreError("run does not match the committed Arnold-tongue recipe")
    return cfg


def recording(source, name, steps):
    with np.load(source.file(f"{name}--spikes.npz"), allow_pickle=False) as raw:
        values = dict(raw)
    expected = {
        f"{name}_{pop}": (steps, len(recipe.INPUT_DIFFERENCES_HZ), count)
        for name in ("A", "B")
        for pop, count in (("E", recipe.N_E), ("I", recipe.N_I))
    }
    if set(values) != set(expected):
        raise PingstoreError("incomplete recorded populations")
    for key, shape in expected.items():
        value = values[key]
        if (
            value.shape != shape
            or value.dtype != np.uint8
            or not ((value == 0) | (value == 1)).all()
        ):
            raise PingstoreError(f"invalid spike array {name}/{key}")
    return values


def onset_recording(source, cfg):
    """Extract the complete onset trajectory from the selected grid column."""
    grid = configuration(source)
    column = grid["input_differences_hz"].index(cfg["input_difference_hz"])
    prefix_steps = round(grid["onset_ms"] / grid["dt_ms"])
    total_steps = round(cfg["duration_ms"] / grid["dt_ms"])
    suffix_steps = round((grid["duration_ms"] - grid["onset_ms"]) / grid["dt_ms"])
    prefix = recording(source, "prefix", prefix_steps)
    suffix = recording(source, recipe.label(cfg["coupling_us"]), suffix_steps)
    return {
        f"{target}_{population}": np.concatenate(
            [
                prefix[f"{origin}_{population}"][:, column : column + 1],
                suffix[f"{origin}_{population}"][
                    : total_steps - prefix_steps, column : column + 1
                ],
            ]
        )
        for origin, target in (("A", "S"), ("B", "R"))
        for population in ("E", "I")
    }


def _check_reference_parameters(*, preserved, cross_names, k, values):
    """Require native weights to preserve the pinned scientific reference."""
    if preserved is not None:
        for key, original in preserved.items():
            if key in cross_names:
                if k > 0 and not np.array_equal(values[key] != 0, original != 0):
                    raise PingstoreError("cross-network mask differs from reference")
            elif key in {f"PING_{n}_input_to_E.weight" for n in ("A", "B")}:
                factor = recipe.N_INPUT // original.shape[0]
                target = np.tile(original, (factor, 1)) / factor
                if values[key].shape != target.shape or not np.allclose(
                    values[key], target, atol=1e-9, rtol=1e-6
                ):
                    raise PingstoreError(
                        "input weights do not preserve reference summed drive"
                    )
            elif not np.array_equal(values[key], original):
                raise PingstoreError(
                    "recurrent weights differ from parameter reference"
                )


def _retained_input_descriptors(*, source, onset):
    """Authenticate retained input trains and describe their prefix and suffix."""
    input_descriptors = {"prefix": {}, "suffix": {}}
    cfg = configuration(source)
    channels = dict.fromkeys(recipe.rates(), recipe.N_INPUT)
    if cfg["schema"] == "exp133.recipe/v2":
        channels["attention_A"] = cfg["attention"]["channels"]
    shape = (
        round(recipe.T_MS / recipe.DT_MS),
        len(recipe.INPUT_DIFFERENCES_HZ),
        recipe.N_INPUT,
    )
    with np.load(source.export / "inputs.npz", allow_pickle=False) as raw:
        if set(raw.files) != set(channels):
            raise PingstoreError("missing input trains")
        for key in raw.files:
            value = raw[key]
            if (
                value.shape != (*shape[:2], channels[key])
                or value.dtype != np.uint8
                or not ((value == 0) | (value == 1)).all()
            ):
                raise PingstoreError("invalid retained input trains")
            for part, selection in (
                ("prefix", slice(None, onset)),
                ("suffix", slice(onset, None)),
            ):
                selected = value[selection]
                digest = hashlib.sha256()
                for offset in range(0, len(selected), 1000):
                    digest.update(
                        selected[offset : offset + 1000].astype(np.float32).tobytes()
                    )
                input_descriptors[part][key] = dict(
                    shape=list(selected.shape),
                    dtype="float32",
                    sha256=digest.hexdigest(),
                )
    return input_descriptors, shape


def _check_paired_couplings(*, source, mapping, onset, preserved):
    """Validate retained inputs and native parameters for every coupled execution."""
    input_descriptors, shape = _retained_input_descriptors(source=source, onset=onset)
    expected = {"prefix", *(recipe.label(k) for k in recipe.K_VALUES_US)}
    executions = source.details["execution"].get("simulations", {})
    if set(executions) != expected:
        raise PingstoreError("incomplete coupling grid")
    reference_local = None
    reference_masks = None
    for name in sorted(expected):
        item = executions[name]
        k = (
            0.0
            if name == "prefix"
            else float(
                recipe.K_VALUES_US[
                    [recipe.label(v) for v in recipe.K_VALUES_US].index(name)
                ]
            )
        )
        prefix = name == "prefix"
        if (
            item.get("coupling_us") != k
            or item.get("batches") != len(recipe.INPUT_DIFFERENCES_HZ)
            or item.get("steps") != (onset if prefix else shape[0] - onset)
            or item.get("continued_from_prefix") != (not prefix)
        ):
            raise PingstoreError(
                "execution coverage disagrees with the scientific grid"
            )
        native = f"{name}-execution/start"
        metadata = load_json(source.export / mapping[f"{native}/snapshot.json"])
        request = metadata["request"]
        actual_inputs = {
            row["input_id"]: row["value"] for row in request["input_bindings"]
        }
        if actual_inputs != input_descriptors[
            "prefix" if prefix else "suffix"
        ] or request["options"].get("inference_overrides", {}).get(
            "projection_scales"
        ) != recipe.coupling_scales(k):
            raise PingstoreError(
                "native request did not use the paired inputs and coupling scale"
            )
        values = {
            parameter: tensor.numpy()
            for parameter, tensor in NetworkSnapshot.read(
                source.file(f"{name}-execution", "start", "snapshot.json")
            )
            .load_parameters()
            .items()
        }
        cross_names = {f"{cross}.weight" for cross in recipe.cross_ids()}
        _check_reference_parameters(
            preserved=preserved, cross_names=cross_names, k=k, values=values
        )
        local = {key: value for key, value in values.items() if key not in cross_names}
        if reference_local is None:
            reference_local = local
        if set(local) != set(reference_local) or any(
            not np.array_equal(value, reference_local[key])
            for key, value in local.items()
        ):
            raise PingstoreError("local parameters changed between paired requests")
        masks = {}
        for key in cross_names:
            value = values[key]
            if not np.allclose(value.sum(axis=0), k, atol=1e-7, rtol=0):
                raise PingstoreError(
                    "cross-network conductance differs from requested coupling"
                )
            if k > 0:
                masks[key] = value != 0
                if not (masks[key].sum(axis=0) == 8).all():
                    raise PingstoreError("cross-network fan-in is not exactly eight")
        if k > 0:
            if reference_masks is None:
                reference_masks = masks
            if any(
                not np.array_equal(value, reference_masks[key])
                for key, value in masks.items()
            ):
                raise PingstoreError(
                    "cross-network connectivity changed between requests"
                )


def compute_contract(source):
    cfg = configuration(source)
    pins = source.details["inputs"]
    if set(pins) not in (set(), {"parameter_reference"}):
        raise PingstoreError("unexpected grid compute inputs")
    preserved = None
    if pins:
        pin = pins["parameter_reference"]
        reference = inputs.source(
            source.directory.parents[3], pin["run_id"], "compute", reference=pin
        )
        preserved = parameter_reference(reference)
    mapping = source.details["scientific_artifacts"]["native_paths"]
    manifest = load_json(source.export / mapping["paired-ping.bundle/manifest.json"])
    if manifest["graph_digest"] != cfg["bundle_digest"]:
        raise PingstoreError("retained network differs from recipe")
    onset = round(recipe.COUPLING_ONSET_MS / recipe.DT_MS)
    state = load_runtime_state(source.unit("prefix-state"))
    if state.completed_steps != onset:
        raise PingstoreError("branch point has incorrect duration")
    recording(source, "prefix", onset)
    _check_paired_couplings(
        source=source, mapping=mapping, onset=onset, preserved=preserved
    )
    return cfg
