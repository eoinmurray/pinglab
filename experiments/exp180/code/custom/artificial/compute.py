"""Artificial scientific adapter, based on exp171."""

import hashlib
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.exp180.code.custom.context import component, resolve

ROOT = Path(__file__).resolve().parents[5]
import numpy as np
import torch
from libraries import scientific_precision as precision
from scipy.signal import lfilter
from snnlab import extensions, lang, sim
from torchvision.datasets import MNIST

from experiments.exp180.code.custom.artificial import recipe
from experiments.recordings import file_sha256


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def rng(cfg, domain, *keys):
    return np.random.default_rng(
        np.random.SeedSequence([cfg[domain + "_seed"], *map(int, keys)])
    )


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sensory(pixels, original_index, cfg):
    return (
        rng(cfg, "sensory", original_index).random(
            (cfg["steps"], cfg["n_input"]), dtype=np.float32
        )
        < pixels[None, :] * cfg["input_rate_hz"] * cfg["dt_ms"] / 1000
    ).astype(np.float32)


def filtered(events, cfg):
    delayed = np.concatenate([np.zeros_like(events[:1]), events[:-1]], axis=0)
    return lfilter(
        [1.0], [1.0, -np.exp(-cfg["dt_ms"] / cfg["tau_gaba_ms"])], delayed, axis=0
    )


def generator_key(cfg):
    """Archived runs retain their recorded Bernoulli generator semantics."""
    if cfg.get("inhibition_method") == recipe.POISSON_METHOD:
        return "poisson_rate_hz"
    return (
        "timing_interpolation"
        if cfg.get("inhibition_method") in recipe.COUNT_METHODS
        else "probability"
    )


def poisson_parameters(target, cfg):
    """Exp170's discrete Poisson moment fit, independent of any sampled draw."""
    if target.ndim != 2 or not np.isfinite(target).all() or np.any(target < 0):
        raise ValueError("Invalid PING conductance target")
    mu, variance = target.mean(0), target.var(0)
    active = mu > 0
    if np.any(active & (variance == 0)):
        raise ValueError(
            "Constant positive conductance cannot be represented by finite-rate Poisson input"
        )
    decay = np.exp(-cfg["dt_ms"] / cfg["tau_gaba_ms"])
    amplitude = np.zeros_like(mu, dtype=np.float32)
    rates = np.zeros_like(mu, dtype=np.float64)
    amplitude[active] = ((1 + decay) * variance[active] / mu[active]).astype(np.float32)
    rates[active] = (
        mu[active] ** 2
        * (1 - decay)
        / ((cfg["dt_ms"] / 1000) * (1 + decay) * variance[active])
    )
    validate_poisson_parameters(rates, amplitude)
    if np.any(amplitude[active] <= 0):
        raise ValueError("Unrepresentable Poisson calibration")
    return rates, amplitude


def validate_poisson_parameters(rates, amplitudes):
    if (
        rates.shape != amplitudes.shape
        or not np.isfinite(rates).all()
        or not np.isfinite(amplitudes).all()
        or np.any(rates < 0)
        or np.any(amplitudes < 0)
        or np.any((rates == 0) != (amplitudes == 0))
    ):
        raise ValueError("Invalid Poisson rates or amplitudes")


def poisson_expected_moments(rates, amplitude, cfg):
    decay = np.exp(-cfg["dt_ms"] / cfg["tau_gaba_ms"])
    increments = rates * cfg["dt_ms"] / 1000
    return (
        increments * amplitude / (1 - decay),
        np.sqrt(increments * amplitude.astype(np.float64) ** 2 / (1 - decay**2)),
    )


def teacher_event_counts(counts, cfg):
    """One half-up rounded population-mean I count per image, never a floor of one."""
    counts = np.asarray(counts)
    if (
        counts.ndim != 2
        or counts.shape[1] != cfg["n_i"]
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or np.any(counts > cfg["steps"])
        or not np.equal(counts, np.rint(counts)).all()
    ):
        raise ValueError("Invalid teacher spike counts for event-count extraction")
    result = np.floor(counts.mean(axis=1, dtype=np.float64) + 0.5).astype(np.int32)
    if np.any(result >= cfg["steps"]):
        raise ValueError(
            "Teacher-derived count exceeds distinct deliverable event bins"
        )
    return result


def event_counts(cfg, size, values=None):
    """Validate compact CPU metadata before generating any device tensors."""
    if cfg.get("inhibition_method") == recipe.TEACHER_COUNT_METHOD:
        if values is None:
            raise ValueError(
                "Teacher-rate inhibition requires saved per-image event_count"
            )
        counts = np.asarray(values)
        if (
            counts.shape != (size,)
            or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0)
            or np.any(counts >= cfg["steps"])
        ):
            raise ValueError("Invalid per-image event counts")
        return counts
    return np.full(size, cfg["target_events_per_source"], dtype=np.int32)


def dataset_event_counts(data, cfg, selected):
    return (
        data["event_count"][selected]
        if cfg.get("inhibition_method") == recipe.TEACHER_COUNT_METHOD
        else None
    )


def relative_moment_error(actual, target):
    """Exact silence is valid; nonzero output against a zero target is not."""
    actual, target = np.asarray(actual), np.asarray(target)
    relative = np.full_like(actual, np.inf, dtype=np.float64)
    np.divide(actual, target, out=relative, where=target != 0)
    relative = np.abs(relative - 1)
    return np.where((target == 0) & (actual == 0), 0.0, relative)


def timing_endpoints(gen, steps, channels, count):
    regular = (
        (np.arange(count)[:, None] + gen.random(channels)[None, :])
        * (steps - 1)
        / count
    )
    random = np.column_stack(
        [np.sort(gen.choice(steps - 1, count, replace=False)) for _ in range(channels)]
    )
    return regular, random


def timing_events(times, steps, *, pending=False, half_up=False):
    last = steps - 1 if pending else steps - 2
    rounded = np.floor(times + 0.5 + 1e-9) if half_up else np.rint(times)
    bins = np.minimum(rounded.astype(int), last)
    if np.any(np.diff(bins, axis=0) <= 0) or bins.min() < 0 or bins.max() > last:
        raise ValueError("Timing interpolation lost distinct deliverable events")
    events = np.zeros((steps, bins.shape[1]), dtype=np.float32)
    events[bins, np.arange(bins.shape[1])[None, :]] = 1
    return events


def clustered_endpoint(gen, steps, channels, count):
    """A private random-phase burst of K distinct consecutive bins."""
    start = gen.integers(0, steps - count, size=channels)
    return start[None, :] + np.arange(count)[:, None]


def timing_positions(regular, random, alpha, clustered=None):
    upper = 1 if clustered is None else 2
    if not np.isfinite(alpha).all() or np.any(alpha < 0) or np.any(alpha > upper):
        raise ValueError("Invalid timing interpolation")
    first = np.minimum(alpha, 1)
    second = np.maximum(alpha - 1, 0)
    times = regular * (1 - first) + random * (first - second)
    return times if clustered is None else times + clustered * second


def timing_trial(regular, random, alpha, cfg, history_endpoints=None, clusters=None):
    """Exactly K scored events plus the tail of an independent preceding draw."""
    events = timing_events(
        timing_positions(
            regular, random, alpha, None if clusters is None else clusters[0]
        ),
        cfg["steps"],
        half_up=clusters is not None,
    )
    history = cfg.get("inhibition_prehistory_steps", 0)
    if history:
        hr, hc = history_endpoints
        past = timing_events(
            timing_positions(hr, hc, alpha, None if clusters is None else clusters[1]),
            cfg["steps"],
            pending=True,
            half_up=clusters is not None,
        )
        events = np.concatenate((past[-history:], events))
    return events


def calibrate_count_matched(target, cfg, original_index):
    """Exp170 timing fit, independently implemented for per-image generators."""
    steps, channels = target.shape
    mu, sd = target.mean(0), target.std(0)
    if np.any(mu <= 0) or np.any(sd <= 0) or not np.isfinite(target).all():
        raise ValueError("Invalid teacher conductance moments")
    cv = sd / mu
    gen = rng(cfg, "calibration", original_index)
    regular, random = timing_endpoints(
        gen, steps, channels, cfg["target_events_per_source"]
    )

    history = cfg.get("inhibition_prehistory_steps", 0)
    history_endpoints = (
        timing_endpoints(gen, steps, channels, cfg["target_events_per_source"])
        if history
        else None
    )

    extended = cfg.get("inhibition_method") in recipe.EXTENDED_METHODS
    clusters = (
        tuple(
            clustered_endpoint(gen, steps, channels, cfg["target_events_per_source"])
            for _ in range(2)
        )
        if extended
        else None
    )

    def moments(alpha, indices=None):
        selected = np.arange(channels) if indices is None else indices
        past = tuple(a[:, selected] for a in history_endpoints) if history else None
        events = timing_trial(
            regular[:, selected],
            random[:, selected],
            alpha,
            cfg,
            past,
            tuple(a[:, selected] for a in clusters) if extended else None,
        )
        h = filtered(events, cfg)[history:]
        return h, h.std(0) / h.mean(0)

    _, regular_cv = moments(np.zeros(channels))
    if np.any(regular_cv >= cv):
        raise ValueError(
            f"Regular timing endpoint exceeds teacher CV for image {original_index}"
        )
    bracketed = np.zeros(channels, dtype=bool)
    # Equivalent endpoint moments may differ at float64 roundoff after scaling.
    upper_target = (
        cv * (1 - 1e-12)
        if cfg.get("inhibition_method") == recipe.TEACHER_COUNT_METHOD
        else cv
    )
    attempts = 1 if extended else cfg["bracket_attempts"]
    for attempt in range(attempts):
        indices = np.flatnonzero(~bracketed)
        if not len(indices):
            break
        if attempt:
            random[:, indices] = np.column_stack(
                [
                    np.sort(
                        gen.choice(
                            steps - 1, cfg["target_events_per_source"], replace=False
                        )
                    )
                    for _ in indices
                ]
            )
            if history:
                history_endpoints[1][:, indices] = np.column_stack(
                    [
                        np.sort(
                            gen.choice(
                                steps - 1,
                                cfg["target_events_per_source"],
                                replace=False,
                            )
                        )
                        for _ in indices
                    ]
                )
        _, candidate_cv = moments(np.ones(len(indices)), indices)
        bracketed[indices] = candidate_cv >= upper_target[indices]
    upper = np.ones(channels)
    if extended:
        indices = np.flatnonzero(~bracketed)
        if len(indices):
            _, clustered_cv = moments(np.full(len(indices), 2.0), indices)
            bracketed[indices] = clustered_cv >= upper_target[indices]
            upper[indices] = 2
    if not bracketed.all():
        missing = np.flatnonzero(~bracketed)
        raise ValueError(
            f"Could not bracket teacher CV for image {original_index}: "
            f"{len(missing)}/{channels} channels after {attempts} random draws"
            f"{' plus clustered endpoint' if extended else ''}; "
            f"unbracketed target CV range {cv[missing].min():.6g}..{cv[missing].max():.6g}; "
            f"first channel IDs {missing[:8].tolist()}"
        )
    lo, hi = np.zeros(channels), upper
    error, alpha = np.full(channels, np.inf), np.zeros(channels)
    for _ in range(cfg["timing_bisections"]):
        mid = (lo + hi) / 2
        _, candidate_cv = moments(mid)
        candidate_error = np.abs(candidate_cv / cv - 1)
        improved = candidate_error < error
        error[improved], alpha[improved] = candidate_error[improved], mid[improved]
        lo = np.where(candidate_cv < cv, mid, lo)
        hi = np.where(candidate_cv >= cv, mid, hi)
    # Certify the values that are actually persisted, including timing quantization.
    alpha = alpha.astype(np.float32)
    h, _ = moments(alpha)
    q = (mu / h.mean(0)).astype(np.float32)
    g = h * q
    fitted_mean, fitted_sd = g.mean(0), g.std(0)
    error = np.abs(fitted_sd / sd - 1)
    mean_error = np.max(np.abs(fitted_mean / mu - 1))
    if (
        not np.isfinite(q).all()
        or np.any(q <= 0)
        or not np.isfinite(error).all()
        or not np.isfinite(mean_error)
        or error.max() >= cfg["calibration_std_tolerance"]
        or mean_error > 1e-6
    ):
        raise ValueError(
            f"Saved-parameter calibration failed for image {original_index}: "
            f"mean error {mean_error}, SD error {error.max()}"
        )
    return alpha, q, mu, sd, fitted_mean, fitted_sd, float(error.max())


def calibrate(target, cfg, original_index, *, event_count=None):
    if cfg.get("inhibition_method") == recipe.POISSON_METHOD:
        rates, amplitude = poisson_parameters(target, cfg)
        mean, sd = poisson_expected_moments(rates, amplitude, cfg)
        mu, target_sd = target.mean(0), target.std(0)
        mean_error = relative_moment_error(mean, mu).max()
        sd_error = relative_moment_error(sd, target_sd).max()
        if max(mean_error, sd_error) > 1e-6:
            raise ValueError(f"Poisson expectation mismatch for image {original_index}")
        return rates, amplitude, mu, target_sd, mean, sd, float(sd_error)
    if cfg.get("inhibition_method") == recipe.TEACHER_COUNT_METHOD:
        count = int(event_counts(cfg, 1, np.asarray([event_count]))[0])
        if count == 0:
            if not np.isfinite(target).all() or np.any(target != 0):
                raise ValueError(
                    f"Image {original_index}: teacher I count rounds to zero but conductance is nonzero; cannot match with zero artificial events"
                )
            zero = np.zeros(target.shape[1], dtype=np.float32)
            return tuple(zero.copy() for _ in range(7))
        cfg = dict(cfg, target_events_per_source=count)
    return calibrate_count_matched(target, cfg, original_index)


def artificial(
    parameters, amplitudes, indices, cfg, *, epoch=None, draw=None, counts=None
):
    domain, key = ("training", epoch) if epoch is not None else ("validation", draw)
    if key is None:
        raise ValueError("Explicit epoch or draw required")
    if cfg.get("inhibition_method") == recipe.POISSON_METHOD:
        validate_poisson_parameters(parameters, amplitudes)
        return np.stack(
            [
                rng(cfg, domain, key, index)
                .poisson(
                    rate * cfg["dt_ms"] / 1000,
                    size=(
                        cfg["steps"] + cfg["inhibition_prehistory_steps"],
                        cfg["n_e"],
                    ),
                )
                .astype(np.float32)
                * q
                for rate, q, index in zip(parameters, amplitudes, indices, strict=True)
            ],
            axis=1,
        )
    if generator_key(cfg) == "timing_interpolation":
        draws = []
        resolved = event_counts(cfg, len(indices), counts)
        for alpha, q, index, count in zip(
            parameters, amplitudes, indices, resolved, strict=True
        ):
            if count == 0:
                draws.append(
                    np.zeros(
                        (cfg["steps"] + cfg["inhibition_prehistory_steps"], cfg["n_e"]),
                        dtype=np.float32,
                    )
                )
                continue
            gen = rng(cfg, domain, key, index)
            regular, random = timing_endpoints(gen, cfg["steps"], cfg["n_e"], count)
            past = (
                timing_endpoints(gen, cfg["steps"], cfg["n_e"], count)
                if cfg.get("inhibition_prehistory_steps", 0)
                else None
            )
            clusters = (
                tuple(
                    clustered_endpoint(gen, cfg["steps"], cfg["n_e"], count)
                    for _ in range(2)
                )
                if cfg.get("inhibition_method") in recipe.EXTENDED_METHODS
                else None
            )
            draws.append(timing_trial(regular, random, alpha, cfg, past, clusters) * q)
        return np.stack(draws, axis=1)
    return np.stack(
        [
            (
                rng(cfg, domain, key, index).random(
                    (
                        cfg.get("inhibition_prehistory_steps", 0) + cfg["steps"],
                        cfg["n_e"],
                    ),
                    dtype=np.float32,
                )
                < p[None, :]
            ).astype(np.float32)
            * q[None, :]
            for p, q, index in zip(parameters, amplitudes, indices, strict=True)
        ],
        axis=1,
    )


def device_generator(cfg, domain, *keys, device):
    """Versioned per-image streams; never consume the process-global RNG."""
    seed = np.random.SeedSequence([cfg[domain + "_seed"], *map(int, keys)])
    value = int(seed.generate_state(1, dtype=np.uint64)[0]) % (2**63 - 1)
    return torch.Generator(device=device).manual_seed(value)


def sensory_device(pixels, indices, cfg, device):
    peak, dt = cfg["input_rate_hz"], cfg["dt_ms"]
    if (
        not math.isfinite(peak)
        or peak < 0
        or not math.isfinite(dt)
        or dt <= 0
        or peak * dt / 1000 > 1
    ):
        raise ValueError("Invalid sensory rate or timestep")
    pixels = (torch.as_tensor(pixels, device=device, dtype=torch.float32) / 255).clamp(
        0, 1
    )
    # Match the native encoder's arithmetic and draw shape without per-image
    # CUDA tensor-to-Python validation; scalar settings are checked above.
    probability = pixels * (
        torch.as_tensor(peak, device=device, dtype=pixels.dtype) * dt / 1000
    )
    drive = torch.empty(
        (cfg["steps"], len(indices), cfg["n_input"]), device=device, dtype=torch.float32
    )
    for row, index in enumerate(indices):
        gen = device_generator(cfg, "sensory", index, device=device)
        values = torch.rand(
            (cfg["steps"], 1, cfg["n_input"]), generator=gen, device=device
        )
        drive[:, row] = (values < probability[row : row + 1].unsqueeze(0)).float()[:, 0]
    return drive


def timing_endpoints_device(gen, cfg, device):
    count, channels, steps = cfg["target_events_per_source"], cfg["n_e"], cfg["steps"]
    regular = (
        torch.arange(count, device=device, dtype=torch.float64)[:, None]
        + torch.rand(channels, generator=gen, device=device, dtype=torch.float64)[None]
    ) * ((steps - 1) / count)
    random = (
        torch.multinomial(
            torch.ones((channels, steps - 1), device=device),
            count,
            replacement=False,
            generator=gen,
        )
        .sort(dim=1)
        .values.T
    )
    return regular, random


def timing_bins_device(endpoints, alpha, cluster, cfg, *, pending=False):
    first, second = alpha.clamp(max=1), alpha.clamp(min=1) - 1
    times = endpoints[0] * (1 - first) + endpoints[1] * (first - second)
    if cluster is not None:
        times = times + cluster * second
    rounded = torch.floor(times + 0.5 + 1e-9) if cluster is not None else times.round()
    return rounded.long().clamp(max=cfg["steps"] - (1 if pending else 2))


def poisson_device(
    parameters,
    amplitudes,
    indices,
    cfg,
    device,
    *,
    epoch=None,
    draw=None,
    retain_history=False,
):
    """Exact Poisson bin counts; GPU preparation stays outside native graph replay."""
    domain, key = ("training", epoch) if epoch is not None else ("validation", draw)
    if key is None:
        raise ValueError("Explicit epoch or draw required")
    validate_poisson_parameters(parameters, amplitudes)
    steps, history, channels = (
        cfg["steps"],
        cfg["inhibition_prehistory_steps"],
        cfg["n_e"],
    )
    if parameters.shape != (len(indices), channels):
        raise ValueError("Poisson parameters do not match the image/channel batch")
    rates = torch.as_tensor(parameters, device=device, dtype=torch.float64)
    amplitude = torch.as_tensor(amplitudes, device=device, dtype=torch.float32)
    offset = history if retain_history else 0
    events = torch.zeros(
        (steps + offset, len(indices), channels), device=device, dtype=torch.float32
    )
    conductance = torch.zeros(
        (len(indices), channels), device=device, dtype=torch.float32
    )
    pending = torch.zeros(
        (1, len(indices), channels), device=device, dtype=torch.float32
    )
    ages = torch.arange(
        max(0, history - 1) - 1, -1, -1, device=device, dtype=torch.float64
    )
    decay_weights = torch.exp(-ages * cfg["dt_ms"] / cfg["tau_gaba_ms"])
    for row, index in enumerate(indices):
        gen = device_generator(cfg, domain, key, index, device=device)
        raw = torch.poisson(
            (rates[row] * cfg["dt_ms"] / 1000).expand(steps + history, -1),
            generator=gen,
        )
        events[offset:, row] = raw[history:].float() * amplitude[row]
        if history:
            conductance[row] = (
                (raw[: history - 1] * decay_weights[:, None]).sum(0)
                * amplitude[row].double()
            ).float()
            pending[0, row] = raw[history - 1].float() * amplitude[row]
            if retain_history:
                events[:history, row] = raw[:history].float() * amplitude[row]
    return events, conductance, pending


def artificial_device(
    parameters,
    amplitudes,
    indices,
    cfg,
    device,
    *,
    epoch=None,
    draw=None,
    retain_history=False,
    counts=None,
):
    """Generate dense events and sparse-history initial state on the target device."""
    if cfg.get("inhibition_method") == recipe.POISSON_METHOD:
        return poisson_device(
            parameters,
            amplitudes,
            indices,
            cfg,
            device,
            epoch=epoch,
            draw=draw,
            retain_history=retain_history,
        )
    domain, key = ("training", epoch) if epoch is not None else ("validation", draw)
    if key is None:
        raise ValueError("Explicit epoch or draw required")
    steps, history, channels = (
        cfg["steps"],
        cfg["inhibition_prehistory_steps"],
        cfg["n_e"],
    )
    alpha = torch.as_tensor(parameters, device=device, dtype=torch.float64)
    amplitude = torch.as_tensor(amplitudes, device=device, dtype=torch.float32)
    offset = history if retain_history else 0
    events = torch.zeros(
        (steps + offset, len(indices), channels), device=device, dtype=torch.float32
    )
    conductance = torch.zeros(
        (len(indices), channels), device=device, dtype=torch.float32
    )
    pending = torch.zeros(
        (1, len(indices), channels), device=device, dtype=torch.float32
    )
    resolved = event_counts(cfg, len(indices), counts)
    for row, (index, count) in enumerate(zip(indices, resolved, strict=True)):
        count = int(count)
        if count == 0:
            continue
        local_cfg = dict(cfg, target_events_per_source=count)
        gen = device_generator(cfg, domain, key, index, device=device)
        scored = timing_endpoints_device(gen, local_cfg, device)
        past = timing_endpoints_device(gen, local_cfg, device) if history else None
        clusters = [None, None]
        if cfg["inhibition_method"] in recipe.EXTENDED_METHODS:
            clusters = [
                torch.randint(steps - count, (channels,), generator=gen, device=device)[
                    None
                ]
                + torch.arange(count, device=device)[:, None]
                for _ in range(2)
            ]
        bins = timing_bins_device(scored, alpha[row], clusters[0], cfg)
        events[offset:, row].scatter_(0, bins, amplitude[row].expand(count, -1))
        if past is not None:
            bins = timing_bins_device(past, alpha[row], clusters[1], cfg, pending=True)
            age = steps - 2 - bins
            active = (bins >= steps - history) & (age >= 0)
            weights = torch.exp(
                -age.clamp(min=0).double() * cfg["dt_ms"] / cfg["tau_gaba_ms"]
            )
            conductance[row] = (weights * active * amplitude[row].double()).sum(dim=0)
            pending[0, row] = (bins == steps - 1).any(dim=0) * amplitude[row]
            if retain_history:
                # The extra discarded row receives events preceding the history window.
                tail = torch.zeros(
                    (history + 1, channels), device=device, dtype=torch.float32
                )
                positions = (bins - (steps - history)).clamp(min=-1) + 1
                tail.scatter_(0, positions, amplitude[row].expand(count, -1))
                events[:history, row] = tail[1:]
    return events, conductance, pending


CALIBRATION_KEYS = (
    "source_run",
    "source_digest",
    "ping_cell",
    "seed",
    "checkpoint_role",
    "source_checkpoints",
    "dataset_sha256",
    "encoding_method",
    "sensory_seed",
    "calibration_seed",
    "teacher_statistics",
    "train_images",
    "validation_images",
    "dt_ms",
    "duration_ms",
    "steps",
    "input_rate_hz",
    "tau_gaba_ms",
    "tau_ampa_ms",
    "n_input",
    "n_e",
    "n_i",
    "n_output",
    "voltage_grad_dampen",
    "surrogate_slope",
    "refractory_timing",
    "inhibition_method",
    "target_events_per_source",
    "timing_bisections",
    "bracket_attempts",
    "calibration_std_tolerance",
    "inhibition_prehistory_steps",
    "device",
)


ENCODING_PROFILE = []


def profile_preparation(cfg, context, name, device, prepare):
    """Opt-in synchronized encoding measurements outside native graph replay."""
    if not cfg.get("profile_encoding", False):
        return prepare()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    tick = time.perf_counter()
    result = prepare()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    ENCODING_PROFILE.append(
        dict(
            phase=context.phase,
            epoch=context.epoch,
            component=name,
            images=len(context.sample_ids),
            seconds=time.perf_counter() - tick,
        )
    )
    return result


def test_sensory(arrays, selected, cfg, device):
    """Restore manuscript CPU RNG states, including time-major batch ordering."""
    selected = np.asarray(selected)
    batch = cfg["test_batch_size"]
    if not len(selected):
        raise ValueError("Empty test encoding batch")
    start = int(selected[0]) // batch * batch
    stop = min(start + batch, len(arrays["features"]))
    if not len(selected) or np.any(selected < start) or np.any(selected >= stop):
        raise ValueError("Test encoding must stay inside one manuscript batch")
    gen = torch.Generator().set_state(
        torch.from_numpy(arrays["test_rng_states"][start // batch].copy())
    )
    images = torch.from_numpy(arrays["features"][start:stop].copy()).float() / 255
    drive = sim.encode_images_poisson(
        images, cfg["steps"], cfg["dt_ms"], cfg["input_rate_hz"], generator=gen
    )
    return drive[:, selected - start].to(device)


def encode_native(
    arrays, selected, *, dt_ms, channels, config, seed, context, device="cpu"
):
    cfg = config["recipe"]
    indices = np.asarray(context.sample_ids)
    if cfg.get("encoding_method") in {"torch_device_v1", "test_protocol_v1"}:
        coordinate = (
            {"epoch": context.epoch + 1}
            if context.phase == "train"
            else {
                "draw": cfg.get("final_training_draw", 0)
                if context.phase == "inference"
                else context.draw_seed
            }
        )
        events, conductance, pending = profile_preparation(
            cfg,
            context,
            "artificial",
            device,
            lambda: artificial_device(
                arrays[generator_key(cfg)][selected],
                arrays["amplitude"][selected],
                indices,
                cfg,
                device,
                counts=dataset_event_counts(arrays, cfg, selected),
                **coordinate,
            ),
        )
        return sim.PreparedBatch(
            {
                "drive": profile_preparation(
                    cfg,
                    context,
                    "sensory",
                    device,
                    lambda: (
                        test_sensory(arrays, selected, cfg, device)
                        if cfg["encoding_method"] == "test_protocol_v1"
                        else sensory_device(
                            arrays["features"][selected], indices, cfg, device
                        )
                    ),
                ),
                "artificial": events,
            },
            sim.PresentationState(
                signature=config["signature"],
                conductances={"artificial_to_E": conductance},
                input_histories={"artificial": pending},
                provenance={
                    "policy": "private_gaba_only",
                    "history_steps": cfg["inhibition_prehistory_steps"],
                    "encoding_method": cfg["encoding_method"],
                },
            ),
        )
    drive = np.stack(
        [
            sensory(arrays["features"][row] / np.float32(255), index, cfg)
            for row, index in zip(selected, indices, strict=True)
        ],
        axis=1,
    )
    coordinate = (
        {"epoch": context.epoch + 1}
        if context.phase == "train"
        else {
            "draw": cfg.get("final_training_draw", 0)
            if context.phase == "inference"
            else context.draw_seed
        }
    )
    events = artificial(
        arrays[generator_key(cfg)][selected],
        arrays["amplitude"][selected],
        indices,
        cfg,
        counts=dataset_event_counts(arrays, cfg, selected),
        **coordinate,
    )
    history = cfg["inhibition_prehistory_steps"]
    conductance = (
        filtered(events[:history], cfg)[-1].astype(np.float32)
        if history
        else np.zeros((len(indices), cfg["n_e"]), dtype=np.float32)
    )
    return sim.PreparedBatch(
        {
            "drive": torch.from_numpy(drive),
            "artificial": torch.from_numpy(events[history:]),
        },
        sim.PresentationState(
            signature=config["signature"],
            conductances={"artificial_to_E": torch.from_numpy(conductance)},
            input_histories={
                "artificial": torch.from_numpy(
                    events[history - 1 : history]
                    if history
                    else np.zeros_like(events[:1])
                )
            },
            provenance={"policy": "private_gaba_only", "history_steps": history},
        ),
    )


def performance(cfg, *, calibration=False):
    return sim.Performance(
        compile_mode=cfg["compile_mode"],
        precision=precision.POLICY,
    )


def parameter_file(bundle, parameters, cfg, destination):
    """Adapt the pinned legacy weight names to a native inference checkpoint."""
    built = sim.build(
        bundle=bundle,
        seed=cfg["seed"],
        device=cfg["device"],
        performance=performance(cfg),
    )
    if set(built.model.parameter_map()) != set(parameters):
        raise ValueError("Unexpected native parameter membership")
    with torch.no_grad():
        for name, value in built.model.parameter_map().items():
            value.copy_(torch.as_tensor(parameters[name], device=value.device))
    torch.save(built.model.state_dict(), destination)


def dataset_encoder(bundle, cfg):
    name = "pinglab.exp171/v1"
    registered = next(
        (row for row in extensions.definitions("encoder") if row.name == name), None
    )
    if registered is None:
        extensions.register_encoder(name, encode_native)
    elif registered.function is not encode_native:
        raise ValueError(
            f"Encoder definition already belongs to another function: {name}"
        )
    keys = (
        "inhibition_method",
        "encoding_method",
        "target_events_per_source",
        "steps",
        "n_input",
        "n_e",
        "dt_ms",
        "tau_gaba_ms",
        "input_rate_hz",
        "inhibition_prehistory_steps",
        "sensory_seed",
        "training_seed",
        "validation_seed",
        "final_training_draw",
        "profile_encoding",
    )
    if cfg.get("encoding_method") == "test_protocol_v1":
        keys += ("test_batch_size",)
    return sim.DatasetEncoder(
        "custom",
        definition=name,
        rng_policy="sample_v1",
        duration_ms=cfg["duration_ms"],
        config={
            "recipe": {
                key: cfg.get(key, False) if key == "profile_encoding" else cfg[key]
                for key in keys
            },
            "signature": sim.runtime_state_signature(sim.plan_graph(bundle.graph)),
        },
    )


def dataset_binding(path, encoder, split, positions):
    return sim.DatasetSnapshotBinding(
        path,
        "drive",
        "exp171-mnist",
        split,
        encoder,
        target_id="digit",
        sample_ids_key="ids",
        sample_indices=tuple(positions),
    )


def calibrate_dataset(
    bundle, checkpoint, pixels, indices, cfg, snapshot, timing=None, drive_encoder=None
):
    rows, i_counts = [], []
    model = None
    pending = deque()
    batch = cfg["calibration_batch_size"]
    timing = timing if timing is not None else {}
    timing.update(teacher_batches=[], fit_seconds=[], pipeline_wait_seconds=0.0)

    def fit_image(index, trace, count):
        tick = time.perf_counter()
        kwargs = (
            {"event_count": int(count)}
            if cfg["inhibition_method"] == recipe.TEACHER_COUNT_METHOD
            else {}
        )
        values = calibrate(trace.astype(np.float64), cfg, index, **kwargs)
        return values, time.perf_counter() - tick

    def collect():
        tick = time.perf_counter()
        for future in pending.popleft():
            values, seconds = future.result()
            rows.append(values)
            timing["fit_seconds"].append(seconds)
        timing["pipeline_wait_seconds"] += time.perf_counter() - tick
        print(f"calibration {len(rows)}/{len(indices)}", flush=True)

    with ThreadPoolExecutor(max_workers=cfg["threads"]) as pool:
        for start in range(0, len(indices), batch):
            if len(pending) >= cfg["calibration_inflight_batches"]:
                collect()
            tick = time.perf_counter()
            ids = indices[start : start + batch]
            drive = (
                drive_encoder(pixels[ids], ids, start)
                if drive_encoder
                else (
                    sensory_device(pixels[ids], ids, cfg, cfg["device"])
                    if cfg.get("encoding_method") == "torch_device_v1"
                    else torch.from_numpy(
                        np.stack(
                            [
                                sensory(pixels[index] / np.float32(255), index, cfg)
                                for index in ids
                            ],
                            axis=1,
                        )
                    )
                )
            )
            if model is None:
                result = precision.native(
                    sim.simulate,
                    bundle=bundle,
                    checkpoint=checkpoint,
                    input_bindings=[sim.DenseArrayBinding("drive", drive)],
                    seed=cfg["seed"],
                    device=cfg["device"],
                    performance=performance(cfg, calibration=True),
                    snapshot=sim.SnapshotSpec(snapshot, stage="start"),
                    diagnostics=False,
                    retain_parameters=False,
                    retain_final_state=False,
                    retain_runtime_state=False,
                )
                model = result.model
            else:
                result = precision.forward(
                    model,
                    {"drive": drive},
                    diagnostics=False,
                    retain_parameters=False,
                    retain_final_state=False,
                    retain_runtime_state=False,
                    batch_offset=start,
                )
            conductance = result.outputs["g_ping"].detach().cpu().numpy()
            counts = result.outputs["i_count"].detach().cpu().numpy()
            timing["teacher_batches"].append(
                dict(
                    images=len(ids),
                    first_image=start,
                    seconds=time.perf_counter() - tick,
                    scope="encoding, teacher execution and output transfer; first batch includes load/snapshot",
                )
            )
            if (
                counts.shape != (len(ids), cfg["n_i"])
                or not np.isfinite(counts).all()
                or np.any(counts < 0)
                or np.any(counts > cfg["steps"])
                or not np.equal(counts, np.rint(counts)).all()
            ):
                raise ValueError("Invalid teacher inhibitory spike counts")
            i_counts.append(counts.astype(np.int32))
            per_image_count = (
                teacher_event_counts(counts, cfg)
                if cfg["inhibition_method"] == recipe.TEACHER_COUNT_METHOD
                else np.zeros(len(ids), dtype=np.int32)
            )
            pending.append(
                [
                    pool.submit(fit_image, index, trace, count)
                    for index, trace, count in zip(
                        ids,
                        np.moveaxis(conductance, 1, 0),
                        per_image_count,
                        strict=True,
                    )
                ]
            )
        while pending:
            collect()
    counts = np.concatenate(i_counts)
    return [np.stack(column) for column in zip(*rows, strict=True)] + [
        counts,
        counts.astype(np.float32) / (cfg["duration_ms"] / 1000),
    ]


def evaluate_test_inputs(identity, run_id=None):
    """Evaluate frozen final students; PING runs only to calibrate their input."""
    started = time.perf_counter()
    package = resolve(
        ROOT / "experiments", identity, experiment=recipe.SLUG, stage="analyse"
    )
    spec = json.loads(package.file("test-inputs.json").read_text())
    protocol = recipe.test_configuration()
    if spec["protocol"] != protocol:
        raise ValueError("Unsupported test protocol")
    device = os.environ.get("SNNLAB_DEVICE", "cpu")
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    dataset = MNIST(
        root=os.environ.get("PINGLAB_DATASET_CACHE", "/tmp/mnist"),
        train=False,
        download=True,
    )
    pixels = dataset.data.numpy().reshape(-1, 784)
    labels = dataset.targets.numpy().astype(np.int64)
    if pixels.shape != (10000, 784) or labels.shape != (10000,):
        raise ValueError("Expected untouched official MNIST test partition")
    from experiments.exp180.code.dataset import test_indices

    indices = test_indices(protocol)
    configuration = dict(
        protocol=protocol,
        checkpoint_role="final_epoch",
        device=device,
        dataset_sha256=dict(pixels=digest(pixels), labels=digest(labels)),
        training_runs=[c["training"] for c in spec["cases"]],
    )
    cases = []
    with component(
        ROOT,
        recipe.SLUG,
        "compute",
        inputs={"test_inputs": package},
        configuration=configuration,
        operation="test-final-checkpoints",
        run_id=run_id,
    ) as run:
        np.savez_compressed(
            run.export / "test-subset.npz",
            indices=indices,
            labels=labels[indices],
            features=pixels[indices],
        )
        snapshot_stages = {}
        for case in spec["cases"]:
            label = case["label"]
            out = run.export / label
            out.mkdir()
            cfg = dict(
                case["configuration"],
                device=device,
                threads=threads,
                precision="highest",
                compile_mode="default" if device == "cuda" else None,
                calibration_batch_size=protocol["batch_size"],
                profile_encoding=False,
                encoding_method="test_protocol_v1",
                test_batch_size=protocol["batch_size"],
                validation_seed=protocol["inhibition_seed"],
                final_training_draw=0,
            )
            if cfg["inhibition_method"] != recipe.POISSON_METHOD:
                raise ValueError(
                    "Endpoint evaluation requires the Poisson-trained students"
                )
            teacher = lang.load_bundle(
                package.restore_bundle(
                    label + "/teacher.bundle", run.scratch / label / "teacher.bundle"
                )
            )
            student = lang.load_bundle(
                package.restore_bundle(
                    label + "/network.bundle", run.scratch / label / "network.bundle"
                )
            )
            teacher.write(out / "teacher.bundle", visualise=False)
            student.write(out / "network.bundle", visualise=False)
            if not cases:
                teacher.visualise(run.export / "teacher-circuit.svg", view="circuit")
                student.visualise(run.export / "network-circuit.svg", view="circuit")
            teacher_state = sim.NetworkSnapshot.read(
                package.restore_bundle(
                    label + "/teacher/start", run.scratch / label / "teacher/start"
                ),
                parameters=True,
            ).load_parameters()
            teacher_checkpoint = run.scratch / label / "teacher.pt"
            parameter_file(teacher, teacher_state, cfg, teacher_checkpoint)
            final_path = package.restore_bundle(
                label + "/final.checkpoint", run.scratch / label / "final.checkpoint"
            )
            final = sim.load_training_checkpoint(final_path)
            if final.data_state["epoch"] != case["configuration"]["epochs"]:
                raise ValueError("Test weights must be the final training epoch")
            states, hashes = [], []
            gen = torch.Generator().manual_seed(protocol["encoder_seed"])

            def encode(
                images, ids, start, *, states=states, gen=gen, cfg=cfg, hashes=hashes
            ):
                states.append(gen.get_state().numpy().copy())
                drive = sim.encode_images_poisson(
                    torch.from_numpy(images).float() / 255,
                    cfg["steps"],
                    cfg["dt_ms"],
                    cfg["input_rate_hz"],
                    generator=gen,
                )
                hashes.append(digest(drive.numpy()))
                return drive.to(device)

            timing = {}
            tick = time.perf_counter()
            rates, amplitude, mu, sd, _, _, error, i_counts, _ = calibrate_dataset(
                teacher,
                teacher_checkpoint,
                pixels,
                indices,
                cfg,
                out / "teacher/start",
                timing,
                drive_encoder=encode,
            )
            calibration_seconds = time.perf_counter() - tick
            dataset_path = out / "dataset.npz"
            np.savez_compressed(
                dataset_path,
                ids=indices,
                labels=labels[indices],
                features=pixels[indices],
                poisson_rate_hz=rates,
                amplitude=amplitude,
                test_rng_states=np.stack(states),
            )
            np.savez_compressed(
                out / "calibration.npz",
                target_mean=mu,
                target_sd=sd,
                max_relative_sd_error=error,
                teacher_i_spike_count=i_counts,
            )
            encoder = dataset_encoder(student, cfg)
            tick = time.perf_counter()
            with torch.no_grad():
                evaluated = precision.native(
                    sim.simulate,
                    bundle=student,
                    checkpoint=final_path,
                    input_bindings=[
                        dataset_binding(
                            dataset_path, encoder, "test", range(len(indices))
                        )
                    ],
                    batch_size=protocol["batch_size"],
                    seed=protocol["encoder_seed"],
                    device=device,
                    performance=performance(cfg),
                    snapshot=sim.SnapshotSpec(out / "student/start", stage="start"),
                    diagnostics=False,
                    retain_parameters=False,
                    retain_final_state=False,
                    retain_runtime_state=False,
                )
            scores = evaluated.outputs["scores"].detach().cpu().float().numpy()
            counts = evaluated.outputs["e_count"].detach().cpu().float().numpy()
            np.savez_compressed(
                out / "measurements.npz", scores=scores, e_counts=counts
            )
            summary = dict(
                label=label,
                target_hz=cfg["rate_target_hz"],
                training=case["training"],
                checkpoint_epoch=final.data_state["epoch"],
                samples=len(indices),
                correct=int((scores.argmax(-1) == labels[indices]).sum()),
                accuracy_pct=float(100 * (scores.argmax(-1) == labels[indices]).mean()),
                e_rate_hz=float(counts.mean() / (cfg["duration_ms"] / 1000)),
                sensory_sha256=hashes,
                calibration_seconds=calibration_seconds,
                evaluation_seconds=time.perf_counter() - tick,
                performance=evaluated.metrics["performance"],
            )
            cases.append(summary)
            snapshot_stages.update(
                {label + "/teacher": ["start"], label + "/student": ["start"]}
            )
            print(
                f"test {label}: {summary['accuracy_pct']:.2f}%, {summary['e_rate_hz']:.3f} Hz",
                flush=True,
            )
            del evaluated, final
        write_json(
            run.export / "test-results.json", dict(protocol=protocol, cases=cases)
        )
        run.details["scientific_artifacts"] = {"snapshot_stages": snapshot_stages}
        run.details["execution"].update(
            no_simulation=False, elapsed_seconds=time.perf_counter() - started
        )
    return run.run_id


def encode_matched_input(
    arrays, selected, *, dt_ms, channels, config, seed, context, device="cpu"
):
    """Replay paired sensory inputs and their per-rate private-GABA initial conditions."""
    selected = np.asarray(selected)
    return sim.PreparedBatch(
        {
            "drive": torch.from_numpy(
                arrays["drive"][selected].transpose(1, 0, 2).copy()
            ).to(device),
            "artificial": torch.from_numpy(
                arrays["artificial"][selected].transpose(1, 0, 2).copy()
            ).to(device),
        },
        sim.PresentationState(
            signature=config["signature"],
            conductances={
                "artificial_to_E": torch.from_numpy(
                    arrays["conductance"][selected].copy()
                ).to(device)
            },
            input_histories={
                "artificial": torch.from_numpy(
                    arrays["pending"][selected][None].copy()
                ).to(device)
            },
            provenance=dict(
                policy="private_gaba_only", history_steps=config["history_steps"]
            ),
        ),
    )


def compute_matched_input(training_id, baseline_id, run_id=None):
    """Correct the illustrative parent raster and response curves on one shared image."""
    started = time.perf_counter()
    training = resolve(
        ROOT / "experiments", training_id, experiment="exp022", stage="compute"
    )
    baseline = resolve(
        ROOT / "experiments", baseline_id, experiment="exp025", stage="analyse"
    )
    matched = recipe.matched_input_configuration(training_id, baseline_id)
    torch.set_num_threads(matched["threads"])
    cfg = {
        **training.details["execution"]["configuration"],
        "device": "cpu",
        "threads": matched["threads"],
        "compile_mode": None,
        "precision": "highest",
        "matched_input": matched,
    }
    if (
        cfg["inhibition_method"] != recipe.POISSON_METHOD
        or cfg["rate_target_hz"] is not None
    ):
        raise ValueError("Matched raster requires the unpenalised Poisson student")
    doc = json.loads(baseline.file("results.json").read_text())
    dynamics = doc["dynamics"]
    with np.load(baseline.file("stimulus.npz")) as z:
        drive = torch.from_numpy(z["drive"].astype(np.float32))
        image = z["image"].copy()
        image_id = int(z["image_index"])
        rates = z["input_rates_hz"].copy()
    anchor = int(np.flatnonzero(rates == matched["baseline_rate_hz"])[0])
    sensory_hash = digest(drive[:, anchor].numpy().astype(bool))
    if sensory_hash != dynamics["anchor_input_sha256"]:
        raise ValueError("Shared sensory anchor differs")
    cfg["matched_input"] = {
        **matched,
        "image_index": image_id,
        "digit": 0,
        "input_rates_hz": rates.tolist(),
        "anchor_input_sha256": sensory_hash,
    }
    with component(
        ROOT,
        "exp171",
        "compute",
        inputs=dict(training=training, baseline_analysis=baseline),
        configuration=cfg,
        operation="matched-image-dynamics",
        run_id=run_id,
    ) as run:
        selected = sim.load_training_checkpoint(
            training.restore_bundle(
                "best.checkpoint", run.scratch / "selected.checkpoint"
            )
        )
        teacher_parameters = sim.NetworkSnapshot.read(
            training.restore_bundle("teacher/start", run.scratch / "teacher-start"),
            parameters=True,
        ).load_parameters()
        teacher = recipe.author_network(cfg, teacher=True)
        teacher.write(run.export / "teacher.bundle", visualise=False)
        teacher.visualise(run.export / "teacher-circuit.svg", view="circuit")
        teacher_checkpoint = run.scratch / "teacher.pt"
        parameter_file(teacher, teacher_parameters, cfg, teacher_checkpoint)
        tick = time.perf_counter()
        with torch.inference_mode():
            observed = precision.native(
                sim.simulate,
                bundle=teacher,
                checkpoint=teacher_checkpoint,
                input_bindings=[sim.DenseArrayBinding("drive", drive)],
                seed=cfg["seed"],
                device="cpu",
                diagnostics=False,
                performance=performance(cfg),
                snapshot=sim.SnapshotSpec(
                    run.export / "teacher" / "start", stage="start", parameters=True
                ),
                retain_parameters=False,
                retain_final_state=False,
                retain_runtime_state=False,
            )
        target = observed.outputs["g_ping"].cpu().numpy()
        fitted = [
            poisson_parameters(target[:, row].astype(np.float64), cfg)
            for row in range(len(rates))
        ]
        poisson_rate = np.stack([fit[0] for fit in fitted])
        amplitude = np.stack([fit[1] for fit in fitted])
        events, conductance, pending = poisson_device(
            poisson_rate,
            amplitude,
            np.full(len(rates), image_id),
            cfg,
            "cpu",
            draw=0,
            retain_history=True,
        )
        history = cfg["inhibition_prehistory_steps"]
        event_counts = np.rint(
            events.numpy() / np.where(amplitude > 0, amplitude, 1)[None]
        ).astype(np.uint32)
        private = events[history:].numpy()
        cfg["matched_input"]["selected_epoch"] = int(selected.data_state["epoch"])
        checkpoint_meta = json.loads(
            (run.scratch / "selected.checkpoint" / "manifest.json").read_text()
        )
        write_json(
            run.export / "selected-checkpoint-source.json",
            dict(
                source_run=training.run_id,
                manifest=checkpoint_meta,
                tensors_sha256=file_sha256(
                    run.scratch / "selected.checkpoint" / "tensors.npz"
                ),
            ),
        )
        student = recipe.author_network(cfg, record_spikes=True)
        student.write(run.export / "network.bundle", visualise=False)
        student.visualise(run.export / "network-circuit.svg", view="circuit")
        checkpoint = run.scratch / "student.pt"
        parameter_file(student, selected.parameters, cfg, checkpoint)
        n = len(rates)
        arrays_path = run.export / "matched-input.npz"
        np.savez_compressed(
            arrays_path,
            features=np.tile(image, (n, 1)),
            labels=np.zeros(n, np.int64),
            ids=np.arange(n),
            drive=drive.numpy().transpose(1, 0, 2).astype(bool),
            artificial=private.transpose(1, 0, 2),
            conductance=conductance.numpy(),
            pending=pending[0].numpy(),
        )
        extensions.register_encoder(
            "pinglab.exp171.matched-input/v1", encode_matched_input
        )
        encoder = sim.DatasetEncoder(
            "custom",
            definition="pinglab.exp171.matched-input/v1",
            duration_ms=cfg["duration_ms"],
            rng_policy="sample_v1",
            config=dict(
                signature=sim.runtime_state_signature(sim.plan_graph(student.graph)),
                history_steps=history,
            ),
        )
        with torch.inference_mode():
            replay = precision.native(
                sim.simulate,
                bundle=student,
                checkpoint=checkpoint,
                input_bindings=[
                    sim.DatasetSnapshotBinding(
                        path=arrays_path,
                        input_id="drive",
                        dataset_id="matched-digit-zero",
                        split="test",
                        encoder=encoder,
                        sample_ids_key="ids",
                        sample_indices=tuple(range(n)),
                    )
                ],
                batch_size=n,
                seed=cfg["seed"],
                device="cpu",
                diagnostics=False,
                performance=performance(cfg),
                snapshot=sim.SnapshotSpec(
                    run.export / "student" / "start", stage="start", parameters=True
                ),
                retain_parameters=False,
                retain_final_state=False,
                retain_runtime_state=False,
            )
        output = {
            key: value.detach().cpu().numpy() for key, value in replay.outputs.items()
        }
        if output["I_spikes"].any():
            raise ValueError("Artificial-I biological population must remain silent")
        if not np.array_equal(
            output["E_spikes"][:, anchor].sum(0), output["e_count"][anchor]
        ):
            raise ValueError("Recorded raster and response count disagree")
        rates_e = output["e_count"].mean(1) / (cfg["duration_ms"] / 1000)
        prediction = int(output["scores"][anchor].argmax())
        raster = dict(
            epoch=int(selected.data_state["epoch"]),
            batch_position=anchor,
            selection_policy="fixed_shared_digit_zero_image",
            original_index=image_id,
            label=0,
            predicted=prediction,
            validation_draw=0,
            checkpoint_selection="original best-validation checkpoint; fixed before matched-image evaluation",
            e_rate_hz=float(rates_e[anchor]),
            input_partition="official_mnist_test",
            input_rate_hz=25.0,
            shared_sensory_sha256=sensory_hash,
        )
        np.savez_compressed(
            run.export / "raster.npz",
            E_spikes=output["E_spikes"][:, anchor].astype(bool),
            I_spikes=output["I_spikes"][:, anchor].astype(bool),
            artificial_events=event_counts[history:, anchor],
            prehistory_events=event_counts[:history, anchor],
            sensory_packed=np.packbits(drive[:, anchor].numpy().astype(bool), axis=0),
            g_artificial=output["g_artificial"][:, anchor],
        )
        np.savez_compressed(
            run.export / "matched-counts.npz",
            e=output["e_count"],
            artificial=event_counts[history:].sum(axis=0, dtype=np.uint64),
            input_rates_hz=rates,
        )
        np.savez_compressed(
            run.export / "matched-calibration.npz",
            poisson_rate_hz=poisson_rate,
            amplitude=amplitude,
            teacher_conductance=target,
        )
        write_json(run.export / "raster.json", raster)
        write_json(
            run.export / "matched-dynamics.json",
            dict(
                schema="exp171.matched-dynamics/v1",
                configuration=cfg["matched_input"],
                raster=raster,
                e_rate_hz=rates_e.tolist(),
                artificial_event_rate_hz=(
                    event_counts[history:].sum(axis=(0, 2), dtype=np.float64)
                    / cfg["n_e"]
                    / (cfg["duration_ms"] / 1000)
                ).tolist(),
                simulation_seconds=time.perf_counter() - tick,
            ),
        )
        run.details["scientific_artifacts"] = {
            "snapshot_stages": {"teacher": ["start"], "student": ["start"]}
        }
        run.details["execution"].update(
            no_training=True, elapsed_seconds=time.perf_counter() - started
        )
    print(run.run_id, flush=True)
    return run.run_id
