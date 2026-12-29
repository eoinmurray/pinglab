"""Select exp022 training by TR, set, model and seed.

List tasks without a GPU, run a selection in a frozen working bank, or
train the full bank sequentially. Only a complete bank can be published.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import copy
import json
import math
import os
import platform
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from snnlab import extensions, sim
from snnlab.lang import duration_steps
from snnlab.sim import load_dataset, resolve_device
from torchvision.datasets import MNIST

from experiments.exp022.code import evidence, recipe
from experiments.exp022.code.custom import observations
from experiments.exp022.code.custom import preflight as checks
from libraries.hpc import concurrent_compute
from libraries.hpc.provenance import write_json_atomic


def add_selectors(parser):
    group = parser.add_argument_group("Training selection")
    group.add_argument("--tr", help="Training run, e.g. tr02 or TR-02")
    group.add_argument(
        "--set", dest="condition", help="Folder name, e.g. 1hz or 1hz/ping"
    )
    group.add_argument("--model", choices=("ping", "coba", "artificial-i"))
    group.add_argument("--seed", type=int, choices=recipe.TRAINING_SEEDS)


def selected_tasks(args):
    """Return scientific names and eventual output paths in training order."""
    tr, condition, model, seed = (
        getattr(args, key, None) for key in ("tr", "condition", "model", "seed")
    )
    if tr is not None:
        tr = tr.lower().replace("tr-", "tr", 1)
    if condition is not None and "/" in condition:
        if model is not None:
            raise ValueError("Specify the model in --set or --model only once")
        condition, model = condition.split("/", 1)
    grid = recipe.training_grid(recipe.configuration())
    tasks = {
        name: path
        for (folder, label, kind, number), (name, path) in grid.items()
        if (tr is None or tr == folder)
        and (condition is None or condition == label)
        and (model is None or model == kind)
        and (seed is None or seed == number)
    }
    if not tasks:
        raise ValueError("No matching exp022 training tasks. Check compute.py --list")
    return tasks


def has_selection(args):
    return any(
        getattr(args, key, None) is not None
        for key in ("tr", "condition", "model", "seed")
    )


def production_runtime(cache):
    """Use the same cache, device request and thread count when freezing and running."""
    if not (Path(cache) / "MNIST").is_dir():
        raise ValueError("exp022 requires a populated MNIST cache")
    os.environ.update(
        PINGLAB_DEVICE="cuda",
        SNNLAB_DEVICE="cuda",
        OMP_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        PINGLAB_DATASET_CACHE=str(cache),
    )
    torch.set_num_threads(8)


def run_selected(path, tasks):
    """Run on an allocated GPU, using the same isolated workers as Slurm."""
    path = path.resolve()
    manifest = evidence.checked_bank_manifest(path)
    if manifest["selection"]["tier"] != "all":
        raise ValueError("Selected tasks require a complete shared bank manifest")
    students = {s["name"]: s for s in manifest["students"] if s["name"] in tasks}
    evidence.require_parents(manifest, students.values(), tasks)
    for name in tasks:
        cmd = evidence.bank_worker_command(path, name, student=name in students)
        subprocess.run(cmd, cwd=evidence.REPO, check=True)


def train_sequential(run):
    """Run each base sweep and its dependent training before the next TR."""
    bank = run.export / "cells"
    definition = run.details["execution"]["configuration"]
    student_runs = {student["training_run_id"] for student in definition["students"]}
    for run_id in recipe.TRAINING_RUNS:
        for cell in definition["cells"]:
            if cell["training_run_id"] == run_id:
                train_cell(cell, bank / cell["name"])
        if run_id in student_runs:
            train_students(run, bank, run_id)


def preflight(*, output, mnist_cache, quick=False):
    """Run isolated two-epoch checks on one allocated A100."""
    return checks.run(Path(output), Path(mnist_cache), quick=quick)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    evidence.require_production_mode()
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"{key}  {value}" for key, value in recipe.TRAINING_RUNS.items()
        ),
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--list", action="store_true", help="Show matching model paths without running"
    )
    modes.add_argument(
        "--bank",
        type=Path,
        metavar="MANIFEST",
        help="Run selected tasks in a shared working bank",
    )
    modes.add_argument(
        "--full",
        action="store_true",
        help="Train and publish the complete bank sequentially",
    )
    modes.add_argument(
        "--preflight",
        type=Path,
        metavar="OUTPUT",
        help="Run the nine isolated A100 checks in a fresh directory",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Check three short MNIST splits in one process with --preflight",
    )
    parser.add_argument("--mnist-cache", type=Path, help="Preflight MNIST cache")
    modes.add_argument("--bank-create", type=Path, metavar="ROOT")
    for action in ("status", "list", "validate", "finalize"):
        modes.add_argument(f"--bank-{action}", type=Path, metavar="MANIFEST")
    add_selectors(parser)
    # Local and Slurm launchers pass one frozen task to a fresh process.
    parser.add_argument("--bank-train-cell", metavar="NAME", help=argparse.SUPPRESS)
    parser.add_argument("--bank-train-student", metavar="NAME", help=argparse.SUPPRESS)
    listing = parser.add_argument_group("Working bank listing")
    listing.add_argument("--tier", choices=(*recipe.RESOURCE_TIERS, "student"))
    listing.add_argument("--retry-only", action="store_true")
    if not argv:
        parser.print_help()
        return
    args = parser.parse_args(argv)
    if (args.quick or args.mnist_cache) and not args.preflight:
        parser.error("--quick and --mnist-cache require --preflight")
    if (args.tier or args.retry_only) and not args.bank_list:
        parser.error("--tier and --retry-only require --bank-list")
    student = args.bank_train_student is not None
    if student or args.bank_train_cell is not None:
        if student and args.bank_train_cell is not None:
            parser.error("Choose one base model or one student per worker")
        if not args.bank or has_selection(args):
            parser.error("A single worker requires --bank without selection filters")
        name = args.bank_train_student if student else args.bank_train_cell
        production_runtime(os.environ.get("PINGLAB_DATASET_CACHE", "/tmp/mnist"))
        checks.require_report(gpu=True)
        return _train_bank_cell(args.bank, name, student=student)
    if has_selection(args) and not (args.list or args.bank):
        parser.error("Use --list or --bank for a selection")
    if args.bank and not has_selection(args):
        parser.error("Specify a TR, set, model or seed for --bank")
    if args.preflight:
        if not args.mnist_cache:
            parser.error("--preflight requires --mnist-cache")
        print(
            preflight(
                output=args.preflight, mnist_cache=args.mnist_cache, quick=args.quick
            )
        )
        return
    if args.list or args.bank:
        try:
            tasks = selected_tasks(args)
        except ValueError as exc:
            parser.error(str(exc))
        if args.list:
            print("\n".join(tasks.values()))
            return
    production_runtime(os.environ.get("PINGLAB_DATASET_CACHE", "/tmp/mnist"))
    if args.full or args.bank:
        checks.require_report(gpu=True)
    if args.bank:
        run_selected(args.bank, tasks)
        return
    if not args.full:
        _handle_bank_cli(args)
        return
    evidence.verify_backup(evidence.REPO, recipe.SLUG)
    if not torch.cuda.is_available():
        raise RuntimeError("The full exp022 rerun requires CUDA")
    with evidence.bank_stage(recipe.configuration()) as run:
        train_sequential(run)
    print(run.run_id)


# TR-01 through TR-06 — base model training


def execution_device():
    requested = os.environ.get("PINGLAB_DEVICE", "auto")
    device = torch.device(resolve_device(requested))
    if requested.startswith("cuda") and device.type != "cuda":
        raise RuntimeError("exp022 requires the requested CUDA device")
    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError("exp022 requires FP32")
    return device


def base_performance(device, *, dt_ms):
    """Compile on CUDA and let SNNLab capture eligible repeated shapes."""
    cuda = torch.device(device).type == "cuda"
    return sim.Performance(
        compile_mode="default" if cuda else None,
        cuda_graphs="auto" if cuda else "off",
        precision=concurrent_compute.PRECISION,
        fused_optimizer="off",
        # At 4,000 steps each prefetched FP32 input costs another 2.99 GiB.
        dataset_prefetch=0 if dt_ms == 0.05 else 1,
    )


def parameter_file(bundle, parameters, destination, *, seed, device, performance):
    """Build a temporary inference checkpoint for the receiving graph."""
    built = sim.build(bundle=bundle, seed=seed, device=device, performance=performance)
    target = built.model.parameter_map()
    if set(target) != set(parameters):
        raise ValueError("Unexpected native parameter membership")
    with torch.no_grad():
        for name, value in target.items():
            source = torch.as_tensor(parameters[name], device=value.device)
            if value.shape != source.shape or value.dtype != source.dtype:
                raise ValueError(f"Different shape or precision for {name}")
            value.copy_(source)
    torch.save(built.model.state_dict(), destination)


def load_mnist():
    # SNNLab 0.36 reads this fixed path. The frozen manifest and the student
    # loader use the explicit cache shared across compute nodes.
    cache = Path(os.environ.get("PINGLAB_DATASET_CACHE", "/tmp/mnist"))
    if cache.resolve() != Path("/tmp/mnist").resolve():
        raise ValueError(f"SNNLab requires /tmp/mnist to point to {cache}")
    return load_dataset("mnist")


def initial_draws(training):
    """Ordered CPU weight draws, including unused zero recurrence.

    Keep the generator position for the two feedback matrices.
    """
    generator = torch.Generator().manual_seed(training["seed"])
    n_in, n_e, n_i, n_out = (
        training[k] for k in ("n_in", "n_hidden", "n_inh", "n_out")
    )

    def normal(shape, mean, sd, zero=0, scale=True):
        value = (
            torch.randn(*shape, generator=generator).mul_(sd).add_(mean).clamp_(min=0)
        )
        if zero:
            value *= (torch.rand(*shape, generator=generator) > zero).float()
            value /= 1 - zero
        return value / shape[0] if scale else value

    mean, sd = training["w_in"]
    external = normal((n_in, n_e), mean, sd, training["w_in_initial_zero_fraction"])
    readout = normal(
        (n_e, n_out),
        training["readout_w_init_mean"],
        training["readout_w_init_std"],
        scale=False,
    )
    normal((n_e, n_e), 0, 0)
    strength = training["ei_strength"]
    ei = normal((n_e, n_i), strength, strength * 0.1)
    ie_strength = strength * training["ei_ratio"]
    ie = normal((n_i, n_e), ie_strength, ie_strength * 0.1)
    normal((n_i, n_i), 0, 0)
    return {
        "input_to_E.weight": external,
        "readout_projection.weight": readout,
        "E_to_I.weight": ei,
        "I_to_E.weight": ie,
    }


def dataset_bindings(scratch, cfg):
    """Match load_dataset(split=True) while preserving the original MNIST row IDs."""
    pixels, labels = load_mnist()
    if pixels.shape != (recipe.MNIST_TRAIN_SAMPLES, cfg["n_in"]) or labels.shape != (
        len(pixels),
    ):
        raise ValueError("Invalid official MNIST training partition")
    train, validation = recipe.mnist_indices(labels, cfg["max_samples"])
    cfg["dataset_split"] = {
        "source_train_partition": "official_mnist_train",
        "source_test_partition": "official_mnist_test",
        "validation_fraction": recipe.VALIDATION_FRACTION,
        "split_seed": recipe.SPLIT_SEED,
        "optimizer_train_samples": len(train),
        "validation_samples": len(validation),
        "official_test_samples": recipe.MNIST_TEST_SAMPLES,
        "checkpoint_selection_partition": "validation",
        "official_test_used_during_training": False,
        "train_ids_sha256": evidence.array_digest(train.astype("<i8")),
        "validation_ids_sha256": evidence.array_digest(validation.astype("<i8")),
    }

    def binding(split, indices, root):
        path = scratch / f"{split}.npz"
        np.savez(path, features=pixels[indices], labels=labels[indices], ids=indices)
        rates = (
            {"rates_hz": cfg["input_rates"]}
            if cfg["input_rates"]
            else {"max_rate_hz": cfg["input_rate"]}
        )
        encoder = sim.DatasetEncoder(
            "rate_poisson",
            duration_ms=cfg["realized_presentation_duration_ms"],
            seed=root,
            rng_policy="batch_v1",
            **rates,
        )
        return sim.DatasetSnapshotBinding(
            path,
            "drive",
            "mnist",
            split,
            encoder,
            target_id="digit",
            sample_ids_key="ids",
        )

    return (
        binding("train", train, cfg["seed"]),
        binding("validation", validation, cfg["validation_encoder_draws"]["root_seed"]),
    )


def train_native(bundle, initial, bindings, cfg, directory, *, audit=None):
    def report(epoch):
        concurrent_compute.check_precision()
        ce = epoch.validation.cross_entropies[observations.OBJECTIVE]
        print(
            f"{cfg['training_cell_name']} epoch {epoch.epoch}/{epoch.total_epochs}: "
            f"CE={ce:g}, accuracy={100 * epoch.validation.accuracy:g}",
            flush=True,
        )

    training, validation = bindings
    return concurrent_compute.native(
        sim.train,
        bundle=bundle,
        weights=sim.WeightInitialization(initial),
        seed=cfg["seed"],
        device=cfg["device"],
        diagnostics=False,
        performance=base_performance(cfg["device"], dt_ms=cfg["dt"]),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        # SNNLab 0.36 disables training graph replay for gradient accumulation.
        batching=sim.Batching(order="shuffle", remainder="keep"),
        input_bindings=(training,),
        validation=sim.ValidationSpec(
            input_bindings=(validation,),
            encoding_seeds=recipe.VALIDATION_DRAW_SEEDS,
        ),
        metrics=sim.TrainingMetrics(initial=(), test="none", update_history=True),
        checkpoint_selection=sim.CheckpointSelection(
            metric=sim.SelectionMetric("cross_entropy", direction="min"),
            tie_break=(sim.SelectionMetric("accuracy", direction="max"),),
            include_initial=False,
        ),
        observations=observations.epoch_observations()
        if audit is None
        else audit.observations(),
        training_timing=audit is not None,
        on_epoch_end=report,
        snapshot=sim.SnapshotSpec(directory / "training/end", stage="end"),
        retain_final_state=False,
        retain_runtime_state=False,
    )


def require_batch_schedule(cfg, counts):
    """Check SNNLab's completed updates, including a short final batch."""
    batch = cfg["batch_size"]
    examples = cfg["dataset_split"]["optimizer_train_samples"]
    updates = cfg["epochs"] * math.ceil(examples / batch)
    if (
        counts["effective_batch_size"] != batch
        or counts["microbatch_size"] != batch
        or counts["examples"] != cfg["epochs"] * examples
        or counts["optimizer_updates"] != updates
        or counts["microbatches"] != updates
    ):
        raise ValueError("Native training changed the requested batch schedule")


@concurrent_compute.highest_precision()
@torch.compiler.config.patch(recompile_limit=recipe.COMPILER_RECOMPILE_LIMIT)
def train_cell(cell, directory, *, audit=None):
    """Train one base network and retain two separately authenticated weight roles."""
    directory = Path(directory)
    evidence.require_writable_root(directory)
    directory.mkdir(parents=True, exist_ok=False)
    cfg = copy.deepcopy(cell["settings"])
    environment = evidence.execution_identity()
    device = execution_device()
    bundle = recipe.author_network(cfg)
    evidence.save_bundle(bundle, directory / "training/network.bundle")
    initial = initial_draws(cfg)
    steps = duration_steps(cfg["t_ms"], cfg["dt"])
    cfg.update(
        training_run_id=cell["training_run_id"],
        training_cell_name=cell["name"],
        execution_digest=evidence.manifest_hash(environment),
        compiler_recompile_limit=torch.compiler.config.recompile_limit,
        mode="train",
        executor="snnlab.sim.train",
        graph_digest=bundle.manifest["graph_digest"],
        precision=concurrent_compute.PRECISION,
        microbatch_size=None,
        realized_presentation_duration_ms=steps * cfg["dt"],
        device=str(device),
        validation_encoder_draws=recipe.validation_protocol(),
    )
    with tempfile.TemporaryDirectory(prefix="exp022-mnist-") as scratch:
        bindings = dataset_bindings(Path(scratch), cfg)
        write_json_atomic(directory / "config.json", cfg)
        started = perf_counter()
        result = train_native(bundle, initial, bindings, cfg, directory, audit=audit)
        if audit is not None:
            audit.record(result.metrics, cfg)
    counts = result.metrics["batch_counts"]
    require_batch_schedule(cfg, counts)
    history = observations.history(result, cfg)
    best_epoch = result.selected_checkpoint.data_state["epoch"]
    selected = evidence.export_tensors(result.selected_checkpoint.parameters, cfg)
    final = evidence.export_tensors(result.parameters, cfg)
    evidence.save_bundle(bundle, directory / "best-validation/network.bundle")
    evidence.save_selected_snapshot(result, directory / "best-validation")
    checkpoints = evidence.save_checkpoints(
        directory,
        best_epoch=best_epoch,
        selected=selected,
        epochs=cfg["epochs"],
        final=final,
    )
    write_json_atomic(
        directory / "metrics.json",
        {
            "config": cfg,
            "epochs": history,
            "best_epoch": best_epoch,
            "precision": concurrent_compute.precision_report(),
            "performance": result.metrics["performance"],
            "checkpoints": checkpoints,
            "protocol": {
                "training": result.metrics["execution_protocol"]["batch_encoding"],
                "validation": result.metrics["validation_protocol"]["batch_encoding"],
                "batching": {
                    "order": "shuffle",
                    "remainder": "keep",
                    "batch_size": cfg["batch_size"],
                },
                "batch_counts": counts,
                "rng_policy": "batch_v1",
                "epoch_index_origin": 0,
                "fused_optimizer": "off",
                "nonfinite_gradient": "error",
                "trainable": result.metrics["trainable_parameters"],
                "selection_policy": result.metrics["checkpoint_selection"]["policy"],
                "selection_values": result.metrics["selection_record"]["values"],
            },
            "environment": {
                "versions": environment["versions"],
                "dataset_files": environment["dataset_files"],
                "runtime": environment["runtime"],
                "hardware": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else platform.machine(),
            },
            "total_elapsed_s": perf_counter() - started,
            "training_run_id": cell["training_run_id"],
            "training_cell_name": cell["name"],
        },
    )


# TR-01 and TR-02 — matched artificial inhibition and COBA fine-tuning


def _train_student(student, bank, directory, scratch):
    """Run the same two-parent adaptation in serial and Slurm execution."""
    target, seed = student["rate_target_hz"], student["seed"]
    pins = evidence.parent_checkpoints(bank, student)
    directory.mkdir(parents=True)
    scratch.mkdir(parents=True)
    task = SimpleNamespace(export=directory, scratch=scratch, details={"execution": {}})
    cfg = train_student(
        task,
        bank,
        pins,
        rate_target_hz=target,
        seed=seed,
        training_run_id=student["training_run_id"],
    )
    evidence.require_student_results(
        directory,
        task.details["execution"],
        cfg,
        target,
        seed,
        student["training_run_id"],
    )
    return cfg, task.details


def train_students(run, parent_root, run_id):
    """Finish the adaptations registered for a sequential training run."""
    bank = evidence.TrainingBank(parent_root, {"id": run.run_id}, run.details)
    run.details.setdefault("students", {})
    run.details.setdefault("student_executions", {})
    students = run.details["execution"]["configuration"]["students"]
    for student in students:
        if student["training_run_id"] != run_id:
            continue
        key = student["name"]
        cfg, details = _train_student(
            student, bank, run.export / "students" / key, run.scratch / key
        )
        run.details["students"][key] = cfg
        run.details["student_executions"][key] = details


def source_indices(labels, run_id="TR-02"):
    return recipe.mnist_indices(labels, sum(recipe.student_split(run_id)))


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
    evidence.validate_poisson_parameters(rates, amplitude)
    if np.any(amplitude[active] <= 0):
        raise ValueError("Unrepresentable Poisson calibration")
    return rates, amplitude


def calibrate(target, cfg, original_index):
    recipe.require_poisson(cfg)
    rates, amplitude = poisson_parameters(target, cfg)
    mean, sd = evidence.poisson_expected_moments(rates, amplitude, cfg)
    mu, target_sd = target.mean(0), target.std(0)
    mean_error = evidence.relative_moment_error(mean, mu).max()
    sd_error = evidence.relative_moment_error(sd, target_sd).max()
    if not (mean_error <= 1e-6 and sd_error <= 1e-6):
        raise ValueError(f"Poisson expectation mismatch for image {original_index}")
    return rates, amplitude, float(mean_error), float(sd_error)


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


def artificial_device(
    parameters,
    amplitudes,
    indices,
    cfg,
    device,
    *,
    epoch=None,
    draw=None,
):
    """Prepare exact Poisson bin counts outside native graph replay."""
    recipe.require_poisson(cfg)
    domain, key = ("training", epoch) if epoch is not None else ("validation", draw)
    if key is None:
        raise ValueError("Explicit epoch or draw required")
    evidence.validate_poisson_parameters(parameters, amplitudes)
    steps, history, channels = (
        cfg["steps"],
        cfg["inhibition_prehistory_steps"],
        cfg["n_e"],
    )
    if parameters.shape != (len(indices), channels):
        raise ValueError("Poisson parameters do not match the image/channel batch")
    rates = torch.as_tensor(parameters, device=device, dtype=torch.float64)
    amplitude = torch.as_tensor(amplitudes, device=device, dtype=torch.float32)
    events = torch.zeros(
        (steps, len(indices), channels), device=device, dtype=torch.float32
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
        events[:, row] = raw[history:].float() * amplitude[row]
        if history:
            conductance[row] = (
                (raw[: history - 1] * decay_weights[:, None]).sum(0)
                * amplitude[row].double()
            ).float()
            pending[0, row] = raw[history - 1].float() * amplitude[row]
    return events, conductance, pending


def verify_changes(model, initial):
    changes = {}
    for name, value in model.parameter_map().items():
        changes[name] = float((value.detach().cpu() - initial[name]).abs().max())
        if not torch.isfinite(value).all() or (
            name not in recipe.ARTIFICIAL_TRAINABLE and changes[name] != 0
        ):
            raise ValueError("Nonfinite or changed frozen parameter")
    if any(changes[name] == 0 for name in recipe.ARTIFICIAL_TRAINABLE):
        raise ValueError("A trainable weight matrix did not change")


def encode_native(
    arrays, selected, *, dt_ms, channels, config, seed, context, device="cpu"
):
    cfg = config["recipe"]
    indices = np.asarray(context.sample_ids)
    coordinate = (
        {"epoch": context.epoch + 1}
        if context.phase == "train"
        else {"draw": context.draw_seed}
    )
    if cfg["encoding_method"] != "torch_device_v1":
        raise ValueError("Invalid encoding_method")
    events, conductance, pending = artificial_device(
        arrays["poisson_rate_hz"][selected],
        arrays["amplitude"][selected],
        indices,
        cfg,
        device,
        **coordinate,
    )
    drive = sensory_device(arrays["features"][selected], indices, cfg, device)
    return sim.PreparedBatch(
        {"drive": drive, "artificial": events},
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


def student_performance(cfg):
    return sim.Performance(
        compile_mode=cfg["compile_mode"],
        cuda_graphs="auto" if cfg["device"] == "cuda" else "off",
        precision=concurrent_compute.PRECISION,
    )


def student_parameter_file(bundle, parameters, cfg, destination):
    """Build the native teacher checkpoint from the matched PING weights."""
    parameter_file(
        bundle,
        parameters,
        destination,
        seed=cfg["seed"],
        device=cfg["device"],
        performance=student_performance(cfg),
    )


def dataset_encoder(bundle, cfg):
    name = "pinglab.exp022.artificial/v1"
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
    )
    return sim.DatasetEncoder(
        "custom",
        definition=name,
        rng_policy="sample_v1",
        duration_ms=cfg["duration_ms"],
        config={
            "recipe": {key: cfg[key] for key in keys},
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


def calibrate_dataset(bundle, checkpoint, pixels, indices, cfg, snapshot):
    """Fit each image before training. Only the aggregate errors and rates persist."""
    rows = []
    model = None
    pending = deque()
    batch = cfg["calibration_batch_size"]

    def fit_image(index, trace):
        return calibrate(trace.astype(np.float64), cfg, index)

    def collect():
        rows.extend(future.result() for future in pending.popleft())
        print(f"calibration {len(rows)}/{len(indices)}", flush=True)

    with ThreadPoolExecutor(max_workers=cfg["threads"]) as pool:
        for start in range(0, len(indices), batch):
            if len(pending) >= cfg["calibration_inflight_batches"]:
                collect()
            ids = indices[start : start + batch]
            drive = sensory_device(pixels[ids], ids, cfg, cfg["device"])
            if model is None:
                result = concurrent_compute.native(
                    sim.simulate,
                    bundle=bundle,
                    checkpoint=checkpoint,
                    input_bindings=[sim.DenseArrayBinding("drive", drive)],
                    seed=cfg["seed"],
                    device=cfg["device"],
                    performance=student_performance(cfg),
                    snapshot=sim.SnapshotSpec(snapshot, stage="start"),
                    diagnostics=False,
                    retain_parameters=False,
                    retain_final_state=False,
                    retain_runtime_state=False,
                )
                model = result.model
            else:
                result = concurrent_compute.forward(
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
            if (
                counts.shape != (len(ids), cfg["n_i"])
                or not np.isfinite(counts).all()
                or np.any(counts < 0)
                or np.any(counts > cfg["steps"])
                or not np.equal(counts, np.rint(counts)).all()
            ):
                raise ValueError("Invalid teacher inhibitory spike counts")
            pending.append(
                [
                    pool.submit(fit_image, index, trace)
                    for index, trace in zip(
                        ids, np.moveaxis(conductance, 1, 0), strict=True
                    )
                ]
            )
        while pending:
            collect()
    rates, amplitudes, mean_errors, sd_errors = zip(*rows, strict=True)
    rates, amplitudes = np.stack(rates), np.stack(amplitudes)
    if rates.shape != (len(indices), cfg["n_e"]):
        raise ValueError("Incomplete teacher calibration")
    summary = {
        "images": len(indices),
        "max_mean_error": max(mean_errors),
        "max_sd_error": max(sd_errors),
        "poisson_rate_hz": evidence.rate_summary(rates, cfg),
    }
    return rates, amplitudes, summary


@concurrent_compute.highest_precision()
@torch.compiler.config.patch(recompile_limit=recipe.COMPILER_RECOMPILE_LIMIT)
def train_student(
    run, bank, pins, *, rate_target_hz, seed, training_run_id="TR-02", audit=None
):
    """Fine-tune a COBA model with its same-target, same-seed PING teacher."""
    started = perf_counter()
    cfg = recipe.artificial_configuration(
        training_run_id=training_run_id,
        device="cuda",
        threads=8,
        compile_mode="auto",
        rate_target_hz=rate_target_hz,
        seed=seed,
        source_run=bank.run_id,
    )
    if (
        os.environ.get("SNNLAB_DEVICE", "cuda") != "cuda"
        or not torch.cuda.is_available()
    ):
        raise RuntimeError("Student fine-tuning requires CUDA")
    cfg["compiler_recompile_limit"] = torch.compiler.config.recompile_limit
    torch.set_num_threads(cfg["threads"])
    if audit is not None:
        cfg["epochs"] = checks.EPOCHS
    parameters = evidence.checked_parameters(
        cfg, bank, pins, preflight=audit is not None
    )
    dataset = MNIST(
        root=os.environ.get("PINGLAB_DATASET_CACHE", "/tmp/mnist"),
        train=True,
        download=False,
    )
    labels = dataset.targets.numpy().astype(np.int64)
    pixels = dataset.data.numpy().reshape(-1, cfg["n_input"])
    if (
        labels.shape != (recipe.MNIST_TRAIN_SAMPLES,)
        or pixels.shape != (len(labels), cfg["n_input"])
        or not np.isin(labels, range(cfg["n_output"])).all()
    ):
        raise ValueError("Expected the official MNIST training partition")
    train, validation = source_indices(labels, training_run_id)
    evidence.check_parent_split(cfg, train, validation)
    ids = np.concatenate((train, validation))
    cfg["dataset_sha256"] = {
        "pixels": evidence.array_digest(pixels),
        "labels": evidence.array_digest(labels),
    }
    bundle, teacher = (
        recipe.artificial_author_network(cfg),
        recipe.artificial_author_network(cfg, teacher=True),
    )
    evidence.save_bundle(bundle, run.export / "network.bundle")
    evidence.save_bundle(teacher, run.export / "teacher.bundle")
    teacher_weights = run.scratch / "teacher.pt"
    student_parameter_file(teacher, parameters["ping"], cfg, teacher_weights)
    tick = perf_counter()
    rates, amplitude, calibration = calibrate_dataset(
        teacher, teacher_weights, pixels, ids, cfg, run.export / "teacher" / "start"
    )
    calibration_seconds = perf_counter() - tick
    if audit is not None:
        audit.calibrated(calibration_seconds)
    path = run.scratch / "dataset.npz"
    np.savez(
        path,
        ids=ids,
        features=pixels[ids],
        labels=labels[ids],
        poisson_rate_hz=rates,
        amplitude=amplitude,
    )
    del rates, amplitude
    params = {
        **parameters["coba"],
        "artificial_to_E.weight": torch.ones(1, cfg["n_e"]),
    }
    encoder = dataset_encoder(bundle, cfg)
    training = dataset_binding(path, encoder, "train", range(len(train)))
    validation_binding = dataset_binding(
        path, encoder, "validation", range(len(train), len(ids))
    )
    result = concurrent_compute.native(
        sim.train,
        bundle=bundle,
        weights=sim.WeightInitialization(params),
        input_bindings=[training],
        validation=sim.ValidationSpec(
            input_bindings=[validation_binding],
            encoding_seeds=tuple(range(cfg["validation_draws"])),
        ),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        batching=sim.Batching(order="shuffle", microbatch_size=cfg["microbatch_size"]),
        seed=cfg["shuffle_seed"],
        device=cfg["device"],
        performance=student_performance(cfg),
        training_timing=True,
        diagnostics=False,
        metrics=sim.TrainingMetrics(
            train="none", test="none", update_history=audit is not None
        ),
        observations=sim.EpochObservations(population_rates=("E",))
        if audit is None
        else audit.observations(),
        checkpoint_selection=sim.CheckpointSelection(
            tie_break=(sim.SelectionMetric("accuracy", direction="max"),),
            include_initial=True,
        ),
        save_final_checkpoint=run.export / "final.checkpoint",
        save_selected_checkpoint=run.export / "best.checkpoint",
        snapshot=sim.SnapshotSpec(run.export / "training", stage="both"),
        retain_final_state=False,
        retain_runtime_state=False,
        on_epoch_end=lambda row: print(
            f"epoch {row.epoch}, updates {row.updates}", flush=True
        ),
    )
    if audit is not None:
        audit.record(result.metrics, cfg)
    verify_changes(result.model, params)
    counts = result.metrics["batch_counts"]
    if counts["optimizer_updates"] != cfg["epochs"] * int(
        np.ceil(len(train) / cfg["batch_size"])
    ) or counts["examples"] != cfg["epochs"] * len(train):
        raise ValueError("Native training did not complete the requested schedule")
    metrics = {
        key: result.metrics[key]
        for key in (
            "epochs",
            "batch_counts",
            "performance",
            "selection_record",
        )
    }
    metrics["calibration"] = calibration
    metrics["training_seconds"] = result.metrics["training_timing"]["total_s"]
    write_json_atomic(run.export / "native-metrics.json", metrics)
    evidence.save_selected_snapshot(result, run.export / "best-validation")
    path.unlink()
    run.details["execution"].update(
        hardware=torch.cuda.get_device_name(),
        elapsed_seconds=perf_counter() - started,
        calibration_seconds=calibration_seconds,
        precision=concurrent_compute.precision_report(),
    )
    return cfg


# Shared bank workers and collection


def _run_attempt(manifest, row, directory):
    name = row["name"]
    if row["resource_tier"] == "student":
        parents = Path(manifest["bank_root"]) / "cells"
        bank = evidence.TrainingBank(parents, {"id": manifest["compute_run_id"]}, {})
        with tempfile.TemporaryDirectory(dir=directory.parent) as scratch:
            cfg, details = _train_student(row, bank, directory, Path(scratch) / "work")
        write_json_atomic(
            directory / "student.json", {"configuration": cfg, "details": details}
        )
    else:
        train_cell(
            {
                "name": name,
                "training_run_id": row["training_run_id"],
                "settings": row["parameters"]["settings"],
            },
            directory,
        )


def _train_bank_cell(
    manifest_path: Path,
    name: str,
    *,
    student: bool = False,
) -> int:
    manifest = evidence.checked_bank_manifest(manifest_path)
    if student:
        rows = {r["name"]: r for r in evidence.student_rows(manifest)}
        row = rows[name]
        for parent in evidence.student_parents(row).values():
            evidence.completed_result(
                manifest, evidence.manifest_cell(manifest, parent)
            )
    else:
        row = evidence.manifest_cell(manifest, name)
    with evidence.model_attempt(manifest, row) as staged:
        if staged is not None:
            _run_attempt(manifest, row, staged)
    return 0


def _handle_bank_cli(args):
    if args.bank_create:
        print(evidence.create_bank(args.bank_create.resolve()))
        return
    manifest_path = (
        args.bank_status or args.bank_list or args.bank_validate or args.bank_finalize
    )
    manifest = evidence.checked_bank_manifest(manifest_path)
    if args.bank_validate:
        print(f"valid bank {manifest['bank_id']} {manifest['manifest_sha256']}")
        return
    if args.bank_finalize:
        print(evidence.finalize_parallel(manifest))
        return
    # Full validation belongs inside a Slurm allocation.
    status = evidence.summarize_status(manifest, load_checkpoint=False)
    if args.bank_list:
        cells = [
            cell
            for cell in evidence.bank_tasks(manifest)
            if args.tier in (None, "all") or cell["resource_tier"] == args.tier
        ]
        if args.retry_only:
            retry = set(status["retry_cells"])
            cells = [cell for cell in cells if cell["name"] in retry]
        print("\n".join(cell["name"] for cell in cells))
    else:
        print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
