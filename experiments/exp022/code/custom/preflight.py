"""One isolated A100 rehearsal. Never create a production bank or submit work."""

from __future__ import annotations

import gc
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from snnlab import sim

from experiments.exp022.code import evidence, recipe
from libraries.hpc import concurrent_compute
from libraries.hpc.provenance import (
    file_sha256,
    load_json,
    manifest_hash,
    write_json_atomic,
)

EPOCHS = 2
SCHEMA = "exp022.preflight/v1"
REPORT_ENV = "PINGLAB_PREFLIGHT_REPORT"
MODULE = "experiments.exp022.code.custom.preflight"


def cases(definition, *, quick=False):
    """Select the full-scale cases in dependency order, preserving production settings."""
    grid = recipe.training_grid(definition)
    selections = [
        (tr, condition, model)
        for tr, condition in (("tr01", "full-mnist"), ("tr02", "1hz"))
        for model in ("coba", "ping", "artificial-i")
    ] + [
        ("tr04", "dt-0.05ms", "ping"),
        ("tr05", "trainable-ping-init", "ping"),
        ("tr06", "variable-rate", "ping"),
    ]
    rows = {r["name"]: r for r in definition["cells"] + definition["students"]}
    if quick:
        # Measure the longest unroll first, before other CUDA graphs can accumulate.
        # Use the production pool: the second full validation batch exhausted memory.
        selected = [rows[grid["tr04", "dt-0.05ms", "ping", 42][0]]]
        for tr, condition, model, pool in (
            ("tr01", "full-mnist", "coba", 3680),
            ("tr02", "1hz", "ping", 4440),
        ):
            row = rows[grid[tr, condition, model, 42][0]]
            selected.append(dict(row, settings=dict(row["settings"], max_samples=pool)))
        return selected
    return [
        rows[grid[tr, condition, model, 42][0]] for tr, condition, model in selections
    ]


def require(label, observed, expected):
    if observed != expected:
        raise ValueError(f"{label}: expected {expected!r}, observed {observed!r}")


def identity():
    commit, dirty = evidence.git_identity(evidence.REPO)
    require("dirty checkout", dirty, False)
    lock = evidence.lock_identity(evidence.REPO)
    if not lock["sha256"]:
        raise ValueError("Missing uv.lock")
    runtime = evidence.execution_identity()
    return {
        "schema": SCHEMA,
        "commit": commit,
        "lock": lock,
        "python": platform.python_version(),
        "versions": runtime["versions"],
        "runtime": runtime["runtime"],
        "dataset_files": runtime["dataset_files"],
        "execution_sha256": manifest_hash(runtime),
        "recipe_sha256": manifest_hash(recipe.configuration()),
    }


def gpu_name():
    if not torch.cuda.is_available():
        raise ValueError("Expected an allocated A100, observed no CUDA device")
    name = torch.cuda.get_device_name()
    if "A100" not in name or "MIG" in name:
        raise ValueError(f"Expected a full A100, observed {name}")
    return name


def stage(row):
    if "settings" in row:
        return {"TR-01": "tr01", "TR-02": "parents"}.get(
            row["training_run_id"], "sweeps"
        )
    return "tr01_students" if row["training_run_id"] == "TR-01" else "students"


def limit_seconds(row):
    from experiments.exp022.code.custom.hpc import LIMITS

    hours, minutes, seconds = map(int, LIMITS[stage(row)][1].split(":"))
    return 3600 * hours + 60 * minutes + seconds


class BatchSizes:
    """SNNLab creates a fresh accumulator for each validation draw."""

    def __init__(self, _config):
        self.sizes = []

    def add(self, batch):
        self.sizes.append(batch.sample_count)

    def finish(self):
        return {"sizes": self.sizes}


def batches(samples):
    full, last = divmod(samples, recipe.BATCH_SIZE)
    return [recipe.BATCH_SIZE] * full + ([last] if last else [])


class Audit:
    def __init__(self, row):
        self.student = "settings" not in row
        self.fine = not self.student and row["settings"]["dt"] == 0.05
        self.recurrent = row["training_run_id"] == "TR-05"
        self.split = (
            recipe.student_split(row["training_run_id"])
            if self.student
            else recipe._split_sizes(row["settings"]["max_samples"])
        )
        if self.fine:
            require("0.05 ms production split", self.split, (6300, 700))
        self.data = {"calibration_seconds": 0.0}
        self.calibration_peak = 0

    def observations(self):
        return sim.EpochObservations(
            population_rates=("E",) if self.student else ("E", "I"),
            gradient_norms=("E_to_I.weight", "I_to_E.weight") if self.recurrent else (),
            global_gradient_norm=True,
            per_draw_validation=True,
            validation_observers={
                "batches": sim.ObservationReducer(BatchSizes, "exp022.validation-sizes")
            },
        )

    def calibrated(self, seconds):
        self.data["calibration_seconds"] = seconds
        # Native timing resets allocator peaks when fine-tuning starts.
        self.calibration_peak = torch.cuda.max_memory_reserved()

    def record(self, metrics, cfg):
        concurrent_compute.check_precision()
        require("compiler limit", cfg["compiler_recompile_limit"], 64)
        require(
            "precision", metrics["precision"], {"policy": "highest", "autocast": "off"}
        )
        require("epochs", cfg["epochs"], EPOCHS)
        training, validation = self.split
        per_epoch = len(batches(training))
        counts = metrics["batch_counts"]
        for key, value in {
            "examples": EPOCHS * training,
            "optimizer_updates": EPOCHS * per_epoch,
            "microbatches": EPOCHS * per_epoch,
            "effective_batch_size": 256,
            "microbatch_size": 256,
        }.items():
            require(key, counts[key], value)
        perf = metrics["performance"]
        resolved = perf["resolved"]
        replay = resolved["cuda_graphs"]
        self.data.update(replay=replay, fallbacks=perf.get("fallbacks", []))
        require("compilation", resolved["compile_mode"], "default")
        wrapper = resolved["compiler_wrapper"]
        self.data.update(
            dataset_prefetch=resolved["dataset_prefetch"],
            compiler_wrapper=wrapper,
            execution_paths=resolved["execution_paths"],
            compiler_recompile_limit=cfg["compiler_recompile_limit"],
        )
        if (
            wrapper["selected"] not in ("cpp", "python")
            or not resolved["execution_paths"]
        ):
            raise ValueError(f"Expected compiled CUDA execution, observed {resolved}")
        require("graph selection", replay["selected"], "cuda_graphs")
        if replay["replayed_updates"] < per_epoch:
            raise ValueError(
                f"Expected at least {per_epoch} replayed updates, observed {replay}"
            )
        draws = list(range(3)) if self.student else list(recipe.VALIDATION_DRAW_SEEDS)
        epochs = metrics["epochs"]
        require("epoch history", [e["epoch"] for e in epochs], [0, 1, 2])
        summaries = []
        for epoch in epochs if self.student else epochs[1:]:
            obs = epoch["observations"]
            require("fixed-image probes", obs["probes"], {})
            validation_obs = obs["validation"]
            observed = validation_obs["observer_draws"]
            require("draw seeds", [d["seed"] for d in observed], draws)
            for draw in observed:
                require(
                    "validation batches",
                    draw["observers"]["batches"]["values"]["sizes"],
                    batches(validation),
                )
            require(
                "draw samples",
                [d["sample_count"] for d in epoch["validation_draws"]],
                [validation] * 3,
            )
            for draw in epoch["validation_draws"]:
                if not math.isfinite(draw["loss"]):
                    raise ValueError(
                        f"Expected finite validation loss, observed {draw}"
                    )
            if not epoch["epoch"]:
                continue
            gradients = obs["gradients"]
            norm = gradients["global_pre_clip_l2_norm"]
            require("gradient updates", norm["updates"], per_epoch)
            require("gradient status", norm["status"], "ok")
            if not all(math.isfinite(norm[k]) for k in ("mean", "max")):
                raise ValueError(f"Expected finite gradients, observed {norm}")
            if self.recurrent:
                for name in ("E_to_I.weight", "I_to_E.weight"):
                    require(
                        name + " missing gradients",
                        gradients["missing_updates"][name],
                        0,
                    )
                    value = gradients["pre_clip_l2_norm"][name]
                    if not value or not 0 < value < math.inf:
                        raise ValueError(
                            f"Expected positive finite {name} gradient, observed {value}"
                        )
            updates = [u for u in metrics["updates"] if u["epoch"] == epoch["epoch"]]
            require(
                "training batches",
                [len(u["encoding"]["sample_indices"]) for u in updates],
                batches(training),
            )
            losses = [u["loss"] for u in updates]
            rates = validation_obs["population_rates_hz"]
            for population in ("E",) if self.student else ("E", "I"):
                if not 0 <= rates[population] < math.inf:
                    raise ValueError(f"Expected finite firing rate, observed {rates}")
            require("training losses", len(losses), per_epoch)
            if not all(map(math.isfinite, losses)):
                raise ValueError(
                    f"Expected finite training loss in epoch {epoch['epoch']}, observed {losses}"
                )
            summaries.append(
                {
                    "loss": sum(losses) / per_epoch,
                    "gradients": gradients,
                    "rates_hz": rates,
                    "validation_losses": [d["loss"] for d in epoch["validation_draws"]],
                }
            )
        times = [
            sum(v for k, v in e.items() if k.endswith("_s"))
            for e in metrics["training_timing"]["epochs"]
            if e["epoch"] in (1, 2)
        ]
        require("timed epochs", len(times), EPOCHS)
        self.data.update(
            epochs=summaries,
            epoch_seconds=times,
            updates_per_epoch=per_epoch,
            validation_draws=draws,
            validation_batches=batches(validation),
            last_training_batch=batches(training)[-1],
        )


def train_case(root, row, definition, audit):
    from experiments.exp022.code import compute

    name = row["name"]
    base = root / "cells"
    native = root / ("students" if audit.student else "cells") / name
    portable = root / "portable"
    if audit.student:
        bank = evidence.TrainingBank(base, {"id": "preflight-" + root.name}, {})
        parents = evidence.student_parents(row)
        pins = evidence.parent_checkpoints(bank, row)
        for kind, parent in parents.items():
            settings = load_json(base / parent / "config.json")
            expected = next(
                c["settings"] for c in definition["cells"] if c["name"] == parent
            )
            require(
                kind + " settings",
                {k: settings[k] for k in expected},
                dict(expected, epochs=EPOCHS),
            )
            require(kind + " identity", settings["training_cell_name"], parent)
            weights = evidence.checkpoint_tensors(
                base / parent / "weights_final.pth", settings
            )
            exported = load_json(portable / parent / "config.json")
            require(
                kind + " weights",
                evidence.parameter_digest(weights),
                exported["checkpoints"]["final_epoch"]["sha256"],
            )
        native.mkdir(parents=True)
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            run = SimpleNamespace(
                export=native, scratch=Path(scratch), details={"execution": {}}
            )
            cfg = compute.train_student(
                run,
                bank,
                pins,
                rate_target_hz=row["rate_target_hz"],
                seed=row["seed"],
                training_run_id=row["training_run_id"],
                audit=audit,
            )
        start = perf_counter()
        payload = evidence._student_payload(
            native,
            cfg,
            run.details["execution"],
            {k: portable / v for k, v in parents.items()},
        )
        audit.data["calibration"] = payload[0]["calibration"]
    else:
        cell = dict(row, settings=dict(row["settings"], epochs=EPOCHS))
        compute.train_cell(cell, native, audit=audit)
        start = perf_counter()
        payload = evidence._base_payload(native, cell)
    paths = recipe.training_paths(definition)
    key = "students/" + name if audit.student else name
    evidence._write_model(
        portable / name, evidence.model_identity(row, paths[key]), *payload
    )
    config = load_json(portable / name / "config.json")
    audit.data.update(
        export_seconds=perf_counter() - start,
        checkpoints=config["checkpoints"],
        execution=config["execution"],
        settings=config["settings"],
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_gpu_reserved_bytes=max(
            audit.calibration_peak, torch.cuda.max_memory_reserved()
        ),
        peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )


def check_root(root):
    root = root.resolve()
    if root.is_relative_to((evidence.REPO / "experiments").resolve()):
        raise ValueError("Preflight output must be outside experiments/")
    return root


def worker(root, name):
    from experiments.exp022.code import compute

    root = check_root(root)
    manifest = load_json(root / "manifest.json")
    compute.production_runtime(manifest["cache"])
    require("worker environment", identity(), manifest["identity"])
    require("GPU", gpu_name(), manifest["gpu"])
    definition = recipe.configuration()
    row = next(c for c in cases(definition) if c["name"] == name)
    measure(root, row, definition)


def measure(root, row, definition):
    name = row["name"]
    audit = Audit(row)
    torch.cuda.reset_peak_memory_stats()
    try:
        train_case(root, row, definition, audit)
    except Exception:
        audit.data.update(
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        write_json_atomic(root / f"{name}.partial.json", audit.data)
        raise
    write_json_atomic(root / f"{name}.json", audit.data)


def validate_measurements(row, metrics):
    audit = Audit(row)
    training, validation = audit.split
    if audit.fine:
        require("0.05 ms dataset prefetch", metrics["dataset_prefetch"], 0)
    require("training updates", metrics["updates_per_epoch"], len(batches(training)))
    require(
        "last training batch", metrics["last_training_batch"], batches(training)[-1]
    )
    require("validation batches", metrics["validation_batches"], batches(validation))
    require(
        "validation draws",
        metrics["validation_draws"],
        list(range(3)) if audit.student else list(recipe.VALIDATION_DRAW_SEEDS),
    )
    require("epoch summaries", len(metrics["epochs"]), EPOCHS)
    require("settings", metrics["settings"]["epochs"], EPOCHS)
    require(
        "checkpoint roles",
        sorted(metrics["checkpoints"]),
        ["best_validation", "final_epoch"],
    )
    require("final epoch", metrics["checkpoints"]["final_epoch"]["epoch"], EPOCHS)
    execution = metrics["execution"]
    evidence.require_cuda_report(execution["precision"])
    require("compiler limit", metrics["compiler_recompile_limit"], 64)
    if execution["cuda_graphs"]["replayed_updates"] < metrics["updates_per_epoch"]:
        raise ValueError("Insufficient CUDA graph replay")
    require("compile mode", execution["compile_mode"], "default")
    require("graph selection", execution["cuda_graphs"]["selected"], "cuda_graphs")
    fields = [
        "peak_gpu_allocated_bytes",
        "peak_gpu_reserved_bytes",
        "peak_host_bytes",
        "export_seconds",
    ]
    if audit.student:
        fields.append("calibration_seconds")
        evidence.student_calibration(metrics, metrics["settings"])
    for key in fields:
        if not 0 < metrics[key] < math.inf:
            raise ValueError(f"Expected positive {key}, observed {metrics[key]}")


def estimate(row, elapsed, times):
    require("epoch count", len(times), EPOCHS)
    if not all(0 < t < math.inf for t in (elapsed, *times)) or sum(times) > elapsed:
        raise ValueError(
            f"Expected positive epoch times within {elapsed}s, observed {times}"
        )
    epochs = row["settings"]["epochs"] if "settings" in row else row["epochs"]
    return elapsed + (epochs - EPOCHS) * times[1]


def run(output, mnist_cache, *, quick=False):
    from experiments.exp022.code import compute

    root = check_root(output)
    root.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "cases": {}}
    path = root / "report.json"
    try:
        compute.production_runtime(mnist_cache)
        require("MNIST cache link", Path("/tmp/mnist").resolve(), mnist_cache.resolve())
        definition = recipe.configuration()
        selected = cases(definition, quick=quick)
        manifest = {
            "identity": identity(),
            "gpu": gpu_name(),
            "cache": str(mnist_cache.resolve()),
            "cases": selected,
            "mode": "quick" if quick else "full",
            "overrides": {"epochs": EPOCHS}
            if quick
            else {"epochs": EPOCHS, "parent_epoch": EPOCHS},
        }
        write_json_atomic(root / "manifest.json", manifest)
        report["manifest_sha256"] = file_sha256(root / "manifest.json")
        for row in selected:
            name = row["name"]
            if quick:
                gc.collect()
                torch.cuda.empty_cache()
                print(f"Checking {name}", flush=True)
                start = perf_counter()
                measure(root, row, definition)
                elapsed = perf_counter() - start
                metrics = load_json(root / f"{name}.json")
                validate_measurements(row, metrics)
                report["cases"][name] = {
                    "passed": True,
                    "elapsed_seconds": elapsed,
                    "metrics": metrics,
                }
                write_json_atomic(path, report)
                continue
            log = root / f"{name}.log"
            result = {"log": log.name, "passed": False}
            report["cases"][name] = result
            write_json_atomic(path, report)
            start = perf_counter()
            with log.open("x") as stream:
                proc = subprocess.run(
                    [evidence.python_executable(), "-B", "-m", MODULE, str(root), name],
                    cwd=evidence.REPO,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            elapsed = perf_counter() - start
            if proc.returncode:
                tail = log.read_text(errors="replace").strip().splitlines()
                result["error"] = f"Expected exit 0, observed {proc.returncode}: " + (
                    tail[-1] if tail else "no output"
                )
                continue
            metrics = load_json(root / f"{name}.json")
            validate_measurements(row, metrics)
            seconds = estimate(row, elapsed, metrics["epoch_seconds"])
            limit = limit_seconds(row)
            result.update(
                metrics=metrics,
                elapsed_seconds=elapsed,
                estimate_seconds=seconds,
                limit_seconds=limit,
                passed=seconds <= limit,
            )
            if seconds > limit:
                result["error"] = (
                    f"Expected at most {limit}s, observed estimate {seconds:.1f}s"
                )
        report["passed"] = all(r["passed"] for r in report["cases"].values())
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write_json_atomic(path, report)
    if not report["passed"]:
        raise RuntimeError(f"Preflight failed. See {path}")
    write_json_atomic(root / "passed.json", {"sha256": file_sha256(path)})
    return path


def report_reference():
    path = os.environ.get(REPORT_ENV)
    if not path:
        return None
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_sha256(path)}


def require_report(*, reference=..., gpu=False):
    """Validate the frozen rehearsal before any live submission or training."""
    if reference is ...:
        reference = report_reference()
    if not reference:
        raise ValueError(
            f"Set {REPORT_ENV} to a passing preflight report before training"
        )
    path = Path(reference["path"])
    root = path.parent
    require("report checksum", file_sha256(path), reference["sha256"])
    require(
        "passing receipt",
        load_json(root / "passed.json"),
        {"sha256": reference["sha256"]},
    )
    report = load_json(path)
    require("preflight", report["passed"], True)
    require(
        "manifest checksum",
        file_sha256(root / "manifest.json"),
        report["manifest_sha256"],
    )
    manifest = load_json(root / "manifest.json")
    require("preflight environment", identity(), manifest["identity"])

    if gpu:
        require("GPU", gpu_name(), manifest["gpu"])
    quick = manifest["mode"] == "quick"
    require("preflight mode", manifest["mode"], "quick" if quick else "full")
    require(
        "overrides",
        manifest["overrides"],
        {"epochs": EPOCHS} if quick else {"epochs": EPOCHS, "parent_epoch": EPOCHS},
    )
    rows = cases(recipe.configuration(), quick=quick)
    require("case definitions", manifest["cases"], rows)
    require("case names", sorted(report["cases"]), sorted(row["name"] for row in rows))
    for row in rows:
        name = row["name"]
        result = report["cases"][name]
        require(name, result["passed"], True)
        metrics = load_json(root / f"{name}.json")
        require(name + " measurements", result["metrics"], metrics)
        validate_measurements(row, metrics)
        if quick:
            require(
                "quick settings",
                metrics["settings"],
                dict(row["settings"], epochs=EPOCHS),
            )
            continue
        seconds = estimate(row, result["elapsed_seconds"], metrics["epoch_seconds"])
        require(name + " estimate", result["estimate_seconds"], seconds)
        require(name + " limit", result["limit_seconds"], limit_seconds(row))
        if seconds > limit_seconds(row):
            raise ValueError(f"{name} exceeds its allocation")


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
