"""Training layout and integrity checks shared by the exp022 and exp180 rerun."""

import hashlib
import os
from pathlib import Path

from experiments.recordings import file_sha256
from libraries.atomic import load_json

TRAINING_FOLDERS = {f"TR-{i:02}": f"tr{i:02}" for i in range(1, 8)}
TRAINING_SEEDS = (42, 43, 44)
TR02_TARGETS = (None, 25.0, 10.0, 5.0, 2.5, 1.0)
VALIDATION_DRAW_SEEDS = (20260415, 20260416, 20260417)


def validation_protocol():
    """Fixed draw IDs. SNNLab derives two streams for each validation batch."""
    return dict(
        schema="exp022.validation/v2",
        count=len(VALIDATION_DRAW_SEEDS),
        draw_seeds=list(VALIDATION_DRAW_SEEDS),
        encoder="rate_poisson",
        rng_policy="batch_v1",
        root_seed=0,
        epoch=0,
        aggregation_unit="validation_sample_then_encoder_draw",
        checkpoint_selection="minimum_mean_cross_entropy; tie maximum_mean_accuracy; tie earliest_epoch",
    )


def validate_draws(draws, *, native=False):
    """Archived banks used two explicit seed lists. Native banks use draw IDs."""
    if isinstance(draws, dict):
        if draws == validation_protocol():
            return
        if not native and "schema" not in draws and "draw_seeds" not in draws:
            if (
                draws.get("count") == 3
                and draws.get("encoder_seeds") == list(VALIDATION_DRAW_SEEDS)
                and draws.get("input_rate_seeds") == [20270415, 20270416, 20270417]
            ):
                return
    raise ValueError("Invalid validation encoder-draw contract")


def tr02_name(model, target, seed):
    """Keep the original scientific identifier independent of the output path."""
    label = "off" if target is None else "rt" + f"{target:g}".replace(".", "p") + "hz"
    return f"{model}__{label}__seed{seed}"


def paired_name(run_id, model, target, seed):
    """TR-01 and the unpenalised TR-02 condition have distinct parents."""
    if run_id == "TR-01" and target is None:
        return f"{model}__canonical__seed{seed}"
    if run_id == "TR-02" and target in TR02_TARGETS:
        return tr02_name(model, target, seed)
    raise ValueError(f"Unknown student condition for {run_id}: {target}")


def student_parent_run(bank):
    """Keep the original checkpoint identity through extension and optional replay."""
    if "tr01_extension" in bank.details:
        source = bank.details["tr01_extension"]["source_run"]
        if bank.details["inputs"].get("parent_bank") != {"run_id": source}:
            raise ValueError("Inconsistent TR-01 parent bank")
        return source
    return bank.details.get("digit_zero_off", {}).get("parent_run", bank.run_id)


def _seed_directory(folder, condition, model, seed):
    return f"{folder}/{condition}/{model}/seeds/{seed}"


def tr02_directory(model, target, seed):
    label = "no-penalty" if target is None else f"{target:g}hz"
    return _seed_directory("tr02", label, model, seed)


def student_conditions(*, include_tr01=False):
    conditions = {
        tr02_name("coba_artificial", target, seed): (target, seed)
        for target in TR02_TARGETS
        for seed in TRAINING_SEEDS
    }
    if include_tr01:
        for seed in TRAINING_SEEDS:
            conditions[paired_name("TR-01", "coba_artificial", None, seed)] = (
                None,
                seed,
            )
    return conditions


def _base_directory(cell):
    """Derive a readable condition from the same settings used for training."""
    name = cell["name"]
    folder = TRAINING_FOLDERS.get(cell["training_run_id"])
    settings = cell["settings"]
    seed = settings["seed"]
    if type(seed) is not int or seed not in TRAINING_SEEDS:
        raise ValueError(f"Invalid exp022 training seed: {seed}")

    # COBA and PING share an executor. The scientific ID distinguishes the models.
    model = "coba" if name.startswith("coba__") else "ping"
    if folder == "tr01":
        condition = "full-mnist"
        stem = f"{model}__canonical"
    elif folder == "tr02":
        target = settings["fr_reg_upper_target_hz"] or None
        if target not in TR02_TARGETS or name != tr02_name(model, target, seed):
            raise ValueError(f"Invalid TR-02 parent: {name}")
        return tr02_directory(model, target, seed)
    elif folder == "tr03":
        value = f"{settings['tau_gaba_ms']:g}"
        condition = f"tau-gaba-{value}ms"
        stem = "ping__tg" + value.replace(".", "p")
    elif folder == "tr04":
        value = f"{settings['dt']:g}"
        condition = f"dt-{value}ms"
        stem = "ping__dt" + value.replace(".", "p")
    elif folder == "tr05":
        stem = name.removesuffix(f"__seed{seed}")
        if stem not in (
            "frozen_ping",
            "trainable_ping_init",
            "trainable_zero_init",
            "trainable_small_init",
        ):
            raise ValueError(f"Invalid TR-05 condition: {name}")
        condition = stem.replace("_", "-")
    elif folder == "tr06":
        condition = "variable-rate"
        stem = "ping__variable_rate"
    elif folder == "tr07":
        value = f"{settings['w_in'][0]:g}"
        condition = f"w-in-{value}"
        stem = "ping__low_w_in__win" + value.replace(".", "p")
    else:
        raise ValueError(f"Unknown training run for {name}")
    if name != f"{stem}__seed{seed}":
        raise ValueError(f"Training cell and settings disagree: {name}")
    return _seed_directory(folder, condition, model, seed)


def training_paths(definition):
    """Index all models and probes by their original scientific names."""
    paths = {}
    seeds = {}
    for cell in definition["cells"]:
        name = cell["name"]
        if name in paths:
            raise ValueError(f"Duplicate exp022 training cell: {name}")
        seed = cell["settings"]["seed"]
        paths[name] = _base_directory(cell)
        seeds.setdefault(Path(paths[name]).parent, set()).add(seed)
        if seed == 42:
            paths[f"snapshots/{name}"] = f"{paths[name]}/probe"
    if len(seeds) != 34 or any(s != set(TRAINING_SEEDS) for s in seeds.values()):
        raise ValueError("Incomplete exp022 condition and seed grid")
    expected = student_conditions(
        include_tr01=definition.get("schema") == "exp022.recipe/v10"
    )
    students = definition["students"]
    registered = {c["name"]: (c["rate_target_hz"], c["seed"]) for c in students}
    if len(students) != len(expected) or registered != expected:
        raise ValueError("Incomplete TR-02 target and seed grid or TR-01 student set")
    for cell in students:
        name = cell["name"]
        target, seed = expected[name]
        run_id = cell["training_run_id"]
        if name != paired_name(run_id, "coba_artificial", target, seed) or any(
            paired_name(run_id, kind, target, seed) not in paths
            for kind in ("ping", "coba")
        ):
            raise ValueError(f"Missing or mismatched parent for {name}")
        paths[f"students/{name}"] = (
            _seed_directory("tr01", "full-mnist", "artificial-i", seed)
            if run_id == "TR-01"
            else tr02_directory("artificial-i", target, seed)
        )
    return paths


def training_digest(compute, *, files=None):
    """Hash the complete compute payload before writing its own metadata."""
    if {p.name for p in compute.glob("tr[0-9]*")} != set(TRAINING_FOLDERS.values()):
        raise ValueError("Expected exp022 folders tr01 through tr07")
    if not all((compute / name).is_dir() for name in TRAINING_FOLDERS.values()):
        raise ValueError("Invalid exp022 training folder")
    return tree_digest(compute, exclude=("run.json", "details.json"), files=files)


def verify_training_stage(bank):
    """Check the recorded layout and bytes before consuming or extending a bank."""
    paths = training_paths(bank.details["execution"]["configuration"])
    if "digit_zero_off" in bank.details:
        paths["student-zero-off.npz"] = (
            tr02_directory("artificial-i", None, 42) + "/student-zero-off.npz"
        )
    if bank.details.get("unit_paths") != paths:
        raise ValueError("Unexpected exp022 training folders")
    actual = set(bank.directory.glob("tr??/*/*/seeds/*"))
    expected = {
        bank.directory / p for p in paths.values() if Path(p).parent.name == "seeds"
    }
    if actual != expected or not all(p.is_dir() for p in expected):
        raise ValueError("Missing or unexpected exp022 seed directory")
    probes = {
        bank.directory / p for k, p in paths.items() if k.startswith("snapshots/")
    }
    if set(bank.directory.glob("tr??/*/*/seeds/*/probe")) != probes or not all(
        p.is_dir() for p in probes
    ):
        raise ValueError("Missing or unexpected exp022 diagnostic probe")
    retention = bank.details.get("retention")
    files = {} if retention is not None else None
    digest = training_digest(bank.directory, files=files)
    if bank.details.get("payload_sha256") != digest:
        raise ValueError("Changed or incomplete exp022 bank")
    if retention is not None:
        files.pop("integrity.json", None)
        if (
            retention.get("schema") != "exp022.portable/v1"
            or retention.get("payload_bytes")
            != sum(row["bytes"] for row in files.values())
            or load_json(bank.file("integrity.json"))
            != dict(schema="exp022.integrity/v1", files=files)
        ):
            raise ValueError("Portable exp022 inventory mismatch")
    return digest


def tree_digest(root, *, exclude=(), files=None):
    """Bind relative paths and file content, including native checkpoint bundles."""
    digest = hashlib.sha256()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Missing evidence directory: {root}")
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"Symlink in evidence: {path}")
        if path.is_file() and name not in exclude:
            sha = file_sha256(path)
            if files is not None:
                files[name] = dict(bytes=path.stat().st_size, sha256=sha)
            digest.update(name.encode() + b"\0" + bytes.fromhex(sha))
    return digest.hexdigest()


def verify_backup(repo, experiment):
    """Check independent copies before a full rerun may replace existing results."""
    current = repo / "experiments" / experiment / "data/live"
    if not current.exists():
        return
    location = os.environ.get("PINGLAB_RERUN_BACKUP")
    if not location:
        raise ValueError(
            "Set PINGLAB_RERUN_BACKUP to a verified copy of the experiment directories"
        )
    backup = Path(location).resolve()
    originals = repo.resolve() / "experiments"
    if backup.is_relative_to(originals):
        raise ValueError("Keep the rerun backup outside the experiment directories")
    required = ["exp180/data/live", "exp180/article/assets", "exp180/slides/assets"]
    if experiment == "exp022":
        required.append("exp022/data/live")
    for rel in required:
        src, dst = originals / rel, backup / rel
        if not dst.resolve().is_relative_to(backup) or tree_digest(src) != tree_digest(
            dst
        ):
            raise ValueError(f"Missing or different backup for {rel}")
        for path in src.rglob("*"):
            if path.is_file() and path.samefile(dst / path.relative_to(src)):
                raise ValueError(f"Backup shares a file with {path}")
    for rel in (
        "compute/details.json",
        "analyse/coordinates.json",
        "analyse/arrays.npz",
    ):
        if not (backup / "exp180/data/live" / rel).is_file():
            raise ValueError(f"Missing original exp180 evidence: {rel}")
    for target in ("article", "slides"):
        for i in range(1, 6):
            if not (
                backup / f"exp180/{target}/assets/figures/figure_grid_{i}.svg"
            ).is_file():
                raise ValueError(f"Missing {target} figure {i}")


def selected_checkpoint(root):
    """Resolve the selected role only when an explicit, verified alias exists."""
    best = root / "best.checkpoint"
    marker = root / "selected-checkpoint.json"
    if not marker.is_file():
        return best
    final = root / "final.checkpoint"
    selected = final / "selected"
    pin = load_json(marker)
    if (
        best.exists()
        or pin.get("source") != "final.checkpoint/selected"
        or pin.get("sha256") != tree_digest(selected)
        or load_json(final / "manifest.json")["selection_metadata"][
            "best_manifest_digest"
        ]
        != "sha256:" + file_sha256(selected / "manifest.json")
    ):
        raise ValueError("Invalid selected student checkpoint reference")
    return selected


def require_student_results(root, execution, cfg, target, seed, run_id="TR-02"):
    from libraries import scientific_precision as precision

    if (
        cfg.get("training_run_id") != run_id
        or cfg.get("training_family")
        != (
            "canonical_artificial_inhibition"
            if run_id == "TR-01"
            else "artificial_inhibition"
        )
        or cfg["rate_target_hz"] != target
        or cfg["precision"] != precision.POLICY
        or cfg["seed"] != seed
        or any(
            cfg[k + "_cell"] != paired_name(run_id, k, target, seed)
            for k in ("coba", "ping")
        )
        or cfg["epochs"] != 10
    ):
        raise ValueError(f"Unexpected {run_id} student configuration")
    precision.require_cuda_report(execution["precision"])
    metrics = load_json(root / "native-metrics.json")
    selected = metrics["selection_record"]["epoch"]
    if run_id == "TR-01":
        counts = metrics["batch_counts"]
        requested = metrics["performance"]["requested"]
        if (
            (cfg["train_images"], cfg["validation_images"]) != (54000, 6000)
            or cfg["rate_penalty"] != 0
            or cfg["batch_size"] != 256
            or cfg["microbatch_size"] is not None
            or cfg["compile_mode"] != "default"
            or requested["compile_mode"] != "default"
            or requested["cuda_graphs"] != "auto"
            or requested["precision"] != precision.POLICY
            or cfg["validation_draws"] != 3
            or cfg["inhibition_method"] != "poisson_moment_matched_v1"
            or counts["effective_batch_size"] != 256
            or counts["microbatch_size"] != 256
            or counts["examples"] != 540000
            or counts["optimizer_updates"] != 2110
            or counts["microbatches"] != 2110
            or [e["epoch"] for e in metrics["epochs"]] != list(range(11))
        ):
            raise ValueError("Incomplete full-MNIST student protocol")
    graph = load_json(root / "network.bundle/manifest.json")["graph_digest"]
    teacher = load_json(root / "teacher.bundle/manifest.json")["graph_digest"]
    if (
        not 0 <= selected <= 10
        or load_json(root / "teacher/start/snapshot.json")["graph_digest"] != teacher
    ):
        raise ValueError("Invalid teacher or selected student epoch")
    for role, epoch in (("final", 10), ("best", selected)):
        folder = (
            selected_checkpoint(root) if role == "best" else root / "final.checkpoint"
        )
        manifest = load_json(folder / "manifest.json")
        if (
            manifest["data_state"]["epoch"] != epoch
            or manifest["graph_digest"] != graph
            or not (folder / "tensors.npz").is_file()
        ):
            raise ValueError(f"Invalid {role} student checkpoint")
