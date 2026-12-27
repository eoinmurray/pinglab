"""One immutable selection of exp022 data, shared by every exp180 task."""

import hashlib

from experiments.exp180.code import recipe
from experiments.exp180.code.custom.checkpoints import (
    diagnostic_provenance,
    public_provenance,
    resolve_checkpoint,
)
from experiments.recordings import Recording, file_sha256
from libraries.atomic import load_json
from libraries.rerun_evidence import (
    TR02_TARGETS,
    paired_name,
    require_student_results,
    student_conditions,
    student_parent_run,
    tree_digest,
    validate_draws,
    verify_training_stage,
)
from libraries.scientific_precision import require_cuda_report

TARGETS = TR02_TARGETS


def payload(bank):
    digest = verify_training_stage(bank)
    return hashlib.sha256(
        bytes.fromhex(digest) + bytes.fromhex(file_sha256(bank.file("details.json")))
    ).hexdigest()


def validate_cells(bank):
    definition = bank.details["execution"]["configuration"]
    cells = definition.get("cells", [])
    if (
        definition.get("schema") not in {"exp022.recipe/v9", "exp022.recipe/v10"}
        or definition.get("profile") != "production"
        or definition.get("precision") != "highest"
        or "bank_reuse" in bank.details
        or len(cells) != 102
        or len({c["name"] for c in cells}) != 102
    ):
        raise ValueError("Expected one new complete exp022 production bank")
    validate_draws(definition.get("validation_encoder_draws"), native=True)
    probes = set()
    for cell in cells:
        name = cell["name"]
        unit = bank.unit(name)
        cfg = load_json(unit / "config.json")
        validate_draws(cfg.get("validation_encoder_draws"), native=True)
        if (
            cfg.get("executor") != "snnlab.sim.train"
            or cfg.get("training_cell_name") != name
            or cfg.get("training_run_id") != cell["training_run_id"]
            or cfg.get("precision") != "highest"
            or cfg.get("epochs") != 50
            or any(cfg.get(k) != v for k, v in cell["settings"].items())
        ):
            raise ValueError(f"Different training settings for {name}")
        require_cuda_report(load_json(unit / "metrics.json")["precision"])
        for role in ("best_validation", "final_epoch"):
            pin = resolve_checkpoint(unit, role)
            if pin["training_cell"] != name or not 1 <= pin["epoch"] <= 50:
                raise ValueError(f"Wrong checkpoint for {name}")
        if cfg["seed"] == 42:
            diagnostic_provenance(bank, name)
            require_cuda_report(
                load_json(bank.file("snapshots", name, "metrics.json"))["precision"]
            )
            probes.add(name)
    if len(probes) != 34:
        raise ValueError("Incomplete diagnostic probes")


def student(bank, key, target, seed, run_id="TR-02"):
    cfg = bank.details["students"][key]
    details = bank.details["student_executions"][key]
    parent = student_parent_run(bank)
    if (
        cfg["rate_target_hz"] != target
        or cfg["seed"] != seed
        or cfg["source_run"] != parent
        or cfg["precision"] != "highest"
        or cfg["epochs"] != 10
        or cfg["checkpoint_role"] != "final_epoch"
    ):
        raise ValueError(f"Wrong {run_id} student or parent for {key}")
    for kind in ("coba", "ping"):
        cell = paired_name(run_id, kind, target, seed)
        pin = public_provenance(resolve_checkpoint(bank.unit(cell), "final_epoch"))
        if (
            pin["epoch"] != 50
            or pin["training_cell"] != cell
            or cfg[kind + "_cell"] != cell
            or cfg["source_checkpoints"][kind] != pin
            or cfg["source_configurations"][kind]
            != load_json(bank.file(cell, "config.json"))
        ):
            raise ValueError(f"Mismatched {kind} parent of {key}")
    root = bank.unit("students", key)
    require_student_results(root, details["execution"], cfg, target, seed, run_id)
    # The bundle is a component of this run, with no separate run.json.
    identity = f"{bank.run_id}/{root.relative_to(bank.directory).as_posix()}"
    return Recording(
        root,
        dict(id=identity, experiment="exp022", stage="compute"),
        dict(
            details,
            run_id=identity,
            experiment="exp022",
            stage="compute",
            inputs={"bank": bank.reference},
            execution=dict(details["execution"], configuration=cfg),
        ),
        bank_root=bank.directory,
    )


class Sources(dict):
    """Task workspace with fixed pins, separate from transient component records."""

    def __init__(self, archives=None, *, bank=None, legacy=False):
        if bank is None:
            super().__init__(archives)
            self.bank = recipe.BANK
            self.training = recipe.TRAINING
            self.fingerprints = dict(recipe.FINGERPRINTS)
            self.configuration = recipe.configuration(legacy=legacy)
        else:
            super().__init__({bank.run_id: bank})
            self.bank = bank.run_id
            if "unit_paths" not in bank.details:
                raise ValueError("Expected one new complete exp022 production bank")
            digest = payload(bank)
            validate_cells(bank)
            self.fingerprints = {bank.run_id: digest}
            configuration = bank.details["execution"]["configuration"]
            extended = configuration["schema"] == "exp022.recipe/v10"
            conditions = student_conditions(include_tr01=extended)
            if any(
                set(bank.details[k]) != set(conditions)
                for k in ("students", "student_executions")
            ):
                raise ValueError("Missing or duplicate student records")
            run_ids = {
                row["name"]: row["training_run_id"] for row in configuration["students"]
            }
            for key, (target, seed) in conditions.items():
                # Check all adaptations, keeping the six historical TR-02 inputs.
                run_id = run_ids[key]
                item = student(bank, key, target, seed, run_id)
                if run_id != "TR-02" or seed != 42:
                    continue
                self[item.run_id] = item
                self.fingerprints[item.run_id] = tree_digest(item.export)
            self.training = tuple(list(self)[1:])
            self.configuration = recipe.configuration(
                live_bank=bank.run_id, students=self.training, legacy=False
            )
        self.originals = dict(self)
        self.mode = self.configuration.get("source_mode", "archive")

    def hashes(self, name):
        return {
            key: self.fingerprints[key]
            for key in self.configuration["tasks"][name]["pins"]
        }

    def check_unchanged(self):
        if self.mode == "live":
            bank = self.originals[self.bank]
            bank.check_unchanged()
            if payload(bank) != self.fingerprints[self.bank]:
                raise ValueError("Selected exp022 data changed")
        else:
            for source in self.originals.values():
                source.check_unchanged()
