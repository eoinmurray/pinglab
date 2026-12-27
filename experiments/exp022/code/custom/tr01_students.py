"""Train full-MNIST students independently and extend a finished v9 bank."""

import argparse
import copy
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.exp022.code import compute, recipe
from experiments.exp022.code.custom import portable
from experiments.recordings import (
    Recording,
    describe_trial,
    file_sha256,
    metadata_hashes,
    read_recording,
    trial_summary,
)
from libraries.atomic import load_json, operation_lock, replacement, write_json_atomic
from libraries.rerun_evidence import (
    training_digest,
    training_paths,
    tree_digest,
    verify_training_stage,
)


def parent_bank(path, row):
    """Read the two completed tasks without taking ownership of the old plan."""
    manifest = compute.load_manifest(path)
    root = Path(manifest["bank_root"])
    if (
        path.resolve() != root / "bank.json"
        or manifest["plumbing"]
        or manifest["selection"] != {"tier": "all"}
    ):
        raise ValueError("Expected a complete production plan")
    current = compute.execution_identity()
    original = manifest["environment"]["native_identity"]
    for field in ("dataset_files", "source", "versions", "runtime"):
        if current[field] != original[field]:
            raise ValueError(f"Different parent training environment: {field}")
    parents = {}
    for name in compute._student_parents(row).values():
        cell = compute.manifest_cell(manifest, name)
        if (
            cell["training_run_id"] != "TR-01"
            or Path(cell["output_directory"]) != root / "cells" / name
        ):
            raise ValueError(f"Expected canonical parent {name}")
        parents[name] = compute.completed_result(manifest, cell)["payload_sha256"]
    bank = Recording(root / "cells", {"id": manifest["compute_run_id"]}, {})
    return bank, manifest, parents


def train(path, seed, output):
    """Write a single independently verifiable result outside the working bank."""
    row = recipe.training_run_cell("TR-01", model="coba_artificial", seed=seed)
    compute._writable_compute_root(output)
    if output.resolve().is_relative_to(path.resolve().parent):
        raise ValueError("Keep new students outside the original bank")
    bank, manifest, parents = parent_bank(path, row)
    # Separate locks allow all three seeds to train concurrently.
    slot = output / row["name"]
    with operation_lock(slot):
        destination = slot / "result"
        if destination.exists():
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(dir=slot) as temp:
            unit = Path(temp) / "student"
            cfg, details = compute._train_student(row, bank, unit, Path(temp) / "work")
            write_json_atomic(
                unit / "student.json", {"configuration": cfg, "details": details}
            )
            compute._check_student(unit, row, bank, bank.run_id, full=True)
            for name, digest in parents.items():
                attempt = compute.completed_result(
                    manifest, compute.manifest_cell(manifest, name)
                )
                if attempt["payload_sha256"] != digest:
                    raise ValueError(f"Parent changed during fine-tuning: {name}")
            receipt = {
                "student": row["name"],
                "source_run": bank.run_id,
                "manifest_sha256": manifest["manifest_sha256"],
                "parent_payloads": parents,
                "payload_sha256": tree_digest(unit),
            }
            write_json_atomic(slot / "receipt.json", receipt)
            unit.rename(destination)
    return destination


def _add_students(source, root, students, details):
    bank = source.details["execution"]["bank"]
    worker_code = None
    additions = {}
    for row in recipe.TR01_ARTIFICIAL_CELLS:
        name = row["name"]
        slot = students / name
        receipt = load_json(slot / "receipt.json")
        if (
            receipt["student"] != name
            or receipt["source_run"] != source.run_id
            or receipt["manifest_sha256"] != bank["manifest_sha256"]
            or receipt["parent_payloads"]
            != {
                key: bank["attempts"][key]["payload_sha256"]
                for key in compute._student_parents(row).values()
            }
        ):
            raise ValueError(f"Wrong student or source campaign for {name}")
        unit = root / details["unit_paths"]["students/" + name]
        shutil.copytree(slot / "result", unit, symlinks=True)
        if tree_digest(unit) != receipt["payload_sha256"]:
            raise ValueError(f"Changed student result for {name}")
        cfg, execution = compute._check_student(
            unit, row, source, source.run_id, full=True
        )
        if worker_code is None:
            worker_code = cfg["source_code_sha256"]
        if not worker_code or worker_code != cfg["source_code_sha256"]:
            raise ValueError("TR-01 students must use the same training code")
        (unit / "student.json").unlink()
        details["students"][name] = cfg
        details["student_executions"][name] = execution
        additions[name] = receipt
    return additions


def assemble(source_dir, students, output):
    """Build a new live-format directory, leaving both inputs unchanged."""
    compute._writable_compute_root(output)
    if any(
        output.resolve().is_relative_to(p.resolve())
        for p in (source_dir.parent, students)
    ):
        raise ValueError("Choose a separate output directory")
    source = read_recording(source_dir)
    definition = source.details["execution"]["configuration"]
    if (
        definition != recipe.configuration()
        or "bank" not in source.details["execution"]
        or "digit_zero_off" in source.details
        or "retention" not in source.details
        or set(source.details["students"])
        != {c["name"] for c in recipe.ARTIFICIAL_CELLS}
        or set(source.details["student_executions"]) != set(source.details["students"])
    ):
        raise ValueError("Expected the original portable v9 production bank")
    digest = verify_training_stage(source)
    with replacement(output) as candidate:
        if output.exists():
            raise FileExistsError(output)
        root = candidate / "compute"
        shutil.copytree(source.directory, root, symlinks=True)
        verify_training_stage(read_recording(root))
        details = copy.deepcopy(source.details)
        config = recipe.configuration(tr01_students=True)
        trial = describe_trial(
            "exp022",
            "compute",
            config,
            {"parent_bank": source},
            operation="extend_tr01",
        )
        details.update(trial)
        details["unit_paths"] = training_paths(config)
        additions = _add_students(source, root, students, details)
        details["tr01_extension"] = {
            "source_run": source.run_id,
            "source_payload_sha256": digest,
            "source_details_sha256": file_sha256(source.file("details.json")),
            "source_provenance": source.details["provenance"],
            "source_execution": source.details["execution"]["bank"],
            "receipts": additions,
        }
        portable.compact_bank(
            SimpleNamespace(export=root, details=details), additions=additions
        )
        with (root / "README.md").open("a") as handle:
            handle.write(
                f"\nExtended `{source.run_id}` with three full-MNIST TR-01 "
                "artificial-inhibition students for seeds 42, 43 and 44.\n"
            )
        portable.inventory(root, details)
        details["payload_sha256"] = training_digest(root)
        write_json_atomic(root / "details.json", details)
        write_json_atomic(root / "run.json", trial_summary(details))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
        verify_training_stage(read_recording(root))
        source.check_unchanged()
    return details["run_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    worker = commands.add_parser("train")
    worker.add_argument("--bank", type=Path, required=True)
    worker.add_argument(
        "--seed", type=int, choices=recipe.ARTIFICIAL_SOURCE_SEEDS, required=True
    )
    merge = commands.add_parser("assemble")
    merge.add_argument("--source", type=Path, required=True)
    merge.add_argument("--students", type=Path, required=True)
    for command in (worker, merge):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        os.environ.update(PINGLAB_DEVICE="cuda", SNNLAB_DEVICE="cuda")
        torch.set_num_threads(8)
        print(train(args.bank, args.seed, args.output))
    else:
        print(assemble(args.source, args.students, args.output))


if __name__ == "__main__":
    main()
