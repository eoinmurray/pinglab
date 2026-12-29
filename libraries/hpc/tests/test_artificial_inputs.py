"""Students must use the matched epoch-50 parents in the shared working bank."""

import pytest
import torch

from experiments.exp022.code import evidence, recipe
from experiments.exp022.code.evidence import TrainingBank
from libraries.hpc.provenance import file_sha256, write_json_atomic


@pytest.mark.parametrize(
    "student", recipe.configuration()["students"], ids=lambda row: row["name"]
)
def test_student_loads_matched_parents_and_detects_corruption(tmp_path, student):
    bank = TrainingBank(tmp_path, {"id": "working-bank"}, {})
    cfg = recipe.artificial_configuration(
        training_run_id=student["training_run_id"],
        rate_target_hz=student["rate_target_hz"],
        seed=student["seed"],
        source_run=bank.run_id,
    )
    for kind, name in evidence.student_parents(student).items():
        cell = recipe.training_run_cell(student["training_run_id"], name=name)
        settings = recipe.training_settings(cell, *recipe.cell_samples_epochs(cell))
        directory = tmp_path / name
        write_json_atomic(directory / "config.json", settings)
        weights = {key: torch.zeros(1, 1) for key in recipe.ARTIFICIAL_MAPPING.values()}
        weights["W_ff.0"] = torch.tensor([[2.0 if kind == "ping" else 1.0]])
        path = directory / "weights_final.pth"
        torch.save(weights, path)
        pin = {"epoch": 50, "filename": path.name, "sha256": file_sha256(path)}
        write_json_atomic(
            directory / "metrics.json",
            {
                "training_cell_name": name,
                "config": settings,
                "checkpoints": {"final_epoch": pin},
            },
        )

    pins = evidence.parent_checkpoints(bank, student)
    actual = evidence.checked_parameters(cfg, bank, pins)
    assert actual["coba"]["input_to_E.weight"].item() == 1
    assert actual["ping"]["input_to_E.weight"].item() == 2
    for kind in ("coba", "ping"):
        assert cfg["source_checkpoints"][kind]["training_cell"] == cfg[kind + "_cell"]

    (tmp_path / cfg["ping_cell"] / "weights_final.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        evidence.checked_parameters(cfg, bank, pins)
