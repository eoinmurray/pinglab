"""Common classifier checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.recordings import file_sha256

ROLES = {
    "best_validation": "weights.pth",
    "final_epoch": "weights_final.pth",
}

PURPOSE_ROLES = {
    "deployment_performance": "best_validation",
    "endpoint_dynamics": "final_epoch",
}


def checkpoint_policy(purpose: str) -> dict[str, str]:
    """Resolve a scientific analysis purpose to its checkpoint role."""
    try:
        role = PURPOSE_ROLES[purpose]
    except KeyError as exc:
        raise ValueError(
            f"unknown checkpoint purpose {purpose!r}; "
            f"expected one of {sorted(PURPOSE_ROLES)}"
        ) from exc
    return {"purpose": purpose, "role": role}


def resolve_checkpoint(train_dir: Path, role: str) -> dict:
    """Return a verified checkpoint record for ``role`` or fail closed."""
    train_dir = Path(train_dir).resolve()
    if role not in ROLES:
        raise ValueError(
            f"unknown checkpoint role {role!r}; expected one of {sorted(ROLES)}"
        )
    metrics_path = train_dir / "metrics.json"
    try:
        metrics = json.loads(metrics_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"cannot read checkpoint metadata from {metrics_path}"
        ) from exc
    recorded = metrics.get("checkpoints", {}).get(role)
    if not isinstance(recorded, dict):
        raise RuntimeError(f"{metrics_path} does not register checkpoint role {role!r}")
    filename = recorded.get("filename")
    if filename != ROLES[role]:
        raise RuntimeError(
            f"{metrics_path} maps {role!r} to {filename!r}, expected {ROLES[role]!r}"
        )
    path = train_dir / filename
    if not path.is_file():
        raise RuntimeError(f"missing {role} checkpoint: {path}")
    digest = file_sha256(path)
    if recorded.get("sha256") != digest:
        raise RuntimeError(f"checkpoint hash mismatch for {path}")
    expected_epoch = (
        metrics.get("best_epoch")
        if role == "best_validation"
        else metrics.get("config", {}).get("epochs")
    )
    if int(recorded.get("epoch", -1)) != int(expected_epoch):
        raise RuntimeError(
            f"checkpoint epoch mismatch for {path}: {recorded.get('epoch')} != {expected_epoch}"
        )
    return {
        "training_cell": metrics.get("training_cell_name", train_dir.name),
        "role": role,
        "filename": filename,
        "epoch": int(recorded["epoch"]),
        "sha256": digest,
        "path": path,
    }


def public_provenance(record: dict) -> dict:
    """Drop the host-specific path before publishing checkpoint provenance."""
    return {
        key: record[key]
        for key in ("training_cell", "role", "filename", "epoch", "sha256")
    }


def diagnostic_provenance(bank, cell):
    """Use the verified probe command for new banks, preserving imported records."""
    from libraries.atomic import load_json

    if "bank_reuse" in bank.details:
        return bank.details["bank_reuse"]["diagnostic_provenance"][cell]
    root = bank.unit("snapshots", cell)
    saved = load_json(root / "probe-command.json")
    request = saved["command"]
    training = load_json(bank.file(cell, "config.json"))
    cfg = load_json(root / "config.json")
    pin = public_provenance(resolve_checkpoint(bank.unit(cell), "final_epoch"))
    expected = dict(
        digit=0,
        sample=0,
        seed=42,
        infer=True,
        dt=training["dt"],
        t_ms=training["t_ms"],
        input_rate_hz=5.0
        if training["training_run_id"] == "TR-06"
        else training["input_rate"],
        refractory_policy="exact",
    )
    if (
        saved["checkpoint"] != pin
        or pin["training_cell"] != cell
        or pin["epoch"] != 50
        or request["checkpoint_role"] != pin["role"]
        or request["input"] != "snapshot"
        or request["encoder_seed"] != cfg["seed"]
        or cfg["encoder_seed"] != cfg["seed"]
        or any(cfg.get(k) != v for k, v in expected.items())
        or any(
            request[k] != expected[k]
            for k in ("digit", "sample", "t_ms", "input_rate_hz")
        )
        or not (root / "recording.npz").is_file()
    ):
        raise ValueError(f"{cell}: diagnostic selection differs")
    from snnlab.lang import duration_steps

    steps = duration_steps(cfg["t_ms"], cfg["dt"])
    if cfg["realized_presentation_duration_ms"] != steps * cfg["dt"]:
        raise ValueError(f"{cell}: diagnostic duration differs")
    cfg.update(
        duration_steps=steps,
        realized_duration_ms=steps * cfg["dt"],
        refractory_e_ms=training["refractory_e_ms"],
        refractory_i_ms=training["refractory_i_ms"],
    )
    return dict(checkpoint=pin, execution_records={"config.json": cfg})
