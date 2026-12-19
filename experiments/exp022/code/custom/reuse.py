"""Project training artifacts independently of execution metadata."""

import json
from pathlib import Path

from pingstore.library import load_json, write_json_atomic


def _project_new_cell(trained: Path, target: Path) -> dict:
    """Keep new scientific definitions in exports and execution records in run.json."""
    operational = {
        "resource_tier",
        "git_sha",
        "git_dirty",
        "torch_version",
        "device",
        "python_env_hash",
        "run_id",
        "started_at",
        "run_started_at",
        "run_finished_at",
        "total_elapsed_s",
        "perf",
        "hostname",
        "execution_origin",
    }
    removed = {}
    for filename in ("config.json", "metrics.json"):
        payload = load_json(target / filename)
        captures = {}
        for label, value in (("root", payload), ("config", payload.get("config", {}))):
            if not isinstance(value, dict):
                continue
            metadata = {
                key: value.pop(key)
                for key in list(value)
                if key in operational or key.startswith(("campaign_", "bank_"))
            }
            if metadata:
                captures[label] = metadata
        if filename == "metrics.json" and "epochs" not in payload:
            payload["epochs"] = [
                json.loads(line)
                for line in (trained / "metrics.jsonl").read_text().splitlines()
                if line
            ]
        if captures:
            removed[filename] = captures
        write_json_atomic(target / filename, payload)
    return removed
