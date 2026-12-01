"""Summarise retained native validation history; no inference or new fitting."""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "libraries")]

from experiments.exp175 import recipe
from pingstore.library import source_run, stage_run, write_json_atomic


def summarize(metrics, checks):
    rows = metrics["epochs"]
    if not rows or rows[0]["epoch"] != 0:
        raise ValueError("Missing initial frozen-weight validation baseline")
    for row in rows:
        if not math.isfinite(row["validation_loss"]):
            raise ValueError("Incomplete native validation evidence")
    selected = next(row for row in rows if row["epoch"] == checks["selected_epoch"])
    if not checks["all_frozen_weights_identical"] or not checks["shared_encoder"]:
        raise ValueError("Training violated the frozen-body/shared-encoder contract")
    return dict(
        initial_validation_mse=rows[0]["validation_loss"],
        selected_validation_mse=selected["validation_loss"],
        final_validation_mse=rows[-1]["validation_loss"],
        selected_epoch=selected["epoch"],
        curve=rows,
        limitation=checks["limitation"],
        official_test_evaluated=False,
        attention_content_selection_verified=False,
    )


def summarize_spikes(spike_data):
    result = dict(protocol=spike_data["protocol"], cases={})
    for case in ("Full Relay", "Single Transfer"):
        rows = [row for row in spike_data["rows"] if row["case"] == case]
        if (
            len(rows) != 400
            or len({(r["original_id"], r["cue"], r["phase"]) for r in rows}) != 400
        ):
            raise ValueError(
                "Expected all 400 distinct cue presentations per relay case"
            )
        values = np.array([[r["target_cosine"], r["distractor_cosine"]] for r in rows])
        if (
            not np.isfinite(values).all()
            or np.any(values < -1e-10)
            or np.any(values > 1 + 1e-10)
        ):
            raise ValueError("Invalid filtered-spike cosine values")
        result["cases"][case] = dict(
            target_mean=float(values[:, 0].mean()),
            distractor_mean=float(values[:, 1].mean()),
            target_preferred=int((values[:, 0] > values[:, 1]).sum()),
            presentations=len(rows),
        )
    return result


def analyse(
    identity, comparison=None, examples=None, transfer=None, spike_distances=None
):
    started = time.perf_counter()
    source = source_run(
        ROOT / ".pingstore", identity, experiment=recipe.SLUG, stage="compute"
    )
    summary = summarize(
        json.loads(source.file("metrics.json").read_text()),
        json.loads(source.file("checks.json").read_text()),
    )
    inputs = {"compute": source}
    if comparison:
        inputs["direct"] = source_run(
            ROOT / ".pingstore", comparison, experiment=recipe.SLUG, stage="compute"
        )
    if examples:
        if not comparison:
            raise ValueError("Varied Full Relay examples require a direct comparison")
        inputs["examples"] = source_run(
            ROOT / ".pingstore",
            examples,
            experiment=recipe.SLUG,
            stage="compute",
            phase="varied-examples",
        )
        if (
            inputs["examples"].details["inputs"]["trained"]
            != inputs["direct"].reference
        ):
            raise ValueError("Examples must use the displayed Full Relay checkpoint")
    if transfer:
        inputs["transfer"] = source_run(
            ROOT / ".pingstore",
            transfer,
            experiment=recipe.SLUG,
            stage="compute",
            phase="retuned-transfer",
        )
        if inputs["transfer"].details["inputs"]["trained"] != source.reference:
            raise ValueError(
                "Retuned transfer must use the displayed single-PING checkpoint"
            )
    if spike_distances:
        if not all((comparison, transfer)):
            raise ValueError("Spike comparisons require both displayed relay cases")
        inputs["spikes"] = source_run(
            ROOT / ".pingstore",
            spike_distances,
            experiment=recipe.SLUG,
            stage="compute",
            phase="spike-distances",
        )
        expected = {
            "full": inputs["direct"].reference,
            "transfer": inputs["transfer"].reference,
        }
        if any(
            inputs["spikes"].details["inputs"][role] != reference
            for role, reference in expected.items()
        ):
            raise ValueError(
                "Spike comparisons must use the displayed relay checkpoints"
            )
    with stage_run(ROOT, recipe.SLUG, "analyse", inputs=inputs) as run:
        summary["configuration"] = source.details["execution"]["configuration"]
        if spike_distances:
            spike_data = json.loads(inputs["spikes"].file("distances.json").read_text())
            summary["spike_similarity"] = summarize_spikes(spike_data)
            shutil.copyfile(
                inputs["spikes"].file("distances.json"),
                run.export / "spike-comparisons.json",
            )
        if comparison:
            direct = inputs["direct"]
            summary["direct"] = summarize(
                json.loads(direct.file("metrics.json").read_text()),
                json.loads(direct.file("checks.json").read_text()),
            )
            shutil.copyfile(
                inputs.get("examples", direct).file("reconstructions.npz"),
                run.export / "direct-reconstructions.npz",
            )
            if examples:
                summary["figure2_selection"] = json.loads(
                    inputs["examples"].file("selection.json").read_text()
                )
        transfer_source = inputs.get("transfer", source)
        if transfer_source.file("transfer-metrics.json").exists():
            summary["transfer"] = json.loads(
                transfer_source.file("transfer-metrics.json").read_text()
            )
            if transfer:
                summary["transfer"]["selection"] = (
                    "Gain chosen using ten validation target identities; remaining 90 were not used "
                    "as tuning targets, but pilot distractors came from the same validation pool. "
                    "Existing validation split, not an independent test."
                )
            shutil.copyfile(
                transfer_source.file("transfer-reconstructions.npz"),
                run.export / "transfer-reconstructions.npz",
            )
            shutil.copyfile(
                transfer_source.file("relay-circuit.svg"),
                run.export / "relay-circuit.svg",
            )
        shutil.copyfile(source.file("circuit.svg"), run.export / "circuit.svg")
        with np.load(source.file("reconstructions.npz")) as examples:
            np.savez_compressed(run.export / "reconstructions.npz", **dict(examples))
        write_json_atomic(run.export / "summary.json", summary)
        write_json_atomic(
            run.export / "timing.json",
            dict(total_seconds=time.perf_counter() - started),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--comparison", help="Directly trained relay compute run")
    parser.add_argument("--examples", help="Varied Full Relay reconstruction run")
    parser.add_argument("--transfer", help="Retuned fixed-encoder/decoder transfer run")
    parser.add_argument(
        "--spike-distances", help="Full validation-set relay spike comparison run"
    )
    args = parser.parse_args()
    analyse(
        args.source, args.comparison, args.examples, args.transfer, args.spike_distances
    )
