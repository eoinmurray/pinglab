"""Exp022 analysis: read completed computation, retain numbers and plot-ready arrays.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed stage.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "experiments"), str(REPO / "libraries")]

from types import SimpleNamespace

from experiments.exp022.code import recipe
from experiments.exp022.code.custom import bank as bank_io
from experiments.exp022.code.custom.checkpoints import (
    checkpoint_provenance,
    epoch_metrics,
)
from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    read_recording,
    trial_summary,
)
from libraries.atomic import load_json, operation_lock, replacement, write_json_atomic
from libraries.rerun_evidence import student_conditions, verify_training_stage


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


def _gamma_psd(spk_i, dt):
    """I-population power spectrum + gamma peak from a single-trial raster.

    Approximately 1 ms population bins → 3 ms Gaussian smooth (suppresses the harmonics that
    sharp inhibitory bursts inject) → Hann-windowed FFT. Returns (freqs, psd,
    f_gamma); f_gamma is None when the I population is silent (COBA — no E/I
    loop) or no prominent γ is resolved. The 3 ms kernel is chosen so the visible
    peak is the FUNDAMENTAL, not the 2× harmonic — verified against the
    multi-trial τ_GABA scaling, which matches nb041 (τ=6 ms → ≈ 45 Hz)."""
    import numpy as np

    T, ni = spk_i.shape
    spm = max(1, round(1.0 / dt))
    bin_ms = spm * dt
    nb = T // spm
    b = spk_i[: nb * spm].reshape(nb, spm, ni).sum(axis=(1, 2)).astype(float)
    if b.sum() < 50:  # essentially silent (e.g. COBA I pop)
        return None, None, None
    sigma_bins = 3.0 / bin_ms
    radius = int(np.ceil(5 * sigma_bins))
    k = np.exp(-0.5 * ((np.arange(2 * radius + 1) - radius) / sigma_bins) ** 2)
    k /= k.sum()
    x = np.convolve(b - b.mean(), k, "same") * np.hanning(nb)
    fr = np.fft.rfftfreq(nb, bin_ms / 1000.0)
    P = np.abs(np.fft.rfft(x)) ** 2
    band = (fr >= 20) & (fr <= 110)
    fpk = float(fr[band][np.argmax(P[band])])
    prom = P[band].max() / (np.median(P[band]) + 1e-9)
    return fr, P, (fpk if prom > 2.5 else None)


def artificial_inputs(compute, cfg, probe):
    """Recover the private input events from the exact per-image CPU stream."""
    from experiments.exp022.code.custom.artificial_compute import artificial_device

    if (
        cfg["encoding_method"] != "torch_device_v1"
        or cfg["inhibition_method"] != recipe.ARTIFICIAL_POISSON_METHOD
        or probe["device"] != "cpu"
    ):
        raise ValueError("Unsupported artificial input stream")
    index = cfg["train_images"] + probe["validation_position"]
    from experiments.exp022.code.custom.portable import replay_rows

    path, (index,) = replay_rows(compute.unit("students", probe["student"]), [index])
    with np.load(path) as data:
        if (
            data["ids"][index] != probe["original_index"]
            or data["labels"][index] != probe["label"]
        ):
            raise ValueError("Student probe input mismatch")
        events, _, _ = artificial_device(
            data["poisson_rate_hz"][[index]],
            data["amplitude"][[index]],
            data["ids"][[index]],
            cfg,
            probe["device"],
            draw=probe["draw"],
        )
    # The encoder excludes the pre-trial history. Keep one dot per occupied bin.
    steps, targets = np.nonzero(events[:, 0].numpy())
    return dict(artificial_times=steps * cfg["dt_ms"], artificial_targets=targets)


def measure_snapshot(source: Path, destination: Path, *, inputs=None) -> None:
    """Measure the retained raster once; presentation only draws these arrays."""
    with np.load(source, allow_pickle=False) as record:
        se, si = record["spk_e"], record["spk_i"]
        # Decode the stored scalar's shortest decimal representation: widening
        # float32 directly creates a spurious microsecond-sized terminal bin.
        dt = float(str(record["dt"]))
        steps, ne = se.shape
        ni = si.shape[1]
        duration = steps * dt
        et, ec = np.nonzero(se)
        it, ic = np.nonzero(si)
        e_times, i_times = et * dt, it * dt
        e_hz = se.sum() / ne / (duration / 1000)
        i_hz = si.sum() / max(ni, 1) / (duration / 1000)
        frequencies, power, peak = _gamma_psd(si, dt)
        bins = np.append(np.arange(0, duration, 1.0), duration)
        bin_widths = np.diff(bins)
        e_rate = np.histogram(e_times, bins=bins)[0] / ne * 1000 / bin_widths
        i_rate = np.histogram(i_times, bins=bins)[0] / max(ni, 1) * 1000 / bin_widths
        if frequencies is None:
            plot_frequencies = normalized_power = np.array([])
        else:
            band = (frequencies >= 20) & (frequencies <= 110)
            norm = power[band].max() or 1.0
            selected = (frequencies >= 8) & (frequencies <= 120)
            plot_frequencies = frequencies[selected]
            normalized_power = np.clip(power[selected] / norm, 0, 1.3)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            **(inputs or {}),
            e_times=e_times,
            e_cells=ec,
            i_times=i_times,
            i_cells=ic,
            ne=ne,
            ni=ni,
            duration_ms=duration,
            e_hz=e_hz,
            i_hz=i_hz,
            bin_centres=(bins[:-1] + bins[1:]) / 2,
            bin_widths_ms=bin_widths,
            e_rate=e_rate,
            i_rate=i_rate,
            frequencies=plot_frequencies,
            normalized_power=normalized_power,
            gamma_hz=peak if peak is not None else np.nan,
        )


def bank_composition(record: dict, names: set[str]) -> dict | None:
    """Project the declared reuse partition without relabelling retained training."""
    reuse = record.get("bank_reuse")
    if reuse is None:
        return None
    plan = reuse["plan"]
    reused, new = set(plan["reused_cells"]), set(plan["new_cells"])
    if reused & new or reused | new != names:
        raise ValueError("bank reuse partition does not match the measured cells")
    return {
        "reused_cells": len(reused),
        "new_cells": len(new),
        "reused_cell_names": sorted(reused),
        "new_cell_names": sorted(new),
        "retained_bank": record["inputs"].get("retained_bank") or plan["source"],
        "description": f"{len(reused)} retained models reused unchanged; {len(new)} newly trained models",
        "diagnostic_policy": plan["diagnostic_policy"],
    }


def student_cell(cfg):
    """Resolve the fine-tuned model even for historical student configurations."""
    return recipe.training_run_cell(
        "TR-01" if cfg.get("training_run_id") == "TR-01" else "TR-02",
        model="coba_artificial",
        seed=cfg["seed"],
        rate_target_hz=cfg["rate_target_hz"],
    )


def students(compute):
    """Select the minimum validation loss, breaking ties by accuracy then epoch."""
    records = compute.details["students"]
    expected = student_conditions(
        include_tr01=(
            "unit_paths" in compute.details
            and compute.details["execution"]["configuration"].get("schema")
            == "exp022.recipe/v10"
        )
    )
    if "unit_paths" in compute.details:
        if set(records) != set(expected):
            raise ValueError("Missing or unexpected student")
        keys = expected
    else:
        # Imported archives have numbered keys and one student per target.
        expected = {k: v for k, v in expected.items() if v[1] == 42}
        keys = records
    seen = set()
    for key in keys:
        cfg = records[key]
        cell = student_cell(cfg)
        name = cell["name"]
        if (
            name in seen
            or name not in expected
            or ("unit_paths" in compute.details and key != name)
            or cfg["inhibition_method"] != recipe.ARTIFICIAL_POISSON_METHOD
        ):
            raise ValueError("Unexpected student condition")
        seen.add(name)
        history = load_json(compute.file("students", key, "native-metrics.json"))[
            "epochs"
        ]
        if [row["epoch"] for row in history] != list(range(cfg["epochs"] + 1)):
            raise ValueError("Incomplete student validation history")
        best = min(
            history,
            key=lambda r: (
                r["validation_cross_entropies"]["objective[0]"],
                -r["validation_accuracy"],
                r["epoch"],
            ),
        )
        row = {
            k: cell[k]
            for k in ("name", "family", "model", "tag", "seed", "training_run_id")
        }
        row.update(
            acc=100 * best["validation_accuracy"],
            best_epoch=best["epoch"],
            rate_e=history[-1]["observations"]["validation"]["population_rates_hz"][
                "E"
            ],
            rate_i=0.0,
            protocol="fine_tuning",
        )
        curve = {k: row[k] for k in ("name", "family", "model", "tag")}
        curve.update(
            epochs=[r["epoch"] for r in history],
            accuracy_pct=[100 * r["validation_accuracy"] for r in history],
        )
        yield row, curve, cfg
    if seen != set(expected):
        raise ValueError("Missing student condition")


def analyse():
    slot = REPO / "experiments" / recipe.SLUG / "data/live"
    with operation_lock(slot.parent):
        return measure(read_recording(slot / "compute"))


def measure(compute):
    bank = compute
    identity = compute.run_id
    if "unit_paths" in bank.details:
        verify_training_stage(bank)
        actual = {
            c["name"] for c in bank.details["execution"]["configuration"]["cells"]
            if bank.file(c["name"], "config.json").is_file()
        }
    else:
        actual = {
            p.name for p in bank.export.iterdir()
            if p.is_dir() and not p.name.startswith("exp022-r")
            and (p / "config.json").exists()
        }
    try:
        cells = recipe.cells_for_names(actual)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    started = time.monotonic()
    target_dir = REPO / "experiments" / recipe.SLUG / "data/live"
    stage_inputs = {"compute": compute}
    with replacement(target_dir) as candidate:
        compute.check_unchanged()
        shutil.copytree(
            compute.directory,
            candidate / "compute",
            copy_function=os.link if compute.directory == target_dir / "compute" else shutil.copy2,
        )
        result_dir = candidate / "analyse"
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(
            recipe.SLUG,
            "analyse",
            {
                "measurement": "retained epoch curves and fixed-probe diagnostics",
                "schema": "exp022.measurement/v3",
                "spectral_timebase": "realized_bin_duration_ms",
                "spectral_smoothing_sigma_ms": 3.0,
                "population_rate_bins": "1 ms, final partial bin normalized by its actual width",
            },
            stage_inputs,
        )
        run = SimpleNamespace(
            directory=result_dir,
            export=result_dir,
            scratch=result_dir / ".scratch",
            details=trial_metadata,
            run_id=trial_metadata["run_id"],
        )
        run.scratch.mkdir()
        rows, plots, configurations = [], [], {}
        snapshots = []
        raster_files = {}
        missing_snapshots = []
        for cell in cells:
            directory = bank.unit(cell["name"])
            metrics = load_json(directory / "metrics.json")
            config = load_json(directory / "config.json")
            history = epoch_metrics(directory)
            if not history:
                raise ValueError(f"no retained epoch history: {cell['name']}")
            e_rate, i_rate = bank_io.final_rates(directory)
            rows.append(
                {
                    "name": cell["name"],
                    "model": cell["model"],
                    "family": cell["family"],
                    "training_run_id": cell["training_run_id"],
                    "tag": cell["tag"],
                    "seed": cell["seed"],
                    "acc": metrics["best_acc"],
                    "best_epoch": metrics["best_epoch"],
                    "rate_e": e_rate,
                    "rate_i": i_rate,
                }
            )
            epochs, accuracy = bank_io.training_curve(directory)
            plots.append(
                {
                    "name": cell["name"],
                    "family": cell["family"],
                    "tag": cell["tag"],
                    "model": cell["model"],
                    "epochs": epochs,
                    "accuracy_pct": accuracy,
                }
            )
            configurations[cell["name"]] = config
            if cell["seed"] == 42:
                snapshot = compute.file("snapshots", cell["name"], "recording.npz")
                if snapshot.is_file():
                    filename = f"{cell['name']}--rasters.npz"
                    measure_snapshot(snapshot, run.export / filename)
                    raster_files[cell["name"]] = filename
                    snapshots.append(cell["name"])
                else:
                    missing_snapshots.append(cell["name"])
        directories = [bank.unit(cell["name"]) for cell in cells]
        checkpoint_records = {
            role: checkpoint_provenance(directories, role)
            for role in ("best_validation", "final_epoch")
        }
        elapsed = time.monotonic() - started
        common = {}
        for field in ("dataset", "epochs", "t_ms", "dt", "batch_size"):
            values = list(
                dict.fromkeys(config.get(field) for config in configurations.values())
            )
            common["dt_ms" if field == "dt" else field] = (
                values[0] if len(values) == 1 else values
            )
        common["max_samples_canonical"] = sorted(
            {
                configurations[cell["name"]]["max_samples"]
                for cell in cells
                if cell["family"] == "canonical"
            }
        )
        common["max_samples_sweeps"] = sorted(
            {
                configurations[cell["name"]]["max_samples"]
                for cell in cells
                if cell["family"] != "canonical"
            }
        )
        for row, curve, cfg in students(compute):
            rows.append(row)
            plots.append(curve)
            configurations[row["name"]] = cfg
        # Keep the students immediately after their sweep in both exports.
        for records in (rows, plots):
            records.sort(key=lambda r: recipe.FAMILY_ORDER.index(r["family"]))
        for field, recording in (
            ("digit_zero", "student-zero.npz"),
            ("digit_zero_off", "student-zero-off.npz"),
        ):
            probe = compute.details.get(field)
            if not probe:
                continue
            cfg = compute.details["students"][probe["student"]]
            cell = student_cell(cfg)
            name = cell["name"]
            row = next(row for row in rows if row["name"] == name)
            if probe["label"] != 0 or probe["epoch"] != row["best_epoch"]:
                raise ValueError("Student probe label or checkpoint mismatch")
            filename = f"{name}--rasters.npz"
            inputs = (
                artificial_inputs(compute, cfg, probe)
                if field == "digit_zero_off"
                else None
            )
            measure_snapshot(
                compute.file(recording), run.export / filename, inputs=inputs
            )
            raster_files[name] = filename
            snapshots.append(name)
        means = {}
        for row in rows:
            key = "/".join([row["training_run_id"], row["model"], row["tag"]])
            means.setdefault(key, []).append(row["acc"])
        summary = {
            "mean_selected_accuracy_pct": {
                key: float(np.mean(values)) for key, values in means.items()
            },
            "notebook_run_id": run.run_id,
            "compute_run_id": identity,
            "bank_run_id": bank.details["run_id"],
            "git_sha": run.details["provenance"]["git_commit"],
            "duration_s": round(elapsed, 1),
            "duration": format_duration(elapsed),
            "standard": common,
            "training_root": {
                "run_id": bank.details["run_id"],
                "path": ".",
                "folders": bank.group_names,
            },
            "result_checkpoint_provenance": checkpoint_records[
                recipe.RESULT_CHECKPOINT_ROLE
            ],
            "checkpoint_provenance": checkpoint_records,
            "families": [
                family
                for family in recipe.FAMILY_ORDER
                if any(row["family"] == family for row in rows)
            ],
            "training_run_ids": recipe.TRAINING_RUN_IDS,
            "family_status": {
                family: {
                    "cells": sum(row["family"] == family for row in rows),
                    "trained": sum(row["family"] == family for row in rows),
                }
                for family in recipe.FAMILY_ORDER
            },
            "n_cells": len(rows),
            "cells": rows,
            "bank_composition": bank_composition(bank.details, actual),
            "timestep_sweep": {
                "values_ms": sorted(
                    {cell["dt_ms"] for cell in cells if cell["family"] == "dt"}
                ),
                "range_ratio": round(
                    max(cell["dt_ms"] for cell in cells if cell["family"] == "dt")
                    / min(cell["dt_ms"] for cell in cells if cell["family"] == "dt"),
                    12,
                ),
            },
            "rasters": snapshots,
            "student_probe": compute.details.get("digit_zero"),
            "student_probe_off": compute.details.get("digit_zero_off"),
            "missing_raw_rasters": missing_snapshots,
            "raster_files": raster_files,
            "measurement_notes": {
                "artificial_inputs": "No-penalty digit 0. Occupied private input bins regenerated with the recorded CPU validation draw before synaptic delay.",
                "artificial_inhibition": "Students use minimum validation cross-entropy, ties by higher accuracy then earlier epoch. Rates from final validation. Biological inhibition disconnected.",
                "accuracy": "metrics.best_acc; selected epoch defined by retained checkpoint policy",
                "rates": "last retained epoch test_rate_e/test_rate_i, falling back to rate_e/rate_i",
                "curves": "retained epoch acc field; legacy field name does not change dataset provenance",
                "spectrum": "realized bin duration; 3 ms Gaussian smoothing; Hann-windowed FFT",
            },
        }
        write_json_atomic(run.export / "results.json", recipe._json_safe(summary))
        write_json_atomic(run.export / "curves.json", {"cells": plots})
        write_json_atomic(run.export / "cell-configurations.json", configurations)
        with (run.directory / "README.md").open("a") as readme:
            readme.write(
                "\n## Measurements\n\n"
                f"Measurements from compute run `{identity}`, bank `{bank.details['run_id']}`.\n\n"
                "Numerical results and both checkpoint-role inventories are in "
                "`results.json`. Plot-ready curves are in `curves.json`. "
                "Probe measurements are in `<cell>--rasters.npz` files.\n\n"
                f"Missing raw seed-42 probes: {len(missing_snapshots)}. No training or simulation "
                "was performed. Missing historical recordings are not reconstructed.\n"
            )
        shutil.rmtree(run.scratch)
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        write_json_atomic(result_dir / "details.json", run.details)
        write_json_atomic(result_dir / "run.json", trial_summary(run.details))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
    return run.run_id


def export_finetuning(bank, cells, destination_root):
    """Copy a verified checkpoint subset into a caller-owned transfer directory."""
    cells = sorted(set(cells))
    if not cells:
        raise ValueError("At least one cell is required")
    pins = {}
    for cell in cells:
        pin = bank.details["bank_reuse"]["diagnostic_provenance"][cell]["checkpoint"]
        if pin["role"] != "final_epoch" or pin["epoch"] != 50:
            raise ValueError("Expected final epoch-50 checkpoint")
        bank.file(cell, "config.json")
        bank.file(cell, "metrics.json")
        checkpoint = bank.file(cell, pin["filename"])
        from experiments.recordings import file_sha256

        if file_sha256(checkpoint) != pin["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        pins[cell] = {"checkpoint": pin}
    for cell in cells:
        destination = destination_root / cell
        destination.mkdir()
        for filename in (
            "config.json",
            "metrics.json",
            pins[cell]["checkpoint"]["filename"],
        ):
            shutil.copyfile(bank.file(cell, filename), destination / filename)
    return {"diagnostic_provenance": pins, "cells": cells}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(analyse())
