"""Import validated scientific coordinates and recorded spikes, never figure assets."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "libraries"))

import math
import os
import shutil

import numpy as np

from experiments.exp180.code import compute, dataset, recipe
from experiments.exp180.code.custom.context import working_set
from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    read_recording,
    trial_summary,
)
from libraries.atomic import load_json, operation_lock, replacement, write_json_atomic

SCHEMAS = {
    "exp025": "exp025.analysis/v4",
    "exp037": "exp037.analysis/v2",
    "exp038": "exp038.analysis/v2",
    "exp041": "exp041.analysis/v1",
    "exp042": "exp042.analysis/v4",
    "exp044": "exp044.analysis/v1",
    "exp046": "exp046.analysis/v2",
    "exp049": "exp049.analysis/v1",
    "exp054": "exp054.analysis/v2",
    "exp082": "exp082.analysis/v2",
    "exp117": "exp117.analysis/v3",
    "exp123": "exp123.overview.analysis/v1",
    "exp173": "exp173.analysis/v1",
}


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key].copy() for key in archive.files}
    for key, value in result.items():
        if value.dtype.kind not in "biufUS" or (
            value.dtype.kind in "f" and np.isinf(value).any()
        ):
            raise ValueError(f"Invalid array {key} in {path}")
    return {
        key: value.item() if value.ndim == 0 else value for key, value in result.items()
    }


def save_coordinates(directory, document):
    """Keep arrays losslessly, including legitimate undefined autocorrelation values."""
    retained = {}

    def pack(value):
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biuf" or np.isinf(value).any():
                raise ValueError("Coordinates require finite or NaN numerical arrays")
            key = f"array_{len(retained):04d}"
            retained[key] = value
            return {"__array__": key}
        if isinstance(value, np.generic):
            return pack(value.item())
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value):
                return {"__float__": "nan"}
            raise ValueError("Infinite coordinate")
        if isinstance(value, dict):
            return {str(key): pack(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [pack(item) for item in value]
        return value

    packed = pack(document)
    write_json_atomic(directory / "coordinates.json", packed)
    np.savez_compressed(directory / "arrays.npz", **retained)


def load_coordinates(directory, *, json_name="coordinates.json"):
    used = set()
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:

        def unpack(value):
            if isinstance(value, dict) and set(value) == {"__array__"}:
                key = value["__array__"]
                if key not in archive:
                    raise ValueError(f"Missing coordinate array: {key}")
                result = archive[key].copy()
                if result.dtype.kind not in "biuf" or np.isinf(result).any():
                    raise ValueError(f"Invalid coordinate array: {key}")
                used.add(key)
                return result
            if value == {"__float__": "nan"}:
                return float("nan")
            if isinstance(value, dict):
                return {key: unpack(item) for key, item in value.items()}
            if isinstance(value, list):
                return [unpack(item) for item in value]
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Invalid coordinate scalar")
            return value

        result = unpack(load_json(directory / json_name))
        if used != set(archive.files):
            raise ValueError("Unreferenced coordinate arrays")
    return result


def source_documents(inputs, read, upstream):
    documents = {}
    for exp in (*SCHEMAS, "exp171", "exp174"):
        run = inputs[exp]
        name = {
            "exp082": "numbers.json",
            "exp123": "metrics.json",
            "exp173": "numbers.json",
            "exp174": "numbers.json",
            "exp054": "evidence.json",
        }.get(exp, "results.json")
        document = read(run, name)
        if exp == "exp171":
            if document.get("execution_backend") != "snnlab.sim.train":
                raise ValueError("Expected native exp171 training analysis")
        elif exp == "exp174":
            if not isinstance(document.get("configuration"), dict) or not isinstance(
                document.get("conditions"), list
            ):
                raise ValueError("Expected decision-budget coordinates")
        elif document.get("schema") != SCHEMAS[exp]:
            raise ValueError(f"Unsupported {exp} source schema")
        documents[exp] = document
        if exp in {"exp037", "exp038", "exp042", "exp044", "exp049"}:
            compute = upstream(run, "compute", exp, "compute")
            imported = (
                compute.details["execution"]["configuration"].get("schema")
                == "pinglab.completed-hpc-import/v1"
            )
            if imported:
                envelope = read(compute, "evidence.json")
                if (
                    envelope.get("schema")
                    != f"{exp}.compute/v{2 if exp == 'exp037' else 1}"
                    or document.get("recipe") != envelope.get("recipe")
                    or document.get("measurement", {}).get("schema")
                    != f"{exp}.measurement/v{2 if exp in {'exp037', 'exp038'} else 1}"
                ):
                    raise ValueError(f"{exp} retained scientific configuration differs")
            elif (
                document.get("measurement") != run.details["execution"]["configuration"]
            ):
                raise ValueError(f"{exp} measurement configuration differs")
            recorded = document.get("recipe", document.get("config"))
            if (
                not imported
                and recorded != compute.details["execution"]["configuration"]
            ):
                raise ValueError(f"{exp} source recipe differs from its computation")

    return documents


def fields(row, *keys):
    """Retain the measurements used by the five displayed grids."""
    return {key: row[key] for key in keys}


def artificial_evidence(analysis, result, read_arrays, upstream):
    computed = upstream(analysis, "compute", "exp171", "compute")
    cfg = computed.details["execution"]["configuration"]
    if cfg != analysis.details["execution"]["configuration"] or (
        cfg.get("inhibition_method") != "poisson_moment_matched_v1"
        or cfg.get("seed") != 42
        or cfg.get("rate_target_hz") is not None
    ):
        raise ValueError("Artificial-inhibition source configuration differs")
    frontier = result.get("test_frontier", [])
    targets = {None, 1.0, 2.5, 5.0, 10.0, 25.0}
    if len(frontier) != 6 or {case.get("target_hz") for case in frontier} != targets:
        raise ValueError("Artificial-inhibition test frontier is incomplete")
    protocol = result.get("test_protocol", {})
    if (
        protocol.get("partition") != "official_mnist_test"
        or protocol.get("samples") != 1000
        or protocol.get("checkpoint_role") != "final_epoch"
    ):
        raise ValueError("Expected the common final-checkpoint test protocol")
    for case in frontier:
        for model in ("coba", "ping"):
            control = case["controls"][model]
            if control.get("seed") != 42 or control.get("samples") != 1000:
                raise ValueError(
                    "Artificial-inhibition controls must use the same test protocol"
                )
        for point in (case["test"], *case["controls"].values()):
            if not (
                0 <= point["accuracy_pct"] <= 100
                and np.isfinite(point["e_rate_hz"])
                and point["e_rate_hz"] >= 0
            ):
                raise ValueError("Invalid artificial-inhibition frontier coordinates")
    history = result.get("history", [])
    if [row["epoch"] for row in history] != list(range(cfg["epochs"] + 1)):
        raise ValueError("Incomplete artificial-inhibition learning curve")
    recording = read_arrays(computed, "raster.npz")
    steps = round(cfg["duration_ms"] / cfg["dt_ms"])
    selected = {key: recording[key] for key in ("E_spikes", "artificial_events")}
    if any(value.shape != (steps, cfg["n_e"]) for value in selected.values()):
        raise ValueError("Artificial-inhibition raster dimensions differ")
    if any(
        not np.isfinite(value).all() or np.any(value < 0) for value in selected.values()
    ):
        raise ValueError("Invalid artificial-inhibition events")
    return dict(
        history=[fields(row, "epoch", "accuracy_pct") for row in history],
        frontier=[
            dict(
                target_hz=row["target_hz"],
                test=fields(row["test"], "accuracy_pct", "e_rate_hz"),
                controls={
                    model: fields(row["controls"][model], "accuracy_pct", "e_rate_hz")
                    for model in ("coba", "ping")
                },
            )
            for row in frontier
        ],
        raster=selected,
        raster_selection=fields(
            result["raster"],
            "label",
            "predicted",
            "original_index",
            "shared_sensory_sha256",
        ),
        configuration=fields(cfg, "n_e", "dt_ms", "duration_ms"),
        baseline_epoch=cfg["source_checkpoints"]["coba"]["epoch"],
    )


def pool_evidence(analysis, result, upstream):
    computed = upstream(analysis, "compute", "exp173", "compute")
    cfg = result["configuration"]
    recorded = computed.details["execution"]["configuration"]
    # Retained scientific settings keep the bank's pre-consolidation identity.
    if {key: value for key, value in cfg.items() if key != "source_run"} != {
        key: value for key, value in recorded.items() if key != "source_run"
    }:
        raise ValueError("Inhibitory-pool analysis and compute settings differ")
    if computed.details["inputs"]["bank"]["run_id"] != recorded["source_run"]:
        raise ValueError("Inhibitory-pool computation lacks its recorded bank")
    if analysis.details["execution"]["configuration"] != {
        "aggregation": cfg["rate_aggregation"]
    }:
        raise ValueError("Inhibitory-pool aggregation differs")
    rows = result["rates"]
    if (
        [row["n_i"] for row in rows] != cfg["pool_sizes"]
        or cfg["pool_sizes"] != sorted(set(cfg["pool_sizes"]))
        or cfg["pool_sizes"][-1] != cfg["original_n_i"]
    ):
        raise ValueError("Inhibitory-pool size grid differs")
    for row in rows:
        accuracy = row["test_accuracy"]
        if (
            row["n_i"] <= 0
            or row["ei_multiplier"] != 1
            or row["ie_multiplier"] != cfg["original_n_i"] / row["n_i"]
        ):
            raise ValueError("Inhibitory-pool compensation differs")
        if (
            accuracy["images"] != cfg["accuracy_images"]
            or not 0 <= accuracy["correct"] <= accuracy["images"]
            or accuracy["percent"] != 100 * accuracy["correct"] / accuracy["images"]
        ):
            raise ValueError("Invalid inhibitory-pool test accuracy")
        for population in ("E", "I"):
            rate = row[population]
            if rate["images"] != 1 or rate["draws"] != 1 or rate["total_spikes"] < 0:
                raise ValueError("Expected single-image inhibitory-pool rates")
    rates = {
        pop: [
            r[pop]["total_spikes"]
            / (r[pop]["images"] * r[pop]["draws"] * cfg["duration_ms"] / 1000)
            for r in rows
        ]
        for pop in ("E", "I")
    }
    rates["E+I"] = [e + i for e, i in zip(rates["E"], rates["I"], strict=True)]
    return dict(
        sizes=cfg["pool_sizes"],
        population_rates=rates,
        accuracy=[r["test_accuracy"]["percent"] for r in rows],
        gains=[fields(r, "ei_multiplier", "ie_multiplier") for r in rows],
    )


def budget_evidence(analysis, result, read_arrays, upstream):
    computed = upstream(analysis, "compute", "exp174", "compute")
    cfg = result["configuration"]
    recorded = computed.details["execution"]["configuration"]
    # Scientific settings retain the bank identity from before consolidation.
    if {key: value for key, value in cfg.items() if key != "bank_run"} != {
        key: value for key, value in recorded.items() if key != "bank_run"
    }:
        raise ValueError("Decision-budget analysis and compute settings differ")
    if computed.details["inputs"]["bank"]["run_id"] != recorded["bank_run"]:
        raise ValueError("Decision-budget computation lacks its recorded bank")
    threshold = cfg["threshold_accuracy"]
    if (
        analysis.details["execution"]["configuration"]
        != {"threshold_accuracy": threshold}
        or threshold != 0.8
    ):
        raise ValueError("Expected the sustained 80% accuracy threshold")
    if [row["kind"] for row in result["conditions"]] != ["coba", "ping", "artificial"]:
        raise ValueError("Incomplete decision-budget model comparison")
    raw = read_arrays(analysis, "curves.npz")
    curves = {
        key: value
        for key, value in raw.items()
        if key == "time_ms" or key.endswith(("_accuracy", "_e_spikes"))
    }
    if any(
        value.shape != (cfg["steps"],) or not np.isfinite(value).all()
        for value in curves.values()
    ):
        raise ValueError("Invalid decision-budget time series")
    if not np.allclose(curves["time_ms"], (np.arange(cfg["steps"]) + 1) * cfg["dt_ms"]):
        raise ValueError("Decision-budget time grid differs")
    for row in result["conditions"]:
        accuracy, spikes = (
            curves[row["kind"] + "_accuracy"],
            curves[row["kind"] + "_e_spikes"],
        )
        if (
            np.any((accuracy < 0) | (accuracy > 1))
            or np.any(spikes < 0)
            or np.any(np.diff(spikes) < 0)
        ):
            raise ValueError("Invalid decision accuracy or cumulative spike count")
        if row["latency_ms"] is None:
            if accuracy[-1] >= threshold:
                raise ValueError("Decision threshold was reached but not recorded")
            continue
        index = int(round(row["latency_ms"] / cfg["dt_ms"])) - 1
        if not 0 <= index < cfg["steps"] or not np.isclose(
            curves["time_ms"][index], row["latency_ms"]
        ):
            raise ValueError("Decision latency is outside the saved time grid")
        if (
            not np.all(accuracy[index:] >= threshold)
            or (index > 0 and accuracy[index - 1] >= threshold)
            or not np.isclose(spikes[index], row["e_spikes_at_threshold"])
        ):
            raise ValueError("Saved sustained-threshold coordinates differ")
    return dict(
        numbers=dict(
            configuration=fields(cfg, "duration_ms", "dt_ms"),
            conditions=[
                fields(r, "kind", "latency_ms", "e_spikes_at_threshold")
                for r in result["conditions"]
            ],
        ),
        curves=curves,
    )


def decay_evidence(analysis, dynamics, read, upstream):
    computed = upstream(analysis, "compute", "exp123", "compute")
    cfg = analysis.details["execution"]["configuration"]
    sweep = {
        **computed.details["execution"]["configuration"]["sweep"],
        "shared_sweep": True,
    }
    if (
        cfg.get("schema") != "exp123.shared.measurement/v1"
        or cfg["sweep"] != sweep
        or any(dynamics["design"].get(key) != value for key, value in sweep.items())
    ):
        raise ValueError("Inhibitory-decay sweep configurations differ")
    conditions = dynamics["design"]["conditions"]
    rows = dynamics["summaries"]
    taus = sweep["tau_gaba_ms"]
    if (
        [row["axis_value"] for row in rows] != taus
        or [row["axis_value"] for row in conditions] != taus
        or any(row["sweep"] != "tau" for row in rows)
    ):
        raise ValueError("Incomplete inhibitory-decay overview coordinates")
    metrics = (
        "psd_frequency_hz",
        "participation_e_pct",
        "e_spikes_per_second",
        "rhythmicity_contrast",
    )
    if any(not np.isfinite(row[key]) for row in rows for key in metrics):
        raise ValueError("Invalid inhibitory-decay overview coordinate")
    target = read(analysis, "target_accuracy.json")
    if (
        target.get("schema") != "exp123.target.accuracy/v1"
        or target.get("target_accuracy_pct") != 80
        or cfg["target_accuracy_pct"] != 80
    ):
        raise ValueError("Expected the first-crossing 80% frontier")
    points = target["points"]
    frequencies = target["frequency_by_setting"]
    if (
        [row["tau_gaba_ms"] for row in points] != taus
        or [row["tau_gaba_ms"] for row in frequencies] != taus
        or not np.all(np.diff([row["mean_frequency_hz"] for row in frequencies]) < 0)
    ):
        raise ValueError("Inhibitory-decay frontier grid or frequency scale differs")
    if target["frontier"] != sorted(
        [row for row in points if row["on_frontier"]],
        key=lambda row: row["mean_network_spikes"],
    ):
        raise ValueError("Frontier differs from the saved selected coordinates")
    return dict(
        dynamics=dict(
            summaries=[
                fields(r, "axis_value", "participation_e_pct", "rhythmicity_contrast")
                for r in rows
            ]
        ),
        target=fields(
            target, "target_accuracy_pct", "frequency_by_setting", "frontier"
        ),
    )


def loop_rhythmicity(source, document, upstream, read):
    rhythmicity = document["rhythmicity"]
    strengths = document["recipe"]["ei_rasters"]
    if "source_run_id" in rhythmicity:
        pin = source.details["inputs"].get("rhythmicity_compute")
        if pin != {"run_id": rhythmicity["source_run_id"]}:
            raise ValueError("Rhythmicity compute dependency differs")
        computed = upstream(source, "rhythmicity_compute", "exp038", "compute")
        envelope = read(computed, "evidence.json")
        strengths = document["recipe"]["ei_strengths"]
        if (
            envelope.get("schema") != "exp038.rhythmicity-compute/v1"
            or rhythmicity["strengths"] != strengths
            or rhythmicity["execution"] != envelope["configuration"]
            or [job["ei_strength"] for job in envelope["jobs"]] != strengths
            or any(
                row.get("source_run_id") != computed.run_id
                for row in rhythmicity["rows"]
            )
        ):
            raise ValueError("Complete rhythmicity sweep differs")
    if (
        rhythmicity["configuration"] != document["measurement"]["rhythmicity"]
        or [row["ei_strength"] for row in rhythmicity["rows"]] != strengths
    ):
        raise ValueError("Rhythmicity configuration or strength grid differs")
    if source.details["execution"]["configuration"] != document["measurement"]:
        raise ValueError("Rhythmicity analysis measurement differs")
    return [fields(row, "ei_strength", "contrast") for row in rhythmicity["rows"]]


def imported_dynamics(inputs, documents, read_arrays):
    """Consume parent-owned raster spectra and response measurements; never derive them."""
    baseline, artificial = (
        documents["exp025"]["dynamics"],
        documents["exp171"]["matched_dynamics"],
    )
    match = artificial["configuration"]
    if match["anchor_input_sha256"] != baseline["anchor_input_sha256"]:
        raise ValueError("A/B/C do not use the same sensory input")
    if (
        match["digit"] != 0
        or match["image_index"] != baseline["configuration"]["image_index"]
    ):
        raise ValueError("A/B/C image identities differ")
    if match["input_rates_hz"] != baseline["configuration"]["input_rates_hz"]:
        raise ValueError("Parent input-rate grids differ")
    raw = read_arrays(inputs["exp025"], "dynamics_spectra.npz")
    if baseline["spectrum_normalization"] != artificial["spectrum_normalization"]:
        raise ValueError("Parent PSD normalization policies differ")
    normalization = baseline["spectrum_normalization"]
    if normalization.get("normalization") != "unit_area" or normalization.get(
        "band_hz"
    ) != [5.0, 150.0]:
        raise ValueError("Expected unit-area spectra over 5–150 Hz")
    spectra = {
        kind: {
            key: raw[kind + "__" + key]
            for key in ("frequency_hz", "density", "band_normalized_density")
        }
        for kind in ("coba", "ping")
    }
    spectra["artificial"] = read_arrays(inputs["exp171"], "raster_spectrum.npz")
    for values in spectra.values():
        if (
            values["frequency_hz"].shape != values["density"].shape
            or not np.isfinite(values["density"]).all()
            or np.any(values["density"] < 0)
        ):
            raise ValueError("Invalid parent spectrum")
        if not np.array_equal(values["frequency_hz"], spectra["coba"]["frequency_hz"]):
            raise ValueError("Parent PSD frequency grids differ")
        band = (values["frequency_hz"] >= 5) & (values["frequency_hz"] <= 150)
        relative = values["band_normalized_density"]
        if (
            relative.shape != values["density"].shape
            or not np.isfinite(relative).all()
            or np.any(relative < 0)
        ):
            raise ValueError("Invalid normalized parent PSD")
        if not np.isclose(
            np.trapezoid(relative[band], values["frequency_hz"][band]), 1.0, rtol=1e-12
        ):
            raise ValueError("Parent PSD band area differs from one")
    for key in ("e_rate_hz", "artificial_event_rate_hz"):
        values = np.asarray(artificial[key])
        if (
            values.shape != (len(match["input_rates_hz"]),)
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError(f"Incomplete artificial-I response: {key}")
    return dict(
        configuration=fields(baseline["configuration"], "input_rates_hz"),
        spectra={
            k: fields(v, "frequency_hz", "band_normalized_density")
            for k, v in spectra.items()
        },
        rates={
            "coba": fields(baseline["rates"]["coba"], "e", "i"),
            "ping": fields(baseline["rates"]["ping"], "e", "i"),
            "artificial": dict(
                e=artificial["e_rate_hz"], events=artificial["artificial_event_rate_hz"]
            ),
        },
        source_checkpoints=baseline["source_checkpoints"],
        anchor_validation=baseline["anchor_validation"],
        matched_input=fields(match, "image_index", "anchor_input_sha256"),
        spectrum_normalization=normalization,
    )


def _spiking_frequency_medians(
    document: dict, tau_grid: list[float]
) -> dict[float, float]:
    if document.get("schema") != "exp041.analysis/v1":
        raise ValueError("unsupported exp041 frequency analysis")
    rows = document.get("results", [])
    expected = {(tau, seed) for tau in tau_grid for seed in (42, 43, 44)}
    observed = [(row.get("tau_gaba_ms"), row.get("seed")) for row in rows]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("exp180 requires all 18 exp041 frequency rows")
    if any(
        not np.isfinite(row.get("f_gamma_hz", np.nan)) or row["f_gamma_hz"] <= 0
        for row in rows
    ):
        raise ValueError("invalid exp041 frequencies")
    # Three saved points per decay. Plot the middle observation in each triplet.
    return {
        tau: sorted(row["f_gamma_hz"] for row in rows if row["tau_gaba_ms"] == tau)[1]
        for tau in tau_grid
    }


def measure(export, records, scratch):
    entries = load_json(export / "tasks.json")
    if (
        set(entries) != set(recipe.TASKS)
        or load_json(export / "selection.json") != records.fingerprints
    ):
        raise ValueError("Incomplete task inventory or changed source pins")
    inputs = {}
    with working_set(scratch, records):
        parts = {}
        for name, task in recipe.TASKS.items():
            entry = entries[name]
            expected = {k: [p.run_id for p in parts[k]] for k in task.needs}
            if (
                entry["needs"] != expected
                or entry["source_hashes"] != records.hashes(name)
                or entry.get("precision") != records.configuration.get("precision")
            ):
                raise ValueError(f"Stale dependencies for {name}")
            parts[name] = compute.open_parts(export / name, entry, records)
        for name, task in recipe.TASKS.items():
            print(f"Measuring {name}", flush=True)
            module = recipe.adapter(name, "analyse")
            main = parts[name][0].run_id
            if name == "baseline":
                inputs[task.protocol] = compute.baseline_data(parts[name], records)
                continue
            if name == "artificial":
                baseline = inputs["exp025"]
                result = dataset.test_frontier(
                    parts[name][1],
                    load_json(baseline.file("results.json"))["results"],
                    records,
                )
                identity = module.analyse_matched_input(main, baseline, result)
            elif name == "loop_strength":
                identity = module.extend_analysis(
                    module.analyse(main), rhythmicity_source=parts[name][1].run_id
                )
            elif name == "participation":
                identity = module.analyse(main, inputs["exp041"].run_id)
            else:
                identity = module.analyse(main)
            inputs[task.protocol] = records[identity]
        return assemble(records.configuration, inputs, records, entries)


def theoretical_inputs(inputs, documents, upstream, read):
    s54 = inputs["exp054"]
    c54 = upstream(s54, "compute", "exp054", "compute")
    d54 = documents["exp054"]
    if (
        d54["recipe"] != s54.details["execution"]["configuration"]
        or d54["recipe"] != c54.details["execution"]["configuration"]
    ):
        raise ValueError("Coupling analysis and computation configurations differ")
    if (len(d54["grid"]), {len(row) for row in d54["grid"]}) != (11, {11}):
        raise ValueError("Coupling grid must contain 11 × 11 cells")
    s117 = inputs["exp117"]
    c117 = upstream(s117, "compute", "exp117", "compute")
    if (
        documents["exp117"]["configuration"]
        != s117.details["execution"]["configuration"]
        or documents["exp117"]["configuration"]
        != c117.details["execution"]["configuration"]
    ):
        raise ValueError("Mean-field analysis and computation configurations differ")
    theory = read(s117, "plot_coordinates.json")
    if theory.get("schema") != "exp117.plot-coordinates/v4":
        raise ValueError("Unsupported mean-field coordinates")

    return d54, theory


def assemble(cfg, inputs, records, entries):
    def read(run, name):
        return load_json(run.file(name))

    def read_arrays(run, name):
        return arrays(run.file(name))

    def upstream(run, role, experiment, stage):
        ref = run.details.get("inputs", {}).get(role)
        if not isinstance(ref, dict) or set(ref) != {"run_id"}:
            raise ValueError(f"Missing explicit {role} input in {run.run_id}")
        if ref["run_id"] not in run.record["depends_on"]:
            raise ValueError("Scientific input is absent from depends_on")
        parent = records[ref["run_id"]]
        if parent.record["experiment"] != experiment or parent.record["stage"] != stage:
            raise ValueError("Cross-task evidence mismatch")
        inputs[parent.run_id] = parent
        return parent

    documents = source_documents(inputs, read, upstream)

    d54, theory = theoretical_inputs(inputs, documents, upstream, read)
    s25 = inputs["exp025"]

    d38 = documents["exp038"]
    rhythmicity = loop_rhythmicity(inputs["exp038"], d38, upstream, read)

    sweeps = documents["exp042"]["aggregate"]
    jitter = {
        key: [
            fields(r, "sigma_ms", "e_rate_hz", "acc")
            for r in sweeps[key]
            if r["sigma_ms"] <= 14
        ]
        for key in ("cell_jitter_sweep", "jitter_sweep")
    }

    s82 = inputs["exp082"]
    c82 = upstream(s82, "compute", "exp082", "compute")
    d82 = documents["exp082"]
    showcase = (
        upstream(s82, "showcase", "exp082", "compute")
        if "showcase" in s82.details["inputs"]
        else c82
    )
    selection = d82["showcase_selection"]
    example = "original" if "original" in selection["selected"] else "hero"
    stream_meta = read(showcase, f"streams/{example}/stream.json")
    stream = {
        **read_arrays(showcase, f"streams/{example}/recording.npz"),
        **d82[example + "_stream"],
    }
    for key in ("conditions", "boundaries", "labels"):
        if stream_meta[key] != stream[key]:
            raise ValueError("Stream recording and analysis selection differ")
    display = read_arrays(s82, "display.npz")
    stream["probabilities"] = display[example + "_probabilities"]
    stream["dt_ms"] = c82.details["execution"]["configuration"]["dt_ms"]
    if (
        stream["probabilities"].shape != (stream["boundaries"][-1], 10)
        or not np.isfinite(stream["probabilities"]).all()
    ):
        raise ValueError("Invalid saved stream display coordinates")
    candidate = selection["candidates"][selection["selected"][example]]
    if stream["correct"] != candidate["correct"]:
        raise ValueError("Saved stream differs from recorded predictions")

    runner_up = []
    for start, stop, label in zip(
        stream["boundaries"][:-1],
        stream["boundaries"][1:],
        stream["labels"],
        strict=True,
    ):
        counts = stream["spikes_out"][start:stop].sum(axis=0)
        order = np.argsort(-counts.astype(float), kind="stable")
        runner_up.append(int(next(k for k in order if k != label)))
    stream = fields(
        stream,
        "pixels",
        "spikes_e",
        "spikes_i",
        "boundaries",
        "conditions",
        "labels",
        "probabilities",
        "dt_ms",
    )
    stream["runner_up"] = runner_up

    coordinates = dict(
        schema="exp180.coordinates/v2",
        onset=dict(
            grid=[
                [fields(cell, "rate_hz", "rate_i_hz", "contrast") for cell in row]
                for row in d54["grid"]
            ],
            theory=theory,
            frequencies=[
                fields(r, "seed", "tau_gaba_ms", "f_gamma_hz")
                for r in documents["exp041"]["results"]
            ],
            median_hz=_spiking_frequency_medians(
                documents["exp041"], cfg["tau_grid_ms"]
            ),
        ),
        classifiers=dict(
            baseline=documents["exp025"]["plot_data"]["baseline"],
            rasters={
                model: read_arrays(s25, f"raster__{model}.npz")
                for model in ("coba", "ping")
            },
            artificial=artificial_evidence(
                inputs["exp171"], documents["exp171"], read_arrays, upstream
            ),
        ),
        loop_transfer=dict(points=d38["ei_sweep_summary"], rhythmicity=rhythmicity),
        training=fields(documents["exp049"]["plot_data"], "outcomes"),
        participation=fields(documents["exp046"], "per_tau_equal_network"),
        perturbations=fields(
            documents["exp037"]["plot_data"],
            "use_pct",
            "relative_test_baseline",
            "panels",
        ),
        jitter=jitter,
        timestep=documents["exp044"]["aggregate"],
        streams=dict(
            stream=stream,
            summary=fields(d82["plot_data"], "durations", "rates", "grid"),
        ),
        pool_reduction=pool_evidence(inputs["exp173"], documents["exp173"], upstream),
        decision_budget=budget_evidence(
            inputs["exp174"], documents["exp174"], read_arrays, upstream
        ),
        decay_tradeoff=decay_evidence(
            inputs["exp123"], documents["exp123"], read, upstream
        ),
    )
    coordinates["classifiers"]["dynamics"] = imported_dynamics(
        inputs, documents, read_arrays
    )
    numbers = dict(
        schema="exp180.sources/v3",
        sources=cfg["sources"],
        tasks={
            k: dict(origin=e["origin"], parts=[p["record"]["id"] for p in e["parts"]])
            for k, e in entries.items()
        },
    )
    if example == "original":
        numbers["stream_example"] = dict(
            original=candidate, selected=selection["selected"]
        )
    return coordinates, numbers


def compare(expected, actual, path=""):
    """Fail migration on any changed scientific value, including undefined masks."""
    if isinstance(expected, dict):
        previous = dict(expected)
        if path == "/classifiers/dynamics":
            previous.pop("parents", None)
        current = {str(k): v for k, v in actual.items()}
        if previous.keys() != current.keys():
            raise ValueError(
                f"Changed fields at {path}: {previous.keys() ^ current.keys()}"
            )
        for key, value in previous.items():
            compare(value, current[key], f"{path}/{key}")
    elif isinstance(expected, list):
        for i, (before, after) in enumerate(zip(expected, actual, strict=True)):
            compare(before, after, f"{path}/{i}")
    else:
        np.testing.assert_equal(actual, expected, err_msg=path)


def publish(selected, data, numbers):
    target_dir = REPO / "experiments" / recipe.SLUG / "data/live"
    stage_inputs = {"compute": selected}
    with replacement(target_dir) as candidate:
        recording_input = stage_inputs["compute"]
        recording_input.check_unchanged()
        shutil.copytree(
            recording_input.directory,
            candidate / "compute",
            copy_function=os.link
            if recording_input.directory == target_dir / "compute"
            else shutil.copy2,
        )
        write_analysis(candidate, selected, data, numbers)


def write_analysis(candidate, selected, data, numbers):
    stage_inputs = {"compute": selected}
    result_dir = candidate / "analyse"
    result_dir.mkdir(exist_ok=True)
    trial_metadata = describe_trial(
        recipe.SLUG,
        "analyse",
        selected.details["execution"]["configuration"],
        stage_inputs,
    )
    save_coordinates(result_dir, data)
    write_json_atomic(result_dir / "numbers.json", numbers)
    if not any(result_dir.iterdir()):
        raise ValueError("No results produced")
    for input_record in stage_inputs.values():
        input_record.check_unchanged()
    write_json_atomic(result_dir / "details.json", trial_metadata)
    write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
    write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))


def analyse():
    import tempfile

    slot = REPO / "experiments" / recipe.SLUG / "data/live"
    with (
        operation_lock(slot.parent),
        tempfile.TemporaryDirectory(dir=slot.parent) as scratch,
    ):
        selected = read_recording(slot / "compute")
        cfg = selected.details["execution"]["configuration"]
        legacy = cfg["schema"] == "exp180.recipe/v21"
        records = dataset.sources(
            "archive" if legacy else cfg["source_mode"], legacy=legacy
        )
        if cfg != records.configuration or selected.details["inputs"] != {
            key: source.reference for key, source in records.originals.items()
        }:
            raise ValueError("Different source configuration for reanalysis")
        data, numbers = measure(selected.export, records, Path(scratch))
        records.check_unchanged()
        publish(selected, data, numbers)


if __name__ == "__main__":
    analyse()
