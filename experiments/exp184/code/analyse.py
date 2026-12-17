"""Import validated scientific coordinates and recorded spikes, never figure assets."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "libraries"))

import math

import numpy as np
from pingstore.library import (
    PingstoreError,
    load_json,
    operation_lock,
    source_run,
    write_json_atomic,
)
from pingstore.live import live_stage, read_stage, workspace

from experiments.exp184.code import compute, recipe

SCHEMAS = {
    "exp023": "exp023.analysis/v1",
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
}


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key].copy() for key in archive.files}
    for key, value in result.items():
        if value.dtype.kind not in "biufUS" or (
            value.dtype.kind in "f" and np.isinf(value).any()
        ):
            raise PingstoreError(f"Invalid array {key} in {path}")
    return {
        key: value.item() if value.ndim == 0 else value for key, value in result.items()
    }


def save_coordinates(directory, document):
    """Keep arrays losslessly, including legitimate undefined autocorrelation values."""
    retained = {}

    def pack(value):
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biuf" or np.isinf(value).any():
                raise PingstoreError(
                    "Coordinates require finite or NaN numerical arrays"
                )
            key = f"array_{len(retained):04d}"
            retained[key] = value
            return {"__array__": key}
        if isinstance(value, np.generic):
            return pack(value.item())
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value):
                return {"__float__": "nan"}
            raise PingstoreError("Infinite coordinate")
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
                    raise PingstoreError(f"Missing coordinate array: {key}")
                result = archive[key].copy()
                if result.dtype.kind not in "biuf" or np.isinf(result).any():
                    raise PingstoreError(f"Invalid coordinate array: {key}")
                used.add(key)
                return result
            if value == {"__float__": "nan"}:
                return float("nan")
            if isinstance(value, dict):
                return {key: unpack(item) for key, item in value.items()}
            if isinstance(value, list):
                return [unpack(item) for item in value]
            if isinstance(value, float) and not math.isfinite(value):
                raise PingstoreError("Invalid coordinate scalar")
            return value

        result = unpack(load_json(directory / json_name))
        if used != set(archive.files):
            raise PingstoreError("Unreferenced coordinate arrays")
    return result


def source_documents(inputs, read, upstream):
    documents = {}
    for exp in recipe.SOURCES:
        run = inputs[exp]
        name = {
            "exp082": "numbers.json",
            "exp054": "evidence.json",
        }.get(exp, "results.json")
        document = read(run, name)
        if exp == "exp171":
            if document.get("execution_backend") != "snnlab.sim.train":
                raise PingstoreError("Expected native exp171 training analysis")
        elif document.get("schema") != SCHEMAS[exp]:
            raise PingstoreError(f"Unsupported {exp} source schema")
        documents[exp] = document
        if exp not in {
            "exp025",
            "exp041",
            "exp046",
            "exp054",
            "exp117",
            "exp082",
            "exp171",
        }:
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
                    raise PingstoreError(
                        f"{exp} retained scientific configuration differs"
                    )
            elif (
                document.get("measurement") != run.details["execution"]["configuration"]
            ):
                raise PingstoreError(f"{exp} measurement configuration differs")
            recorded = document.get("recipe", document.get("config"))
            if (
                not imported
                and recorded != compute.details["execution"]["configuration"]
            ):
                raise PingstoreError(
                    f"{exp} source recipe differs from its computation"
                )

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
        raise PingstoreError("Artificial-inhibition source configuration differs")
    frontier = result.get("test_frontier", [])
    targets = {None, 1.0, 2.5, 5.0, 10.0, 25.0}
    if len(frontier) != 6 or {case.get("target_hz") for case in frontier} != targets:
        raise PingstoreError("Artificial-inhibition test frontier is incomplete")
    protocol = result.get("test_protocol", {})
    if (
        protocol.get("partition") != "official_mnist_test"
        or protocol.get("samples") != 1000
        or protocol.get("checkpoint_role") != "final_epoch"
    ):
        raise PingstoreError("Expected the common final-checkpoint test protocol")
    for case in frontier:
        for model in ("coba", "ping"):
            control = case["controls"][model]
            if control.get("seed") != 42 or control.get("samples") != 1000:
                raise PingstoreError(
                    "Artificial-inhibition controls must use the same test protocol"
                )
        for point in (case["test"], *case["controls"].values()):
            if not (
                0 <= point["accuracy_pct"] <= 100
                and np.isfinite(point["e_rate_hz"])
                and point["e_rate_hz"] >= 0
            ):
                raise PingstoreError(
                    "Invalid artificial-inhibition frontier coordinates"
                )
    history = result.get("history", [])
    if [row["epoch"] for row in history] != list(range(cfg["epochs"] + 1)):
        raise PingstoreError("Incomplete artificial-inhibition learning curve")
    recording = read_arrays(computed, "raster.npz")
    steps = round(cfg["duration_ms"] / cfg["dt_ms"])
    selected = {key: recording[key] for key in ("E_spikes", "artificial_events")}
    if any(value.shape != (steps, cfg["n_e"]) for value in selected.values()):
        raise PingstoreError("Artificial-inhibition raster dimensions differ")
    if any(
        not np.isfinite(value).all() or np.any(value < 0) for value in selected.values()
    ):
        raise PingstoreError("Invalid artificial-inhibition events")
    raster = result["raster"]
    if (
        raster["input_partition"],
        raster["original_index"],
        raster["label"],
        raster["predicted"],
    ) != ("official_mnist_test", 3, 0, 0):
        raise PingstoreError("Figure 3C requires the matched test zero")
    return dict(
        history=[fields(row, "epoch", "accuracy_pct") for row in history],
        frontier=frontier,
        raster=selected,
        raster_selection=result["raster"],
        configuration=cfg,
        baseline_epoch=cfg["source_checkpoints"]["coba"]["epoch"],
    )


def loop_rhythmicity(source, document, upstream, read):
    rhythmicity = document["rhythmicity"]
    strengths = document["recipe"]["ei_rasters"]
    if "source_run_id" in rhythmicity:
        pin = source.details["inputs"].get("rhythmicity_compute")
        if pin != {"run_id": rhythmicity["source_run_id"]}:
            raise PingstoreError("Rhythmicity compute dependency differs")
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
            raise PingstoreError("Complete rhythmicity sweep differs")
    if (
        rhythmicity["configuration"] != document["measurement"]["rhythmicity"]
        or [row["ei_strength"] for row in rhythmicity["rows"]] != strengths
    ):
        raise PingstoreError("Rhythmicity configuration or strength grid differs")
    if source.details["execution"]["configuration"] != document["measurement"]:
        raise PingstoreError("Rhythmicity analysis measurement differs")
    return [fields(row, "ei_strength", "contrast") for row in rhythmicity["rows"]]


def _spiking_frequency_medians(
    document: dict, tau_grid: list[float]
) -> dict[float, float]:
    if document.get("schema") != "exp041.analysis/v1":
        raise PingstoreError("unsupported exp041 frequency analysis")
    rows = document.get("results", [])
    expected = {(tau, seed) for tau in tau_grid for seed in (42, 43, 44)}
    observed = [(row.get("tau_gaba_ms"), row.get("seed")) for row in rows]
    if len(observed) != len(expected) or set(observed) != expected:
        raise PingstoreError("exp184 requires all 18 exp041 frequency rows")
    if any(
        not np.isfinite(row.get("f_gamma_hz", np.nan)) or row["f_gamma_hz"] <= 0
        for row in rows
    ):
        raise PingstoreError("invalid exp041 frequencies")
    # Three saved points per decay. Plot the middle observation in each triplet.
    return {
        tau: sorted(row["f_gamma_hz"] for row in rows if row["tau_gaba_ms"] == tau)[1]
        for tau in tau_grid
    }


def stream_accuracy(d82):
    """Check each quoted stream score against all three recorded seeds."""
    summary = d82["plot_data"]
    accuracy = {}
    for duration, rate in [(25, 25), (200, 25), (200, 0.5), (200, 5)]:
        rows = [
            row
            for row in d82["grid_per_seed"]
            if row["duration_ms"] == duration and row["rate_hz"] == rate
        ]
        saved = summary["grid"][summary["rates"].index(rate)][
            summary["durations"].index(duration)
        ]
        if sorted(r["seed"] for r in rows) != [42, 43, 44] or not np.isclose(
            np.mean([row["accuracy"] for row in rows]), saved
        ):
            raise PingstoreError("Stream grid and replicate scores disagree")
        accuracy[f"stream-{duration}-{rate}"] = saved
    return accuracy


def missing_snapshots(frontier):
    """Preserve the manuscript's explicit unavailable cells for this selection."""
    paths = {
        model: f"frontier/{model}__off__seed42/inference/start/snapshot.json"
        for model in ("coba", "ping")
    }
    if any(frontier.file(path).is_file() for path in paths.values()):
        raise PingstoreError(
            "Snapshot availability changed. Review the manuscript parameter table."
        )
    return {"compute": frontier.reference, "unavailable_snapshots": paths}


def import_data(cfg):
    inputs = {
        exp: source_run(REPO / "experiments", identity, experiment=exp, stage="analyse")
        for exp, identity in cfg["sources"].items()
    }
    files = {}

    def read(run, name):
        files.setdefault(run.run_id, set()).add(name)
        return load_json(run.file(name))

    def read_arrays(run, name):
        files.setdefault(run.run_id, set()).add(name)
        return arrays(run.file(name))

    def upstream(run, role, experiment, stage):
        ref = run.details.get("inputs", {}).get(role)
        if not isinstance(ref, dict) or set(ref) != {"run_id"}:
            raise PingstoreError(f"Missing explicit {role} input in {run.run_id}")
        if ref["run_id"] not in run.record["depends_on"]:
            raise PingstoreError("Scientific input is absent from depends_on")
        parent = source_run(
            REPO / "experiments",
            ref["run_id"],
            experiment=experiment,
            stage=stage,
            reference=ref,
        )
        inputs[parent.run_id] = parent
        return parent

    documents = source_documents(inputs, read, upstream)

    s54 = inputs["exp054"]
    c54 = upstream(s54, "compute", "exp054", "compute")
    d54 = documents["exp054"]
    if (
        d54["recipe"] != s54.details["execution"]["configuration"]
        or d54["recipe"] != c54.details["execution"]["configuration"]
    ):
        raise PingstoreError("Coupling analysis and computation configurations differ")
    if (len(d54["grid"]), {len(row) for row in d54["grid"]}) != (11, {11}):
        raise PingstoreError("Manuscript coupling grid must contain 11 × 11 cells")
    s117 = inputs["exp117"]
    c117 = upstream(s117, "compute", "exp117", "compute")
    if (
        documents["exp117"]["configuration"]
        != s117.details["execution"]["configuration"]
        or documents["exp117"]["configuration"]
        != c117.details["execution"]["configuration"]
    ):
        raise PingstoreError(
            "Mean-field analysis and computation configurations differ"
        )
    theory = read(s117, "plot_coordinates.json")
    if theory.get("schema") != "exp117.plot-coordinates/v4":
        raise PingstoreError("Unsupported mean-field coordinates")

    s25 = inputs["exp025"]
    frontier = upstream(s25, "frontier_compute", "exp025", "compute")
    missing = missing_snapshots(frontier)

    d38 = documents["exp038"]
    rhythmicity = loop_rhythmicity(inputs["exp038"], d38, upstream, read)

    s82 = inputs["exp082"]
    c82 = upstream(s82, "compute", "exp082", "compute")
    d82 = documents["exp082"]
    showcase = (
        upstream(s82, "showcase", "exp082", "compute")
        if "showcase" in s82.details["inputs"]
        else c82
    )
    stream_meta = read(showcase, "streams/hero/stream.json")
    stream = {
        **read_arrays(showcase, "streams/hero/recording.npz"),
        **d82["hero_stream"],
    }
    for key in ("conditions", "boundaries", "labels"):
        if stream_meta[key] != stream[key]:
            raise PingstoreError("Stream recording and analysis selection differ")
    display = read_arrays(s82, "display.npz")
    stream["probabilities"] = display["hero_probabilities"]
    stream["dt_ms"] = c82.details["execution"]["configuration"]["dt_ms"]
    if (
        stream["probabilities"].shape != (stream["boundaries"][-1], 10)
        or not np.isfinite(stream["probabilities"]).all()
    ):
        raise PingstoreError("Invalid saved stream display coordinates")
    if stream["correct"] != [1] * 5:
        raise PingstoreError("Selected manuscript stream must classify all five digits")

    def split(values, prefix):
        return {
            key.split("__", 1)[1]: value
            for key, value in values.items()
            if key.startswith(prefix + "__")
        }

    c23 = upstream(inputs["exp023"], "compute", "exp023", "compute")
    spectra = read_arrays(inputs["exp023"], "spectra.npz")
    models = ("coba", "ping")
    jitter = read_arrays(inputs["exp042"], "rasters.npz")
    files[s54.run_id].add("arrays.npz")
    grid = load_coordinates(s54.export, json_name="evidence.json")["grid"]
    coordinates = dict(
        figure01=dict(
            results=documents["exp023"],
            recordings={
                m: read_arrays(c23, f"scope--{m}--recording.npz") for m in models
            },
            spectra={m: split(spectra, m) for m in models},
        ),
        schema="exp184.coordinates/v1",
        figure02=dict(
            grid=grid,
            configuration=d54["recipe"],
            theory=theory,
            frequencies=[
                fields(r, "seed", "tau_gaba_ms", "f_gamma_hz")
                for r in documents["exp041"]["results"]
            ],
            median_hz=_spiking_frequency_medians(
                documents["exp041"], cfg["tau_grid_ms"]
            ),
        ),
        figure03=dict(
            results=documents["exp025"],
            rasters={
                model: read_arrays(s25, f"raster__{model}.npz")
                for model in ("coba", "ping")
            },
            artificial=artificial_evidence(
                inputs["exp171"], documents["exp171"], read_arrays, upstream
            ),
        ),
        figure04=dict(points=d38["ei_sweep_summary"], rhythmicity=rhythmicity),
        figure05=documents["exp049"]["plot_data"],
        figure06=dict(rates=documents["exp041"], cycles=documents["exp046"]),
        figure07=documents["exp037"]["plot_data"],
        figure08=dict(
            results=documents["exp042"],
            rasters={
                m: {**v, **split(jitter, m)}
                for m, v in documents["exp042"]["rasters"].items()
            },
        ),
        figure09=documents["exp044"]["aggregate"],
        figure10=dict(stream=stream, summary=d82["plot_data"]),
    )
    numbers = dict(
        schema="exp184.sources/v1",
        stream_accuracy=stream_accuracy(d82),
        native_evidence=missing,
        sources={exp: inputs[exp].reference for exp in recipe.SOURCES},
        source_files={identity: sorted(names) for identity, names in files.items()},
    )
    return inputs, coordinates, numbers


def analyse():
    slot = workspace(REPO / "experiments", recipe.SLUG)
    with operation_lock(slot.parent):
        selected = read_stage(slot, "compute")
        cfg = selected.details["execution"]["configuration"]
        with live_stage(
            REPO, recipe.SLUG, "analyse", compute=selected, configuration=cfg
        ) as run:
            if compute.select_sources(cfg) != load_json(
                selected.file("selection.json")
            ):
                raise PingstoreError("Parent metadata changed since selection")
            inputs, coordinates, numbers = import_data(cfg)
            run.details["inputs"].update(
                {key: source.reference for key, source in inputs.items()}
            )
            save_coordinates(run.export, coordinates)
            write_json_atomic(run.export / "numbers.json", numbers)


if __name__ == "__main__":
    analyse()
