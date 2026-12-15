"""Reproduce the fixed native A→B comparison and timing controls in Figure 1."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import numpy as np
import torch
from experiments.exp181 import recipe
from pingstore.library import source_run, stage_run
from snnlab.sim import (
    DenseArrayBinding,
    NetworkSnapshot,
    Performance,
    SnapshotSpec,
    build,
    simulate,
)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def execute_case(
    cfg, original, bundles, drives, run, seed, coupling, kind, shift, sender_case, name
):
    local_start = perf_counter()
    target = run.export / name
    target.mkdir()
    bundle = bundles[kind]
    model = build(
        graph=bundle.graph,
        seed=seed,
        device="cpu",
        performance=Performance(compile_mode=None),
    )
    values = recipe.parameters(model.model.parameter_map(), original, coupling)
    with torch.no_grad():
        for key, value in model.model.parameter_map().items():
            value.copy_(values[key])
    checkpoint = run.scratch / "weights.pt"
    torch.save(model.model.state_dict(), checkpoint)
    bindings = [
        DenseArrayBinding(key, torch.from_numpy(value).float())
        for key, value in drives.items()
    ]
    delivered = None
    if kind == "replay":
        with np.load(run.export / sender_case / "spikes.npz") as data:
            delivered = recipe.shifted_sender(data["A_E"], cfg, shift)
        bindings.append(
            DenseArrayBinding("replay_A", torch.from_numpy(delivered[:, None]).float())
        )
    print(f"Starting {name}", flush=True)
    result = simulate(
        graph=bundle.graph,
        seed=seed,
        device="cpu",
        checkpoint=checkpoint,
        input_bindings=tuple(bindings),
        snapshot=SnapshotSpec(target / "start", stage="start", parameters=True),
        performance=Performance(compile_mode=None),
        retain_parameters=False,
        retain_runtime_state=False,
        retain_final_state=False,
    )
    spikes = {
        key.removesuffix("_spikes"): value.detach().cpu().numpy()[:, 0].astype(np.uint8)
        for key, value in result.diagnostics.items()
    }
    saved = NetworkSnapshot.read(target / "start/snapshot.json").load_parameters()
    for key, value in values.items():
        np.testing.assert_array_equal(saved[key], value)
    if sender_case:
        with np.load(run.export / sender_case / "spikes.npz") as data:
            for p in "EI":
                np.testing.assert_array_equal(spikes["A_" + p], data["A_" + p])
            if shift == 0:
                for key, value in spikes.items():
                    np.testing.assert_array_equal(
                        value,
                        data[key],
                        err_msg="Unshifted replay must reproduce native coupling exactly",
                    )
    np.savez_compressed(target / "spikes.npz", **spikes)
    case = dict(
        name=name,
        seed=seed,
        coupling_us=coupling,
        kind=kind,
        shift_ms=shift,
        sender_case=sender_case,
        seconds=perf_counter() - local_start,
    )
    dump(target / "case.json", case)
    print(
        f"Completed {name}: {case['seconds']:.2f} s",
        flush=True,
    )
    return case


def compute():
    start = perf_counter()
    cfg = recipe.configuration()
    torch.set_num_threads(1)
    source = source_run(
        REPO / ".pingstore",
        cfg["initialization_source"],
        experiment="exp179",
        stage="compute",
    )
    original = NetworkSnapshot.read(
        source.file(cfg["initialization_trial"], "start/snapshot.json")
    ).load_parameters()
    bundles = {
        mode: recipe.author_network(cfg, replay=mode == "replay")
        for mode in ("live", "replay")
    }
    cases = []
    with stage_run(
        REPO,
        recipe.SLUG,
        "compute",
        inputs={"initialization": source},
        configuration=cfg,
    ) as run:
        dump(run.export / "configuration.json", cfg)
        # Retain this experiment's exact source because the workspace has uncommitted code.
        code = run.export / "code"
        code.mkdir()
        for path in Path(__file__).parent.glob("*.py"):
            (code / path.name).write_bytes(path.read_bytes())
        for mode, bundle in bundles.items():
            bundle.write(run.export / (mode + ".bundle"), visualise=False)
            bundle.visualise(run.export / (mode + "-circuit.svg"), view="circuit")

        for seed in cfg["seeds"]:
            drives = recipe.inputs(cfg, seed)
            for coupling in (0.0, cfg["coupling_us"]):
                sender_case = f"seed{seed}-live-g{coupling:g}-shift0ms"
                cases.append(
                    execute_case(
                        cfg,
                        original,
                        bundles,
                        drives,
                        run,
                        seed,
                        coupling,
                        "live",
                        0.0,
                        None,
                        sender_case,
                    )
                )
                for shift in cfg["timing_shifts_ms"]:
                    name = f"seed{seed}-replay-g{coupling:g}-shift{shift:g}ms"
                    cases.append(
                        execute_case(
                            cfg,
                            original,
                            bundles,
                            drives,
                            run,
                            seed,
                            coupling,
                            "replay",
                            shift,
                            sender_case,
                            name,
                        )
                    )
        dump(
            run.export / "suite.json",
            dict(
                selected_coupling_us=cfg["coupling_us"],
                selection="Fixed coupling from the retained exploratory exp181 comparison; no new tuning.",
                cases=cases,
            ),
        )
        dump(
            run.export / "timing.json",
            dict(
                total_seconds=perf_counter() - start,
                simulations=sum(c["seconds"] for c in cases),
                cases=len(cases),
            ),
        )
    print(run.run_id, flush=True)
    return run.run_id


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    compute()
