# exp038 — Switching On the Inhibitory Loop

Enable reciprocal inhibition in frozen feedforward classifiers and measure the resulting
changes in firing rate and held-out accuracy.

## Run

From the repository root, run these stages in order.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/exp038/code/compute.py --source TRAINING_RUN
uv run python experiments/exp038/code/analyse.py --source COMPUTE_ID
uv run python experiments/exp038/code/present.py --source ANALYSE_ID
```

Replace `COMPUTE_ID` and `ANALYSE_ID` with the completed run IDs
from the preceding stages.

`TRAINING_RUN` is a completed exp022 training-bank compute run.

To add rhythmicity to retained v1 analysis without simulation:

```sh
uv run python experiments/exp038/code/analyse.py --extend-analysis ANALYSE_ID
```

This measures the full E population in six saved seed-42 single-image recordings,
not the three-seed test sweep.

To regenerate that single-image diagnostic at all eleven test-sweep strengths:

```sh
uv run python experiments/exp038/code/compute.py --rhythmicity-from-analysis ANALYSE_ID
uv run python experiments/exp038/code/analyse.py --extend-analysis ANALYSE_ID --rhythmicity-source COMPUTE_ID
```

This explicitly runs eleven CPU inference trials with one paired encoding,
retaining native start snapshots and the best-validation checkpoint. It replaces
the entire rhythmicity diagnostic; the existing three-seed rates and accuracy
remain bound to their original computation. The local encoding differs from the
historical HPC encoding, so the two rhythmicity sweeps must not be mixed.

To run automated checks:

```sh
uv run pytest experiments/exp038/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run simulations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `present.py` — generate figures and report assets.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — report, appendix and supporting components.
7. `test.py` — automated checks.
