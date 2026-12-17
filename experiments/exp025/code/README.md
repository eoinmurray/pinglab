# exp025 — Inhibition, Accuracy and Firing

Compare held-out accuracy and firing rate across COBA/PING activity ceilings, then test
cycle participation and sensitivity to input coupling.

## Run

From the repository root, run these stages in order.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/exp025/code/compute.py --source TRAINING_RUN
uv run python experiments/exp025/code/analyse.py --source COMPUTE_ID
uv run python experiments/exp025/code/present.py --source ANALYSE_ID
```

Replace `COMPUTE_ID` and `ANALYSE_ID` with the completed run IDs
from the preceding stages.

`TRAINING_RUN` is a completed exp022 training-bank compute run.

To run automated checks:

```sh
uv run pytest experiments/exp025/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run simulations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `present.py` — generate figures and report assets.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — report, appendix and supporting components.
7. `test.py` — automated checks.

Matched opening-figure diagnostics are owned here: `compute.py --source BASELINE_ANALYSIS --matched-dynamics`, then `analyse.py --source COMPUTE_RUN --matched-dynamics`. They retain TR01 seed-42 epoch-50 checkpoints, digit-zero test image 3 and the original 25-Hz sensory spikes. The analysis verifies exact per-neuron replay counts, derives full-window Welch PSDs, and records eight-rate frozen responses with no training. Earlier task results are retained explicitly.

The parent analysis retains absolute PSD density and a separate unit-area
5–150 Hz density (trapezoidal band integral), rejecting zero-power spectra.
This normalization compares frequency structure independently of absolute power.
