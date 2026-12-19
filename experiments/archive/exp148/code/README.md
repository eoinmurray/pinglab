# exp148 — External-I-drive transition

Test whether reducing external excitation of inhibitory neurons produces population
oscillations in a shared-input conductance network. Compare the spiking trajectory with
an optional matched mean-field model.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp148/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp148/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/archive/exp148/code/compute.py
uv run python experiments/archive/exp148/code/analyse.py --source exp148/live/compute
uv run python experiments/archive/exp148/code/custom/plots.py --source exp148/live/analyse
```

To include the matched mean-field model, first copy live to a fresh
`archive/spiking` as described in the root README. Run compute again with
`--mean-field-source exp148/archive/spiking/compute`. Analyse with
`--source exp148/archive/spiking/compute --mean-field exp148/live/compute`.

To run automated checks:

```sh
uv run pytest experiments/archive/exp148/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `dataset.py` — input preparation and encoding.
3. `compute.py` — run simulations and save evidence.
4. `analyse.py` — calculate measurements from saved evidence.
5. `custom/plots.py` — preview new figures from an explicit analysis.
6. `custom/` — experiment-specific models, helpers and execution tools.
7. `../report/` — Demolab Article, evidence manifest and figure restoration.
8. `test.py` — automated checks.
