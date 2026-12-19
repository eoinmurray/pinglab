# exp124 — SHD: paired COBA and PING training

Compare two-layer COBA and PING classifiers on the Spiking Heidelberg Digits dataset.
Measure validation learning curves and matched spike responses; the official test set is
unused.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp124/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp124/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute trains models and requires explicit authorisation.

```sh
uv run python experiments/archive/exp124/code/compute.py
uv run python experiments/archive/exp124/code/analyse.py --source exp124/live/compute
uv run python experiments/archive/exp124/code/custom/plots.py --source exp124/live/analyse
```

The default protocol trains each model for 50 epochs. Add `--protocol local-check` for a
small diagnostic run. `SHD_CACHE` selects the dataset archive cache; `SNNLAB_DEVICE`
selects the device.

To run automated checks:

```sh
uv run pytest experiments/archive/exp124/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `dataset.py` — input preparation and encoding.
3. `compute.py` — train models and save evidence.
4. `analyse.py` — calculate measurements from saved evidence.
5. `custom/plots.py` — preview new figures from an explicit analysis.
6. `custom/` — experiment-specific models, helpers and execution tools.
7. `../report/` — Demolab Article, evidence manifest and figure restoration.
8. `test.py` — automated checks.
