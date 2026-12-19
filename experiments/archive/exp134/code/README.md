# exp134 — Leak and capacitance modulation of PING dynamics

Compare paired leak-conductance and membrane-capacitance interventions in one frozen
trained PING circuit, measuring frequency, firing, participation and rhythm contrast
while reusing the same images and encoded spike trains.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp134/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp134/` and leave the article unchanged.

Run from the repository root.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/archive/exp134/code/compute.py --source exp022/archive/original-bank/compute
uv run python experiments/archive/exp134/code/analyse.py --source exp134/live/compute
uv run python experiments/archive/exp134/code/custom/plots.py --source exp134/live/analyse
```

The official MNIST test split must be cached under `PINGLAB_DATASET_CACHE`
(default `/tmp/mnist`). Compute recreates the balanced pool with seed 123 and
checks all 500 image IDs, labels and pixel arrays against the historical digest.

To run automated checks:

```sh
uv run pytest experiments/archive/exp134/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run simulations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `custom/plots.py` — preview new figures from an explicit analysis.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — Demolab Article, evidence manifest and figure restoration.
7. `test.py` — automated checks.
