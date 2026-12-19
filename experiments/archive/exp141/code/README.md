# exp141 — Scikit-learn digits

Test whether fixed inhibitory feedback improves handwritten-digit classification by
comparing feed-forward COBA-LIF and PING networks on scikit-learn digits. Compare their
learning curves, held-out accuracy and spike activity.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp141/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp141/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute trains models and requires explicit authorisation.

```sh
uv run python experiments/archive/exp141/code/compute.py
uv run python experiments/archive/exp141/code/analyse.py --source exp141/live/compute
uv run python experiments/archive/exp141/code/custom/plots.py --source exp141/live/analyse
```

To run automated checks:

```sh
uv run pytest experiments/archive/exp141/code/test.py -q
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
