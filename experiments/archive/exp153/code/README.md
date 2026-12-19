# exp153 — Mean-field coupling

Map phase locking between two coupled excitatory–inhibitory circuits using a delayed
rate–conductance model, then inspect coupling onset and receiver susceptibility.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp153/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp153/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute runs numerical integration and requires explicit authorisation.

```sh
uv run python experiments/archive/exp153/code/compute.py
uv run python experiments/archive/exp153/code/analyse.py --source exp153/live/compute
uv run python experiments/archive/exp153/code/custom/plots.py --source exp153/live/analyse
```

To add the susceptibility figure, use the same compute run and the previous plot directory. Snapshot the initial analysis before replacing it.

```sh
uv run python -c 'from pathlib import Path; import shutil; d=Path("experiments/archive/exp153/data"); shutil.copytree(d/"live", d/"archive"/"matched-grid")'
uv run python experiments/archive/exp153/code/analyse.py --susceptibility-only --source exp153/live/compute
uv run python experiments/archive/exp153/code/custom/plots.py --fig3-only --source exp153/live/analyse --preserve-source "$PWD/.build/figures/exp153"
```


To run automated checks:

```sh
uv run pytest experiments/archive/exp153/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run computations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `custom/plots.py` — preview new figures from an explicit analysis.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — Demolab Article, evidence manifest and figure restoration.
7. `test.py` — automated checks.
