# Pinglab

Conductance-based spiking neural networks with excitatory/inhibitory populations
and PING (pyramidal–interneuron gamma) dynamics.

Site: [pinglab.eoinmurray.info](https://pinglab.eoinmurray.info).

Experiment instructions live in
[the Python experiment guide](https://github.com/eoinmurray/demolab/blob/47acd5bd9f79f4afdfba1484a71672796fe8c1af/demolab/templates/python-experiment/README.md); research documentation lives
in [`notes/`](notes/):

1. [Experiment Rules](https://github.com/eoinmurray/demolab/blob/47acd5bd9f79f4afdfba1484a71672796fe8c1af/demolab/templates/python-experiment/README.md#experiment-rules): experiment structure, stages and scientific inputs.
2. [Compute Rules](notes/compute.md#compute-rules): compute providers, access and execution workflows.
3. [Experiment storage](https://github.com/eoinmurray/demolab/blob/47acd5bd9f79f4afdfba1484a71672796fe8c1af/demolab/templates/python-experiment/README.md#layout-and-configuration) covers live stages and archives.
4. [Design foundations](https://github.com/eoinmurray/demolab/blob/47acd5bd9f79f4afdfba1484a71672796fe8c1af/demolab/design/foundations.md) cover scientific writing and visual conventions.
5. [Publishing](https://github.com/eoinmurray/demolab/blob/47acd5bd9f79f4afdfba1484a71672796fe8c1af/demolab/publishing/README.md) covers local builds and static deployment.
6. [Canonical Parameters](notes/canonical-parameters.mdx): reference network and training settings for COBA and PING.
7. [COBA and PING: Dynamics and Learning](notes/coba-ping-dynamics.mdx): model and training derivations (formerly exp113).
8. [Mean-field E/I dynamics](notes/mean-field-model.mdx): exp117/exp148 closures, four recurrent pathways, shared input and private drive.
9. [Research workflow](notes/workflow.mdx): repository layout and a blueprint for computational research and publishing.
10. [Manuscript](notes/manuscript/index.mdx): synthesis of PING experiments, formerly exp110.

Edit the [homepage](homepage/index.html) in Pinglab. The [legacy Astro site](site/README.md)
remains available for migration. Coding agents must read
[`AGENTS.md`](AGENTS.md) for task-specific instruction routing.

Use the [Modal dispatcher](libraries/modal_dispatcher/README.md) to launch experiment
compute on Modal and collect completed results.

Active experiments live in `experiments/expXXX/` and archived experiments in
`experiments/archive/expXXX/`. Each directory contains `report/` for the article and `code/` for
its recipe, stages, tests and adapters. CLI instructions live in
`code/README.md`. New reports follow [the reporting standard](https://github.com/eoinmurray/demolab/blob/47acd5bd9f79f4afdfba1484a71672796fe8c1af/demolab/tools/README.md):
`report/` contains only `index.html`, `figures.py` and `assets/`; plotting reads pinned
analysis from `data/live/analyse/` or a named archive, with no new `present.py` stage. Run stages from the repository root, for example:

```sh
uv run python experiments/expXXX/code/compute.py --help
```

## Experiment data

Compute writes ordinary files in `data/live/compute/`. A successful compute
replaces live and clears stale analysis. Analysis publishes `data/live/analyse/`
alongside its selected compute. A failed stage leaves live unchanged.
Use `--source exp023/live/compute` or `--source exp023/archive/publication/compute`
where a stage accepts a source. Each stage records its identity and dependencies
in `run.json` and the resolved settings, including recipe seeds, in `details.json`.
Demolab's `fingerprints.json` hashes the stage records only.

To retain a workspace, stop writers and copy it to a fresh archive name.
Use the archive only after the copy succeeds. A failed copy may be incomplete.
For example, to keep the current exp183 results, run

```sh
uv run python -c 'from pathlib import Path; import shutil; d=Path("experiments/exp183/data"); shutil.copytree(d/"live", d/"archive"/"baseline")'
```

Data directories are local and ignored by Git. There is no automatic backup
or recovery service. Keep named archives read-only.

For generic CSD3 / Wilkes3 experiment deployment, see [HPC deployment](libraries/hpc/README.md).

Python formatting uses [Ruff](https://docs.astral.sh/ruff/formatter/) with an
88-character line length. Function signatures that fit stay on one line; longer
signatures put each parameter on its own indented line, with the closing `):`
on a separate line. A trailing comma keeps an expanded signature multiline.
The formatter also applies its standard layout to calls and collections.

```sh
uv run ruff format         # Apply formatting.
uv run ruff format --check # Check formatting without editing files.
uv run ruff check          # Check lint rules separately.
```

CI checks both lint and formatting.

Install the local Git hook once per checkout after installing development
dependencies:

```sh
uv sync --dev
uv run pre-commit install
```

## Archived articles

The Archive link beside Reports opens a separate page. After changing
[archive membership](homepage/archive.ts) or archived report metadata in
`demolab.yaml`, run `bun homepage/build-archive.ts` to refresh both the archive page
and the generated `archive.jinja` membership list.

Each experiment
keeps its original ID under `experiments/archive/expXXX/`. Read the article offline
from `report/index.html`. The two tutorials use illustrative diagrams.

For a data-backed article, `report/figures.py` reads the selection in
`report/assets/evidence.json`. It restores archived images or redraws
figures from saved measurements. Earlier unavailable inputs are listed
in the manifest. Experiment-specific plot commands create previews under
`.build/figures/`. Review the figures, claims and manifest together before
changing a published article.

## Publishing

[demolab.yaml](demolab.yaml) selects the reports and [homepage](homepage/index.html).
This checkout uses a pre-release of Demolab 8 with a Jinja2 homepage.
For a fresh clone without `.demolab/`, restore the pinned source from GitHub.

```sh
stage=$(mktemp -d)
git clone --no-checkout https://github.com/eoinmurray/demolab.git "$stage/source"
git -C "$stage/source" archive 47acd5bd9f79f4afdfba1484a71672796fe8c1af demolab | tar -xf - -C "$stage"
mv "$stage/demolab" .demolab
```

From the Pinglab root, build this catalogue in `.build/site/` and preview
it at [localhost:3000](http://localhost:3000/).

```sh
uv run --locked --project .demolab/publishing .demolab/publishing/build.py
uv run --locked --project .demolab/publishing .demolab/publishing/serve.py preview --no-build
```

Use `uv run --locked --project .demolab/publishing .demolab/publishing/serve.py dev` for live editing.
[The Pages workflow](.github/workflows/reports-pages.yml) uses a separate
pinned checkout. When upgrading CI, update its pinned commit and the release
references in these instructions together.
