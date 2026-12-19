# Pinglab

Conductance-based spiking neural networks with excitatory/inhibitory populations
and PING (pyramidal–interneuron gamma) dynamics.

Site: [pinglab.eoinmurray.info](https://pinglab.eoinmurray.info).

Experiment instructions live in
[the Python experiment guide](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md); research documentation lives
in [`notes/`](notes/):

1. [Experiment Rules](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#experiment-rules): experiment structure, stages and scientific inputs.
2. [Compute Rules](notes/compute.md#compute-rules): compute providers, access and execution workflows.
3. [Experiment storage](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#layout-and-configuration) covers live stages and archives.
4. [Design foundations](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/design/foundations.md) cover scientific writing and visual conventions.
5. [Publishing](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/publishing/README.md) covers local builds and static deployment.
6. [Canonical Parameters](notes/canonical-parameters.mdx): reference network and training settings for COBA and PING.
7. [COBA and PING: Dynamics and Learning](notes/coba-ping-dynamics.mdx): model and training derivations (formerly exp113).
8. [Mean-field E/I dynamics](notes/mean-field-model.mdx): exp117/exp148 closures, four recurrent pathways, shared input and private drive.
9. [Research workflow](notes/workflow.mdx): repository layout and a blueprint for computational research and publishing.
10. [Manuscript](notes/manuscript/index.mdx): synthesis of PING experiments, formerly exp110.

Edit the [homepage](homepage/index.astro) in Pinglab. The [legacy Astro site](site/README.md)
remains available for migration. Coding agents must read
[`AGENTS.md`](AGENTS.md) for task-specific instruction routing.

Use the [Modal dispatcher](libraries/modal_dispatcher/README.md) to launch experiment
compute on Modal and collect validated Pingstore results.

Each `experiments/expXXX/` contains `report/` for the article and `code/` for
its recipe, stages, tests and adapters. CLI instructions live in
`code/README.md`. New reports follow [the reporting standard](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/tools/README.md):
`report/` contains only `index.html`, `figures.py` and `assets/`; plotting reads pinned
analysis from `data/live/analyse/` or a named archive, with no new `present.py` stage. Run stages from the repository root, for example:

```sh
uv run python experiments/expXXX/code/compute.py --help
```

Pingstore replaces live stages on success. Use `pingstore.live` for new experiments.
Freeze selected evidence with `uv run pingstore archive exp183 baseline`.
The original `Store` API supports legacy runs.
See [the live workspace implementation](libraries/pingstore/live.py) for storage details.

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

## Publishing

[demolab.yaml](demolab.yaml) selects the reports and [homepage](homepage/index.astro).
Use the Git-ignored installation in `.demolab/`. For a fresh clone, ask
your agent to “Set up Demolab”. To upgrade locally, ask “Update Demolab”.

From the Pinglab root, build this catalogue in `.build/site/` and preview
it at [localhost:3000](http://localhost:3000/).

```sh
bun run --cwd .demolab/publishing build
bun run --cwd .demolab/publishing preview --no-build
```

Use `bun run --cwd .demolab/publishing dev` for live editing.
[The Pages workflow](.github/workflows/reports-pages.yml) uses a separate
pinned checkout. When upgrading CI, update its pinned commit and the release
references in these instructions together.
