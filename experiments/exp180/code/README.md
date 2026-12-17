# Inhibition in spiking classifiers

Exp180 owns the measurements for the [six-slide report](../report/index.html).
Its external sources are exp022 (training banks and six TR-08 students), exp054
(coupling maps) and exp117 (mean-field stability). The pinned runs, checksums,
task dependencies and figure numbers are in [recipe.py](recipe.py).

## Working with saved evidence

1. Run `uv run python experiments/exp180/code/analyse.py` to remeasure the live
   recordings. This reads only exp180 and its three source experiments. The
   95,000 decay trials and cycle-resolved participation take most of the time.
2. Run `uv run python experiments/exp180/report/figures.py` to render five
   grids and update the evidence fingerprints. Use `--archive NAME` for an
   explicitly selected archive of the same schema.
3. Run `uv run pytest experiments/exp180/code/test.py` and
   `uv run python system/tools/check_report.py experiments/exp180/report`.

## Scientific execution

1. Preview with `uv run python experiments/exp180/code/compute.py --task frequency --dry-run`.
   Repeat `--task` to combine selections or use `--all`. The preview verifies
   sources and reports stale tasks, affected dependants, figures and historical
   compute costs. Timings exclude validation, reanalysis, copying and rendering.
   Fast means under five minutes and slow means over forty minutes.
2. Only with authorisation, omit `--dry-run` to execute. The frequency task
   includes participation downstream. Baseline changes also update artificial
   inhibition and decision budgets. TR-08 training stays in exp022. Recurrent
   learning evaluates exp022's fixed and trainable recurrent checkpoints.
3. Compute assembles a complete candidate, reuses unaffected payloads and
   measures the candidate before publishing. Failed validation leaves live
   unchanged. A successful compute refreshes live analysis. Render the figures
   separately. If interrupted after compute publication, rerun analysis first.

## Historical migration

1. Preview with `uv run python experiments/exp180/code/compute.py --import-legacy --dry-run`.
   Only this operation and its execution use historical intermediate folders.
   The inventory verifies whole source fingerprints before selecting files.
2. Omit `--dry-run` to replace live with the historical selection. This imports
   recordings and remeasures them without simulation. Imported evidence retains
   historical identifiers, including retired parent references. Each task in
   `compute/export/tasks.json` records its origin, configuration, source hashes,
   prerequisites and execution metadata. Historical references are for audit.
3. The baseline uses the same digit-zero draw for all matched spectra.
   Decision budgets use final weights, frozen fits and sustained 80% accuracy.
   The decay sweep uses first crossing and counts E, I and output spikes.
