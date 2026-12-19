# Manuscript: Spiking Classifiers with Inhibition

Exp180 owns the measurements for the [slides](../slides/index.html) and [article](../article/index.html).
Its external sources are exp022 (training banks and six TR-08 students), exp054
(coupling maps) and exp117 (mean-field stability). The pinned runs, checksums,
task dependencies and figure numbers are in [recipe.py](recipe.py).

## Working with saved evidence

1. Run `uv run python experiments/exp180/code/analyse.py` to remeasure the live
   recordings. This reads only exp180 and its three source experiments. The
   95,000 decay trials and cycle-resolved participation take most of the time.
2. Run `uv run python experiments/exp180/slides/figures.py` to render five
   grids once and write the figures and evidence manifest to both reports. Use `--archive NAME` for an
   explicitly selected archive of the same schema.
3. Run `uv run pytest experiments/exp180/code/test.py` and
   `uv run python .demolab/tools/check_report.py experiments/exp180/slides` and
   `uv run python .demolab/tools/check_report.py experiments/exp180/article`.

## Scientific execution

1. Preview with `uv run python experiments/exp180/code/compute.py --task frequency --dry-run`.
   Repeat `--task` to combine selections or use `--all`. The preview verifies
   sources and reports stale tasks, affected dependants, figures and historical
   compute costs. Timings exclude validation, reanalysis, copying and rendering.
   The storage migration changed the implementation hashes for all 13 tasks.
   Check the preview before authorising even a single task.
   Fast means under five minutes and slow means over forty minutes.
2. Only with authorisation, omit `--dry-run` to execute. The frequency task
   includes participation downstream. Baseline changes also update artificial
   inhibition and decision budgets. TR-08 training stays in exp022. Recurrent
   learning evaluates exp022's fixed and trainable recurrent checkpoints.
3. Compute assembles a complete candidate, reuses unaffected payloads and
   measures the candidate before publishing. Failed validation leaves live
   unchanged. A successful compute refreshes live analysis. Render the figures
   separately. Compute and analysis publish together.

## Historical inputs

The one-time import used snapshot `b3fa42891e339ae0d8d110d528431d728218887e`.
Historical intermediate experiments have been retired. Their selected results
and source identities are recorded in `data/live/compute/tasks.json`.
The original source digests in the recipe document the historical selection.
The current reader checks identities at the archive paths in `dataset.py`.

The baseline uses the same digit-zero draw for all matched spectra.
Decision budgets use final weights, frozen fits and sustained 80% accuracy.
The decay sweep uses first crossing and counts E, I and output spikes.
