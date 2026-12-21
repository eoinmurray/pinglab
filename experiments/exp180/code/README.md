# Manuscript: Spiking Classifiers with Inhibition

Exp180 owns the measurements for the [slides](../slides/index.html) and [article](../article/index.html).
Its only external source is exp022 (training banks and six TR-08 students). The pinned runs, checksums,
task dependencies and figure numbers are in [recipe.py](recipe.py).

## Working with saved evidence

1. Run `uv run python experiments/exp180/code/analyse.py` to remeasure the live
   recordings. This reads only exp180 and exp022. The
   95,000 decay trials and cycle-resolved participation take most of the time.
2. Run `uv run python experiments/exp180/slides/figures.py` to render five
   grids once and write the figures and evidence manifest to both reports. Use `--archive NAME` for an
   explicitly selected archive of the same schema.
3. Run `uv run pytest experiments/exp180/code/test*.py` and
   `uv run python .demolab/tools/check_report.py experiments/exp180/slides` and
   `uv run python .demolab/tools/check_report.py experiments/exp180/article`.

## Scientific execution

1. Preview with `uv run python experiments/exp180/code/compute.py --task frequency --dry-run`.
   Repeat `--task` to combine selections or use `--all`. The preview verifies
   sources and reports stale tasks, affected dependants, figures and historical
   compute costs. Timings exclude validation, reanalysis, copying and rendering.
   The 13 older task hashes predate this migration. The two new tasks have no
   verified implementation hash for their original runs. Immediately after
   import, every task is stale. Even a single task request selects all 15.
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

The original import used snapshot `b3fa42891e339ae0d8d110d528431d728218887e`.
Historical intermediate experiments have been retired. Their selected results
and source identities are recorded in `data/live/compute/tasks.json`.
The coupling and mean_field tasks have no training bank or upstream tasks.
Their saved inputs are in the live compute stage, alongside the 13 original tasks.
The complete source snapshots remain in `data/archive/rhythmicity` (exp054
r015/r016, all 136 probes) and `data/archive/mean-field` (exp117 r023/r024).
These snapshots are historical records, not exp180 render targets. The imported
task entries retain the original identifiers and inventory digests. Analysis
accepts the recorded v3 mean-field recipe. Future computation uses v4.
The recipe lists the remaining exp022 digests.
The current reader checks identities at the archive paths in `dataset.py`.

The baseline uses the same digit-zero draw for all matched spectra.
Decision budgets use final weights, frozen fits and sustained 80% accuracy.
The decay sweep uses first crossing and counts E, I and output spikes.
