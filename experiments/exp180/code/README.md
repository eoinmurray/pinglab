# Manuscript: Spiking Classifiers with Inhibition

Exp180 owns the measurements for the [slides](../slides/index.html) and [article](../article/index.html).
Its only external source is exp022. [recipe.py](recipe.py) defines the task
dependencies, figure numbers and historical run identifiers. New computations
select a single exp022 bank and its six seed-42 students in [dataset.py](dataset.py).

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

**Before using the new v13 bank**, complete the [exp180 migration checklist](../README.md).
Exp180 can verify the merged `run.json` fingerprint. It still needs readers
for the three-file model folders and must regenerate the fixed-image
recordings and epoch-50 reference measurements.

The [readiness report](../../rerun-readiness.md) covers the code checks and
backup layout. New computations require a complete exp022 v9 or v10 bank in
`experiments/exp022/data/live/compute/`. The `details.json` index locates the
models in `trXX/<condition>/<model>/seeds/<seed>/` across all seven TRs.
The 34 fixed-image recordings are under `probe/` in their seed-42 directories.
Use the archived index for these condition names. The current exp022 layout shares controls across sweeps and omits TR-07.
Selection validates all 18 TR-02 artificial-inhibition runs and their matched
parents. For v10, it also verifies the three full-MNIST TR-01 students.
The original artificial-inhibition and decision-budget comparisons retain
the TR-02 seed-42 selection, with one `artificial-i/seeds/42/` folder per target.
Transfer the whole [portable compute directory](../../exp022/code/README.md#portable-compute-bundle)
to the same relative path on the receiving machine. Include the integrity
inventory and use the matching project environment and MNIST data. The reader
resolves selected checkpoints inside the copy and verifies the recorded
hashes. Exp180 generates its own test-image calibration from the frozen
teachers. It needs neither full exp022 training arrays nor exp022 analysis.
The previous imported live bank fails this check.
Old v21 analyses retain their original archive selection.

Both banks record three native validation draw IDs. Historical readers
still accept the original paired lists of encoder and rate seeds. Pool-size
evaluation uses its own explicit raster seed (20260415). In Figure 4B, the
fraction under each condition gives the number of measurable epoch-50
reference contrasts out of three seeds. Genuine zeros count. An undefined
contrast contributes neither to the mean nor the standard error. The plot
needs two measurements for an error bar and one for a mean. Rates and
accuracy use all three seeds. Keep archived values as recorded because
older writers could replace an undefined contrast with zero.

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
   inhibition and decision budgets. TR-02 fine-tuning stays in exp022. Recurrent
   learning evaluates exp022's fixed and trainable recurrent checkpoints.
3. Compute assembles a complete candidate, reuses unaffected payloads and
   measures the candidate before publishing. Failed validation leaves live
   unchanged. A successful compute refreshes live analysis. Render the figures
   separately. Compute and analysis publish together.
4. For a comparison, use the figure script’s `--comparison-dir PATH` with a
   new directory outside `experiments/`. Omitting that flag updates both report
   asset trees. Retain the five original plots and their coordinates as the reference.
5. Only if the scientific conclusions change, an authorised control can select
   the nine historical inputs with `--all --control-dir PATH`. Use a new directory
   outside `experiments/` and preview with `--dry-run` first. The control uses
   the same highest-precision policy. It leaves live results intact.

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
The legacy reader checks identities at the archive paths in `dataset.py`.

The baseline uses the same digit-zero draw for all matched spectra.
Decision budgets use final weights, frozen fits and sustained 80% accuracy.
The decay sweep uses first crossing and counts E, I and output spikes.
