# Training PING networks on MNIST

TR-01 to TR-07 use the 102 models and 34 fixed-image probes from the Wilkes bank
(`exp022-r038-compute`), the source for exp180's baseline. The 21 retrained
COBA models and all PING models use a voltage-gradient divisor of 1,000.

TR-02 has two parts and 54 models. First train 36 COBA and PING models across
six activity targets and three seeds. Then fine-tune all 18 COBA models for
ten epochs with artificial inhibition. Each uses the frozen PING teacher at
the same target and seed. Both parents come from epoch 50. The seed identifies
the parent pair. Fine-tuning keeps the original fixed shuffle, calibration
and encoder random streams across pairs.

TR-01 optionally adds three students, one for each of seeds 42, 43 and 44.
Each starts from its full-MNIST COBA parent at epoch 50. Its frozen PING
teacher is the epoch-50 model from the same seed. As in unpenalised TR-02,
the teacher sets the per-image mean and standard deviation of the artificial
Poisson inhibition. Only the input and readout weights learn.

The TR-01 student uses all 60,000 official MNIST training images. The ordered
split must match the hashes recorded by both parents. It gives 54,000 images
for optimisation and 6,000 for validation, compared with 6,300 and 700 for
TR-02. Neither uses the official test set. Ten epochs at batch size 256 give
2,110 updates per TR-01 student. Evaluate epoch zero and every completed
epoch with three validation draws.

The historical analysis called the six seed-42 adaptations TR-08
(`exp022-r171047-compute` through `exp022-r171052-compute`). The previous live
selection, based on `exp022-r039-compute`, is preserved in
`data/archive/pre-wilkes-live` with the original student probes.

The report uses validation cross-entropy to select checkpoints. For Table 1,
read `test_rate_e` and `test_rate_i` from `epochs[best_epoch - 1]` in each
1 Hz TR-02 metrics.json. These legacy fields measure validation activity.
The rates in analyse/results.json describe the final epoch instead.

## Native training and probes

Each base model uses one `snnlab.sim.train` call with the compiled training
specification and the original ordered weight draws. SNNLab 0.36.0 owns AdamW,
clipping, constraints, validation and selection. Base training disables fused
optimisation. Nonfinite gradients abort the candidate. Keep FP32 throughout.

On CUDA, base models, students and their diagnostics request SNNLab's
`compile_mode="default"`, `cuda_graphs="auto"` and `precision="highest"`.
This keeps BF16 autocast and TF32 off. SNNLab captures eligible repeated
work. A single diagnostic may never repeat a shape. Check
`performance.resolved.cuda_graphs` and `performance.fallbacks` in the base
model and probe `metrics.json` or the student's `native-metrics.json` for
what actually ran. CPU and MPS fixtures stay in eager mode.

Exp022 allows 64 compiled variants per PyTorch code object during training
and probes. The default limit of eight was exhausted at the first short
validation batch (112 images for TR-01 or 188 for the sweeps). This keeps
all short batches, the original gradient settings and highest precision.
The compiler limit is recorded with each run and restored on exit.

1. **Inputs.** Split the same MNIST rows with seed 42. Record hashes of the
   ordered training and validation image IDs. Shuffle with the model seed plus
   the zero-based epoch index. Keep batches of 256 and the final short batch.
   Native `batch_v1` encoding refreshes training spikes each presentation.
   TR-06 draws uniformly from its eleven rates and uses spike counts.
   The three TR-04 models at 0.05 ms unroll 4,000 steps. They now use
   unsplit batches because SNNLab 0.36 disables training graph replay during
   gradient accumulation. The 6,300 training images still give 25 updates per
   epoch, including a final batch of 156. The worker checks the counts and
   records them in `metrics.json` under `protocol.batch_counts`.
2. **Random streams.** Models paired within a seed share ordering and sensory
   streams. The training encoder root is the model seed. Validation uses root
   zero and three fixed draw IDs (20260415–20260417). SNNLab derives rate and
   spike streams separately for each batch from the root, domain, phase,
   epoch, row indices and draw ID. Validation fixes the epoch at zero. See
   `metrics.json` under `protocol` for the executed settings. The v9 recipe
   permits different spikes from historical training. Removing the earlier
   128-image split at 0.05 ms can change both training and validation spikes
   even with the same seeds.
3. **Selection.** Minimise mean validation cross-entropy, excluding the rate
   penalty. Break ties by higher accuracy and then earlier epoch. Only the
   students can select epoch zero. Keep both best and final weights.
4. **Audit.** In `metrics.json`, `init` precedes 50 completed base epochs.
   Each row records per-draw results, global gradient norms before clipping,
   weight norms and validation summaries. Training loss averages the update
   losses. The `rate_e` and `rate_i` fields describe the fixed seed-0, 25 Hz
   digit-zero reference. This observation never enters checkpoint selection.
   SNNLab callbacks reduce the spikes to timing statistics in memory.
5. **Diagnostics.** For the 34 seed-42 cells, `sim.simulate` uses each final
   checkpoint mapped to the graph with additional observables. Record the
   exact sensory input at 25 Hz, except TR-06 at 5 Hz. The canonical COBA and
   PING inputs must match.
6. **Rhythmicity.** A reference with no measurable contrast stores JSON
   `null` and a reason. The TR-05 plot shows measurable seeds out of three.
   Average defined contrasts, including genuine zeros. Omit the standard
   error below two measurements and the bar when none are measurable.
   Firing rates and accuracy still use all seeds.

## Output layout

The default bank (v9) has 120 models. The extended bank (v10) has 123.
Both use the layout
`experiments/exp022/data/live/compute/trXX/<condition>/<model>/seeds/<seed>/`.
Every condition and model pair has seeds `42`, `43` and `44`. Each base
model retains its configuration, epoch metrics, weights and snapshot evidence.
All 34 fixed-image probes sit in `probe/` under their seed-42 model.

| TR | Condition folders | Model folders | Runs |
| --- | --- | --- | ---: |
| `tr01` | `full-mnist` | `ping`, `coba`, plus `artificial-i` in v10 | 6 or 9 |
| `tr02` | `no-penalty`, `25hz`, `10hz`, `5hz`, `2.5hz`, `1hz` | `ping`, `coba`, `artificial-i` | 54 |
| `tr03` | `tau-gaba-4.5ms`, `tau-gaba-6ms`, `tau-gaba-9ms`, `tau-gaba-12ms`, `tau-gaba-18ms`, `tau-gaba-27ms` | `ping` | 18 |
| `tr04` | `dt-0.05ms`, `dt-0.1ms`, `dt-0.2ms`, `dt-0.3ms`, `dt-0.6ms` | `ping` | 15 |
| `tr05` | `frozen-ping`, `trainable-ping-init`, `trainable-zero-init`, `trainable-small-init` | `ping` | 12 |
| `tr06` | `variable-rate` | `ping` | 3 |
| `tr07` | `w-in-0.05`, `w-in-0.1`, `w-in-0.3`, `w-in-0.9` | `ping` | 12 |

For example, `tr02/2.5hz/ping/seeds/42/` contains the training files and
`probe/recording.npz`. The corresponding student checkpoints and calibration
data live in `tr02/2.5hz/artificial-i/seeds/42/`. The optional digit-zero
replay goes in `tr02/no-penalty/artificial-i/seeds/42/student-zero-off.npz`.

The stage selector `exp022/live/compute` identifies the complete bank.
At the compute root, `details.json` maps the original model and probe IDs
to their directories in `unit_paths`. Shared records and circuit diagrams
also sit at the compute root.
Both compute paths validate and replace the whole live directory together.
Optional analysis writes combined measurements and plot data separately to
`data/live/analyse/`. Exp180 needs only the complete `compute/` directory.
Previous flat recordings and archives remain readable in their original locations.

## Portable compute bundle

Copy the whole `compute/` directory, including `run.json`, `details.json` and
`integrity.json`. The latter lists relative file paths, sizes and SHA-256
digests. The stage digest covers the payload and this inventory.
`details.json` records the retention policy and payload size excluding the
three root metadata files. The expected total is about 1.5 GB in decimal
units. Any unique evidence takes priority over that estimate. Allow extra
space for scratch data, candidate output, the old bank and Slurm worker files.

1. Both `weights.pth` and `weights_final.pth` are ordinary PyTorch files.
   Every matrix remains FP32. An all-positive-zero matrix expands from a single
   scalar. Call `.clone()` before writing to a loaded matrix. Each save checks
   the original tensor bits against the reloaded file and records hashes in
   `metrics.json`.
2. Each `probe/recording.npz` keeps the actual input, E and I spikes, output
   scores, timing and image identity. Its `retention.json` lists the omitted
   dense voltage and conductance traces. All student `raster.npz` files
   retain the full replay, including private events, prehistory and conductance.
3. Each student keeps both graphs, the frozen `teacher/start` parameters and
   the native `final.checkpoint/` with optimiser state, random state and
   selected checkpoint. When the standalone selection matches the nested
   directory byte for byte, `selected-checkpoint.json` points to the latter.
   Distinct selections remain in `best.checkpoint/`.
4. A `snapshot-reference.json` replaces a repeated snapshot only after
   reconstruction matches its original parameter bytes. It records the
   original metadata, relative source, transformation and hashes. Use
   `bank.restore_bundle("ping__canonical__seed42/training/end", destination)`
   on a recording loaded with `experiments.recordings.read_recording`.
   The destination must be a new directory outside the bank. For example,
   the selected student role is
   `students/coba_artificial__off__seed42/best.checkpoint`.
5. Full training inputs exist in scratch space during fine-tuning and replay.
   All calibration rows are validated before publication, 60,000 per TR-01
   student and 7,000 per TR-02 student. Each student
   keeps ordered image IDs, labels, splits, teacher counts and rates, and
   maximum relative errors per image in `calibration-summary.npz`.
   `retention.json` records the full array hashes, shapes, dtypes, generator
   settings, split rate summaries and validation results.
6. `audit-sample.npz` preserves original positions, MNIST IDs, labels, pixels,
   teacher means and standard deviations, Poisson rates and amplitudes for
   70 images. Select the first five training images of each digit, the first
   16 validation images and the first validation zero. Fill to 20 distinct
   validation images in split order. The sample supports the optional replay.
   Independent checks of the remaining images require fresh teacher inference.
   The sample cannot be reused as a complete training dataset.

## Workflow

Run from the repository root. Only run compute with explicit authorisation.

1. `uv run python experiments/exp022/code/compute.py` replaces live compute and invalidates the previous analysis on success.
2. For the Figure 6 diagnostic, `uv run python experiments/exp022/code/compute.py --probe-student-zero` retains the bank and adds a CPU replay of the first validation zero at the selected no-penalty student checkpoint. This requires inference permission.
3. `uv run python experiments/exp022/code/analyse.py` measures saved live evidence without simulation.
4. `uv run python experiments/exp022/report/figures.py` renders the slides’ SVG, PDF and PNG figures from verified analysis. Pass `--archive NAME` to select a named snapshot. Review the text against the selected evidence after changing runs.
5. `uv run python .demolab/tools/check_report.py experiments/exp022/report` checks the offline report.

## Full rerun

The [readiness report](../../rerun-readiness.md) describes the offline checks
and required backups. Keep the nine historical sources read-only. The standard
Slurm campaign and default sequential command use `exp022.recipe/v9`. For
a fresh sequential v10 run, pass `--include-tr01-students` to `compute.py`.
Exp022 analysis retains all 18 or 21 students. The historical exp022 figure
panels and exp180 comparison select the six TR-02 seed-42 students.
The optional Figure 6 replay is a separate
experiment operation and is outside this workflow.

1. Production training uses CUDA with eight CPU threads and SNNLab
   `precision="highest"`. The six TR-02 students previously used BF16. The
   calibration batch size on CUDA is 64. Keep the original data splits and seeds.
2. The nominal presentation is 200 ms. For 0.3 and 0.6 ms timesteps the executed
   duration is 199.8 ms. The two conditions use 666 and 333 steps respectively.
3. Before compute, provide a populated MNIST cache and set
   `PINGLAB_RERUN_BACKUP` to the independent backup root. Sequential execution
   needs the MNIST cache visible at `/tmp/mnist`. For parallel training use
   `experiments.exp022.code.custom.hpc` with a clean, frozen checkout. Set the
   backup path before preparing the plan so the collector can recover it.
4. Sequential execution finishes TR-02 fine-tuning before TR-03. Under Slurm,
   independent sweeps continue during fine-tuning. Both routes use the same
   student trainer and require the same epoch-50 parent weights.

## Add TR-01 students to a v9 campaign

Keep the original campaign and its deployment unchanged. Use a separate
checkout for the extension. Set `PINGLAB_DATASET_CACHE` to the same MNIST
cache and use the same CUDA and SNNLab environment as the parent workers.
Each seed needs both completed parent results in the working bank. The
three workers can run independently. They write separate results and
receipts under a shared directory outside the bank and `experiments/`.

The following examples use `$campaign` for the original working directory,
`$v9_live` for the original portable live directory and `$extra` for a new
working directory. Run the first command once per seed with authorisation.

```sh
module=experiments.exp022.code.custom.tr01_students
uv run --no-sync python -m "$module" train --bank "$campaign/bank/bank.json" \
    --seed 42 --output "$extra/students"
```

After all three workers and the original v9 collector finish, assemble a
separate portable bank. The destination must be new and outside both inputs
and `experiments/`. Use the original compute stage before optional replay.

```sh
uv run --no-sync python -m "$module" assemble --source "$v9_live/compute" \
    --students "$extra/students" --output "$extra/live"
```

Assembly verifies the original bank, receipts and parent checkpoints. It
copies the 120 models and 34 probes, adds the three students under
`$extra/live/compute/tr01/full-mnist/artificial-i/seeds/{42,43,44}/` and
records a new compute ID and file inventory. It leaves the original bank
in place. No additional inference or training is needed for assembly.

## CSD3 scheduling

Use a clean checkout on Wilkes3 with the pinned environment already installed
in `.venv`. Stage the checkout and retrieve results separately over SSH.
Use a fresh directory on shared storage outside the checkout for each campaign.
The local Mac and any other checkout need their own backup checks before
replacement. The CSD3 guard can only see the data in the CSD3 checkout.

On an allocated GPU, check the native training and probe paths with fabricated
inputs before submitting the arrays. The device check prevents a false pass
from skipped CUDA tests. These tests use small networks and do not measure
production memory use or wall time.

```sh
uv run --no-sync python -B -c 'import torch; assert torch.cuda.is_available()' &&
uv run --no-sync python -B -m pytest -q -p no:cacheprovider \
    experiments/exp022/code/test.py -k 'native_training_snapshots and cuda'
```

### 1. Prepare and review

Run these commands from the CSD3 checkout. Set `PINGLAB_RERUN_BACKUP` first
if replacing existing results. The login node and workers must see the
same environment, cache, source revision and plan path. Keep the plan and
bank together. Older plans cannot be reused with this workflow.

```sh
export work=/rds/user/em586/hpc-work
export campaign="$work/exp022-sl2-01"
export plan="$campaign/plan.json"
export launcher=experiments.exp022.code.custom.hpc
uv run --no-sync python -m "$launcher" prepare --root "$campaign" --plan "$plan" \
    --mnist-cache "$work/datasets/mnist"
uv run --no-sync python -m "$launcher" review "$plan"
```

Preparation freezes the registry, resources, source and reserved compute ID.
Review prints the commands with symbolic job IDs. To check resource requests
against CSD3 before submission, use `review "$plan" --test-only`. This contacts
Slurm to check each job independently. Actual dependency IDs exist only after
submission.

| Stage | Array | GPUs at once | Per-task limit | Waits for |
| --- | --- | ---: | ---: | --- |
| TR-01 | `0-5%6` | 6 | 24 h | None |
| TR-02 parents | `6-41%8` | 8 | 4 h | None |
| TR-03 to TR-07 | `42-101%10` | 10 | 6 h | None |
| TR-02 students | `0-17%8` | 8 | 2 h | All TR-02 parents |
| Collector | Single job | 1 | 2 h | All four arrays |

Each job requests one A100, eight CPUs and 32 GB of host RAM on
`OLEARY-SL2-GPU`, partition `ampere`, QoS `gpu1`. The two TR-02 arrays run in
sequence. Peak concurrency is 24. These wall times set limits. The compiled
base trainer has yet to complete a full production campaign on CSD3.

### 2. Submit only when authorised

```sh
uv run --no-sync python -m "$launcher" review "$plan" --live
```

The submitter writes intent and acknowledged job IDs to
`bank/submissions/0000.json`. Find logs in `bank/logs/` and task records in
`bank/status/`. Workers validate outputs in private attempt directories before
moving them into `bank/cells/` or `bank/students/`. The collector validates
all 120 results, creates 34 probes and atomically publishes the portable
`experiments/exp022/data/live/compute/` on CSD3. It records the run ID and
checksums in `bank/published.json`. Keep the working bank until verification
and retrieval are complete.

### 3. Recover explicitly

```sh
uv run --no-sync python -m "$launcher" recover "$plan"
```

This previews reasons, indices and dependencies. It batches `squeue` and
`sacct` reads. Leave at least 120 seconds between recurring scheduler checks.
Review the logs first. Confirm the cause is resolved before retrying.
Recovery requires the exact source revision and runtime frozen in the plan.
After a code fix, keep the old campaign for audit, deploy a clean checkout
of the corrected commit and prepare a fresh campaign and plan.

```sh
uv run --no-sync python -m "$launcher" recover "$plan" --live
```

1. The live command checks state again and records a linked receipt. Leave
   queued or running stages alone. Wait for old dependent jobs to clear.
   Missing accounting, an unconfirmed submission or an unidentified lock owner
   blocks recovery. Reconcile those cases with Slurm before proceeding.
   Never delete a receipt to force another submission.
2. A retry verifies any existing result before training. If a parent changes,
   its student checks both inputs again. A matching result can be reused.
   An unfinished task starts from the beginning with its old files preserved.
3. When only collection failed, recovery submits only a collector. If publication
   succeeded but its final receipt is missing, the collector verifies the
   matching live bank and repairs the receipt without training or new probes.
