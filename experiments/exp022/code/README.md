# Training PING networks on MNIST

TR-01 to TR-06 train 81 base models and 21 artificial-inhibition students.
The 21 COBA models and all PING models use a voltage-gradient divisor of 1,000.
New banks contain training evidence only. See the [exp180 checklist](../../exp180/README.md)
for the figure-specific inference needed after training.

TR-02 has two parts and 54 models. First train 36 COBA and PING models across
six activity targets and three seeds. Then fine-tune all 18 COBA models for
ten epochs with artificial inhibition. Each uses the frozen PING teacher at
the same target and seed. Both parents come from epoch 50. The seed identifies
the parent pair. Fine-tuning keeps fixed shuffle and encoder random
streams across pairs.

TR-01 trains six base models and three students, one for each of seeds 42, 43 and 44.
Each starts from its full-MNIST COBA parent at epoch 50. Its frozen PING
teacher is the epoch-50 model from the same seed. As in unpenalised TR-02,
the teacher sets the per-image mean and standard deviation of the artificial
Poisson inhibition. Only the input and readout weights learn.

The TR-01 student uses all 60,000 official MNIST training images. The ordered
split must match the hashes recorded by both parents. It gives 54,000 images
for optimisation and 6,000 for validation, compared with 6,300 and 700 for
TR-02. Neither uses the official test set. Ten epochs at batch size 256 give
2,110 updates per TR-01 student. Students use three validation draws before
fine-tuning and after every epoch. After the last validation, exp022 saves
the results without running the student over the training split again.

For Table 1, use `val_e_hz` and `val_i_hz` at the best-validation epoch
of each 1 Hz TR-02 parent. Use the `best_validation` entry in `analyse/results.json`.

## Code layout

1. [recipe.py](recipe.py) defines the models, settings and training grid.
2. [compute.py](compute.py) selects tasks and runs training and fine-tuning.
   It runs one model per worker process for a shared bank.
3. [evidence.py](evidence.py) records the manifest, verifies native
   checkpoints and parent pairs, exports the three files per model,
   and publishes compute and analysis. Each worker uses
   `model_attempt()` to lock one model and stage its results privately.
   Sequential training and Slurm collection both use `bank_stage()` to
   check, compact and publish a complete bank.
4. [analyse.py](analyse.py) measures and compares saved results.
5. [custom/hpc.py](custom/hpc.py) handles Slurm scheduling, job status and
   explicit recovery.
6. [custom/observations.py](custom/observations.py) selects SNNLab
   measurements and checks update and validation draw counts for base models.

## Training recipe

[recipe.py](recipe.py) defines TR-01 through TR-06. Each call to
`configuration()` builds a fresh bank. The 81 base models carry their
resolved training settings. Each of the 21 student entries identifies a COBA
parent and its matched PING teacher by TR, activity target and seed.
`artificial_configuration()` resolves the fine-tuning settings when the
worker knows the parent run and device.

```python
from experiments.exp022.code import recipe

bank = recipe.configuration()
tasks = recipe.training_grid(bank)
name, path = tasks["tr02", "1hz", "ping", 42]
```

The v13 grid maps 111 selections to 102 fits. The same unpenalised TR-02
PING model supplies three controls at each seed. TR-03 uses it at 6 ms,
TR-04 at 0.1 ms and TR-05 for frozen recurrence. Selecting one of these
conditions returns its TR-02 path. Selecting all conditions schedules
that path once. Each sweep has three independent seeds. Comparisons across
sweeps share these controls.

The physical model index contains no duplicate folders. After verifying
the bank, look up a sweep name in
`bank.details["execution"]["configuration"]["shared_controls"]`. If the name
is absent, use its own entry in the model index. Readers for earlier
banks retain the original independent folders and TR-07. New compute and
analysis use v13 only.

## Native training and observations

Each base model uses one `snnlab.sim.train` call with the compiled training
specification and the original ordered weight draws. SNNLab 0.36.0 owns AdamW,
clipping, constraints, validation and selection. Base training disables fused
optimisation. Nonfinite gradients abort the candidate. Keep FP32 throughout.

On CUDA, base models and students request SNNLab's `compile_mode="default"`,
`cuda_graphs="auto"` and `precision="highest"`. This keeps BF16 autocast
and TF32 off. Check `execution.cuda_graphs` and
`execution.fallbacks` in the exported `config.json` for what actually ran.

Exp022 allows 64 compiled variants per PyTorch code object during training.
The default limit of eight was exhausted at the first short validation
batch (112 images for TR-01 or 188 for the sweeps). This keeps
all short batches, the original gradient settings and highest precision.
The compiler limit is recorded with each run and restored on exit.

1. **Inputs.** Split the same MNIST rows with seed 42. Record hashes of the
   ordered training and validation image IDs. Shuffle with the model seed plus
   the zero-based epoch index. Keep batches of 256 and the final short batch.
   Native `batch_v1` encoding refreshes training spikes each presentation.
   TR-06 draws uniformly from its eleven rates and uses spike counts.
   The three TR-04 models at 0.05 ms unroll 4,000 steps. They encode each
   batch on demand (`dataset_prefetch=0`) for both training and validation.
   Prefetching a second 256-image batch exhausted A100 memory in validation.
   Each full FP32 spike tensor alone occupies 2.99 GiB. Keep unsplit batches
   because SNNLab 0.36 disables training graph replay during gradient
   accumulation. The 6,300 training images still give 25 updates per
   epoch, including a final batch of 156. The worker checks the counts and
   records them in the working bank's `metrics.json` under `protocol.batch_counts`.
2. **Random streams.** Models paired within a seed share ordering and sensory
   streams. The training encoder root is the model seed. Validation uses root
   zero and three fixed draw IDs (20260415–20260417). SNNLab derives rate and
   spike streams separately for each batch from the root, domain, phase,
   epoch, row indices and draw ID. Validation fixes the epoch at zero.
3. **Selection.** Minimise mean validation cross-entropy, excluding the rate
   penalty. Break ties by higher accuracy and then earlier epoch. Only the
   students can select epoch zero. Keep both best and final weights.
4. **Measurements.** The worker checks all three validation draws and records
   the epoch averages. Training loss averages the update losses. The gradient
   norm is measured before clipping. No official test image is presented to
   the network. Exp180 will measure
   [fixed-image rates and rhythmicity](../../exp180/README.md) from final weights.

## Output layout

The v13 bank has 102 models under
`experiments/exp022/data/live/compute/trXX/<condition>/<model>/seeds/<seed>/`.
Every condition and model pair has seeds `42`, `43` and `44`. The bank retains
validation histories and teacher calibration evidence. It omits fixed-image
probes, student rasters and final student training-set evaluations.

| TR | Condition folders | Model folders | Runs |
| --- | --- | --- | ---: |
| `tr01` | `full-mnist` | `ping`, `coba`, `artificial-i` | 9 |
| `tr02` | `no-penalty`, `25hz`, `10hz`, `5hz`, `2.5hz`, `1hz` | `ping`, `coba`, `artificial-i` | 54 |
| `tr03` | `tau-gaba-4.5ms`, `tau-gaba-9ms`, `tau-gaba-12ms`, `tau-gaba-18ms`, `tau-gaba-27ms` | `ping` | 15 |
| `tr04` | `dt-0.05ms`, `dt-0.2ms`, `dt-0.3ms`, `dt-0.6ms` | `ping` | 12 |
| `tr05` | `trainable-ping-init`, `trainable-zero-init`, `trainable-small-init` | `ping` | 9 |
| `tr06` | `variable-rate` | `ping` | 3 |

For example, `tr02/2.5hz/ping/seeds/42/` and
`tr02/2.5hz/artificial-i/seeds/42/` each contain exactly three files.

```text
config.json
history.csv
weights.pt
```

1. **`config.json`** records the model identity, settings, MNIST split,
   validation protocol, network definition hashes, execution precision,
   compilation and replay behaviour, and both checkpoint epochs and hashes.
   For a student it also identifies the two epoch-50 parents and summarises
   the teacher calibration over all 60,000 TR-01 or 7,000 TR-02 images.
2. **`history.csv`** records `epoch,train_loss,val_loss,val_accuracy_pct,val_e_hz,val_i_hz,grad_norm`.
   Validation loss is mean cross-entropy without the rate penalty. Accuracy
   is a percentage. Rates are per neuron in Hz. Gradient norm is the mean
   global norm before clipping. Base models have 50 rows, one per epoch.
   Students include initial validation and ten fine-tuning epochs. Training
   loss, inhibitory rate and gradient norm are blank for students.
3. **`weights.pt`** contains two ordinary PyTorch dictionaries keyed by
   `best_validation` and `final_epoch`. All matrices retain their FP32 bits.
   Base models keep the six original names, including two zero placeholders.
   Students keep five native SNNLab parameters. Clone an expanded zero matrix
   before modifying it. The teacher can be recovered from its PING parent.

## Portable compute bundle

The collector and sequential route use the same exporter. Before publication
it reconstructs the graphs, compares both weight sets to native snapshots,
checks each student against the two saved parents and re-reads all three
files. A failed export leaves the previous live bank in place.

Copy the entire `compute/` directory. It contains all 308 files, including
306 model files and two shared records.

1. **`compute/run.json`** (`exp022.run/v1`) records the stage identity,
   dependencies, Git revision, execution environment, shared recipe,
   retention policy and payload digest. Its `models` index has one entry
   per model. Each entry gives the relative `path` and, for Slurm runs,
   the worker `attempt` with its job ID and native output checksum. Read
   individual settings and validation protocols from each `config.json`.
   The reader checks `metadata_sha256` over the other fields in the record.
2. **`compute/integrity.json`** lists each model file's relative path,
   size and SHA-256 digest. The payload digest in `run.json` covers the
   inventory and all 306 model files.

Use the stage selector `exp022/live/compute`. Optional analysis writes
`analyse/results.json` and `analyse/run.json`. The results contain one
record per fit in `models`, the shared control map and three-seed `means`
by condition and model. Both `best_validation` and `final_epoch` report
validation loss, accuracy (%) and mean firing rates (Hz). Missing inhibitory
rates remain null. Read epoch curves directly from each history CSV.

The [historical report](../report/index.html) stays at /exp022/ with
its original slides and assets, including the retired TR-07 comparison
in Figure 11. Its plotter requires historical recordings. Do not regenerate
it from the training bank.

```python
from pathlib import Path
from libraries.hpc.provenance import load_json
from experiments.exp022.code.evidence import (
    TrainingBank,
    read_model_history,
    read_model_weights,
    verify_training_stage,
)

bank = TrainingBank.read(Path("experiments/exp022/data/live/compute"))
verify_training_stage(bank)
folder = bank.unit("students", "coba_artificial__off__seed42")
config = load_json(folder / "config.json")
history = read_model_history(folder, config)
weights = read_model_weights(folder, config)["final_epoch"]
```

The CSD3 working bank retains native checkpoints and snapshots for
collection and recovery. Each student checks the Poisson fit for every
image before training and records aggregate error and rate summaries.
The input arrays are temporary. To recover individual calibrations, run
the teacher with its saved parent weights and the same inputs.
Exp180 needs the [reader and inference changes](../../exp180/README.md) to use v13.

## Workflow

Run from the repository root. Only run compute with explicit authorisation.

1. `uv run python experiments/exp022/code/compute.py --full` trains the entire bank sequentially. Success replaces live compute and invalidates the previous analysis. With no arguments the command displays help.
2. `uv run python experiments/exp022/code/analyse.py` measures saved live evidence without simulation.

## Full rerun

Training requires a passing [A100 preflight](#a100-preflight). Review the
[backup requirements](#backup-requirements) before replacing live results.

1. Production training uses CUDA with eight CPU threads and SNNLab
   `precision="highest"`. The calibration batch size on CUDA is 64. Keep the original data splits and seeds.
2. The nominal presentation is 200 ms. For 0.3 and 0.6 ms timesteps the executed
   duration is 199.8 ms. The two conditions use 666 and 333 steps respectively.
3. Use a populated MNIST cache. Sequential execution needs the cache
   visible at `/tmp/mnist`. For parallel training use
   `experiments.exp022.code.custom.hpc` with a clean, frozen checkout.
4. Sequential execution finishes TR-02 fine-tuning before TR-03. Under Slurm,
   independent sweeps continue during fine-tuning. Both routes use the same
   student trainer and require the same epoch-50 parent weights.

### Backup requirements

Before replacing an existing live bank, set `PINGLAB_RERUN_BACKUP` to a
directory outside `experiments/`. For Slurm, set it before preparing the
plan so the collector receives the path. Copy these directories from
`experiments/`, preserving the paths shown relative to the backup root.

| Directory | Required when replacing |
| --- | --- |
| `exp022/data/live/` | exp022 |
| `exp180/data/live/` | exp022 or exp180 |
| `exp180/article/assets/` | exp022 or exp180 |
| `exp180/slides/assets/` | exp022 or exp180 |

The [backup check](evidence.py) compares paths and
file contents and rejects symlinks and files shared with the originals.
It also checks for exp180's `compute/details.json`, `analyse/coordinates.json`
and `analyse/arrays.npz` under `data/live/`, plus `figures/figure_grid_1.svg`
through `figure_grid_5.svg` in both asset directories. A fresh CSD3 checkout
with no live bank skips this check. Verify the local originals separately
before copying results back.

### A100 preflight

For a routine check, submit from the clean checkout with a fresh output directory.

```sh
sbatch experiments/exp022/code/custom/quick.sbatch /rds/user/em586/hpc-work/exp022-quick-01
```

The job has nine minutes from allocation, including startup. Queue time is
separate. Three seed-42 cases run two epochs each in one process, using
production network sizes, 200 ms presentations and batches of 256.

1. TR-04 PING at 0.05 ms runs first to measure 4,000 steps before other
   cases allocate GPU memory. Use the complete production split. Each epoch
   has 24 batches of 256 training images and a final batch of 156. Each of
   three validation draws must contain 256, 256 and 188 images in that order.
   The check rejects a shortened pool or enabled prefetch.
2. TR-01 COBA uses 3,680 images. Each validation draw uses batches of 256 and 112.
3. TR-02 PING at 1 Hz uses 4,440 images. Each validation draw uses batches of 256 and 188.

The check records peak allocated and reserved GPU memory, verifies precision,
compilation, graph replay, gradients and checkpoint reload. Select the report
with `PINGLAB_PREFLIGHT_REPORT` for training. It provides no full-job timing
estimates or student calibration. The job never launches training arrays.

#### Full rehearsal

On one allocated Wilkes3 A100, use a clean checkout, the pinned environment
and a populated cache. Choose a fresh directory on shared storage outside
the checkout. The [preflight](custom/preflight.py) writes its manifest,
case logs, native and portable outputs and report there. It submits no jobs
and requires no production bank, backup or Slurm plan.

```sh
export work=/rds/user/em586/hpc-work
export rehearsal="$work/exp022-preflight-01"
libraries/hpc/ensure-mnist-link.sh "$work/datasets/mnist" &&
uv run --no-sync python -B experiments/exp022/code/compute.py \
    --preflight "$rehearsal" --mnist-cache "$work/datasets/mnist"
```

Review `report.json` and the case logs. Only a passing run writes
`passed.json`. Keep the directory intact. In each shell running training or
preparing a live plan, set the path to the reviewed report.

```sh
export PINGLAB_PREFLIGHT_REPORT="$work/exp022-preflight-01/report.json"
```

The command runs **nine cases at seed 42 for two complete epochs each**, one fresh
process per case. Use the production registry, trainers, encoders,
calibration and checkpoint writers. Keep production dimensions, durations,
MNIST splits, batches of 256 and three validation draws. Check the full
registry offline, including the shared controls.

| TR | Cases | What to check |
| --- | --- | --- |
| TR-01 | Full MNIST COBA, PING and artificial-I | Unpenalised training and full calibration |
| TR-02 | 1 Hz COBA, PING and artificial-I | Rate penalty and matched teacher |
| TR-04 | PING at 0.05 ms | Peak memory and runtime for 4,000 steps |
| TR-05 | PING with trainable feedback initialised from PING | Recurrent gradients |
| TR-06 | Variable-rate PING | Rate sampling and spike-count readout |

Only the preflight may pair students with epoch-2 preflight parents.
Verify both parents' seed, condition, checkpoint contents and ordered
image hashes. Freeze the PING teacher and check calibration across the
entire split. Production must reject these checkpoints and require epoch 50.

**Keep every short batch.** The previous compiler failure occurred when
validation switched from 256 images to 112 or 188. A validation set smaller
than one full batch misses this transition.

| Split | Training images | Updates per epoch | Last training batch | Validation images | Last batch per draw |
| --- | ---: | ---: | ---: | ---: | ---: |
| TR-01 | 54,000 | 211 | 240 | 6,000 | 112 |
| Sweeps | 6,300 | 25 | 156 | 700 | 188 |

The full report passes only if all nine cases complete and meet
the following criteria. For failures, retain the expected and observed
values and the log path.

1. **Execution.** Confirm highest-precision FP32, autocast and TF32 off,
   compiler limit 64, active compilation and observed CUDA graph replay
   on repeated training batches. Record fallbacks and verify both validation
   batch transitions.
2. **Results.** Check finite losses and gradients, update counts, all three
   validation draws, firing rates and calibration summaries. Reload the
   selected and final weights from the portable export. Confirm no fixed-image
   probes ran. Two epochs have no accuracy target.
3. **Resources.** Measure peak GPU and host memory, both epoch times,
   calibration and export. TR-04 at 0.05 ms previously timed out after
   epoch 28. Estimate the full job using epoch one plus the remaining
   epochs at the epoch-two rate. Count one-off work once. Flag any estimate
   above the [Slurm limits](#1-prepare-and-review) as a failure.
4. **Reproducibility.** Record the clean commit, dependency lock, SNNLab,
   PyTorch, CUDA, GPU class, dataset hashes and resolved settings. Record
   preflight overrides separately. Recheck the environment in each allocation.

Sequential training and live Slurm submissions (full, filtered or recovery)
check the report before starting. Workers repeat the check on the GPU.
Plan v5 freezes the report path and checksum at preparation. A plan prepared
without a report supports previews only. Prepare a fresh plan after a new
preflight. A changed commit, including a walltime edit, needs a fresh check.
A passing report still requires separate authorisation to start training.

## Select a TR, set, model or seed

Use the folder names in the [output layout](#output-layout) or the shared
sets `tr03/tau-gaba-6ms`, `tr04/dt-0.1ms` and `tr05/frozen-ping`.
Pass the TR and set separately, for example `--tr tr04 --set dt-0.1ms`. Each line from
`--list` identifies one training task. Listing requires neither a bank nor a GPU.

```sh
compute=experiments/exp022/code/compute.py
uv run --no-sync python -B "$compute" --list
uv run --no-sync python -B "$compute" --list --tr tr04
uv run --no-sync python -B "$compute" --list --tr tr02 --set 1hz
uv run --no-sync python -B "$compute" --list --tr tr02 --set 1hz/ping --seed 42
```

A set is the condition folder. For TR-02, `--set 1hz` selects all nine models
at that target. Adding `--seed 42` selects the two parents and their student.
Use `--set 1hz/ping` or `--set 1hz --model ping` to select only PING. Omitted
filters include every matching task. For example, `--seed 44` alone selects
34 models. An empty selection is an error.

After [preparing the campaign](#1-prepare-and-review), use the same selectors
on an allocated GPU with the frozen checkout and shared manifest. SNNLab
reads `/tmp/mnist`, which must point at the cache used when freezing the bank.
This command runs the selection in order, one process per model. It never
collects or publishes. Use the scheduler below for concurrent runs.

```sh
export PINGLAB_DATASET_CACHE="$work/datasets/mnist"
libraries/hpc/ensure-mnist-link.sh "$PINGLAB_DATASET_CACHE"
uv run --no-sync python -B "$compute" --bank "$campaign/bank/bank.json" \
    --tr tr02 --set 1hz/ping --seed 42
```

A student needs both epoch-50 parents for its TR, condition and seed. Include
both in the selection or finish them first. Selecting a student alone never
adds parent jobs. Every worker verifies the input files before use.

## CSD3 scheduling

Use a clean checkout on Wilkes3 with the pinned environment already installed
in `.venv`. Stage the checkout and retrieve results separately over SSH.
Use a fresh directory on shared storage outside the checkout for each campaign.
The local Mac and any other checkout need their own backup checks before
replacement. The CSD3 guard can only see the data in the CSD3 checkout.

For separate troubleshooting on an allocated GPU, check the native training and checkpoint paths with fabricated
inputs before submitting the arrays. The device check prevents a false pass
from skipped CUDA tests. These small networks do not exercise the production
batch transitions or measure production memory and runtime. Those checks
belong to the [A100 preflight](#a100-preflight).

```sh
uv run --no-sync python -B -c 'import torch; assert torch.cuda.is_available()' &&
uv run --no-sync python -B -m pytest -q -p no:cacheprovider \
    experiments/exp022/code/test.py -k 'native_training_snapshots and cuda'
```

### 1. Prepare and review

Run these commands from the CSD3 checkout. For live use, export
`PINGLAB_PREFLIGHT_REPORT` before preparation. Set `PINGLAB_RERUN_BACKUP` first
if replacing existing results. The login node and workers must see the
same environment, cache, source revision and plan path. Keep the plan and
bank together. Prepare a new campaign with working bank manifest version 7.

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
The execution identity hashes both `compute.py` and `evidence.py`.
Slurm and local selections launch [compute.py](compute.py) in a fresh process
for each base model and student. The worker takes the cell name and bank manifest.
The manifest supplies the training settings and output path. Use the original
checkout to recover a prior campaign and prepare a fresh plan for new code.
Review prints the commands with symbolic job IDs. To check resource requests
against CSD3 before submission, use `review "$plan" --test-only`. This contacts
Slurm to check each job independently. Actual dependency IDs exist only after
submission.

| Stage | Array | GPUs at once | Per-task limit | Waits for |
| --- | --- | ---: | ---: | --- |
| TR-01 | `0-5%6` | 6 | 24 h | None |
| TR-02 parents | `6-41%8` | 8 | 4 h | None |
| TR-03 to TR-06 | `42-80%10` | 10 | 6 h | None |
| TR-01 students | `81-83%3` | 3 | 24 h | Selected TR-01 parents |
| TR-02 students | `84-101%8` | 8 | 2 h | Selected TR-02 parents |
| Collector | Single job | 1 | 2 h | All five arrays in the full campaign |

Each job requests one A100, eight CPUs and 32 GB of host RAM on
`OLEARY-SL2-GPU`, partition `ampere`, QoS `gpu1`. Within each submission the
student arrays follow their respective parent arrays. The launcher limits the
campaign to 24 GPUs, counting scheduled arrays across submissions. The
TR-01 student limit is provisional. No full compiled campaign has completed
on CSD3 yet.

### 2. Submit only when authorised

Choose one workflow per campaign.

1. For a fresh full campaign, use
   `uv run --no-sync python -m "$launcher" review "$plan" --live`.
   It submits all 102 tasks and a collector with `afterok` dependencies on
   every training array.
2. For separate submissions, use the same plan and pass selectors to
   `review`. The examples below are previews. Add `--live` to an authorised
   command to submit it. Disjoint selections can run concurrently, including
   separate seeds of the same model. Keep the original plan for every task.

```sh
uv run --no-sync python -m "$launcher" review "$plan" --tr tr01
uv run --no-sync python -m "$launcher" review "$plan" --tr tr02 --set 1hz/ping --seed 42
uv run --no-sync python -m "$launcher" review "$plan" --tr tr02 --set 1hz/ping --seed 43
uv run --no-sync python -m "$launcher" review "$plan" --tr tr04 --set dt-0.05ms
```

A filtered submission never includes the collector. Each task keeps its
original array index. The launcher records successive submissions in
`bank/submissions/0000.json`, `0001.json` and so on. It refuses overlapping
requests. Use explicit recovery for failed work. The live command checks
Slurm for existing jobs before reserving more GPUs.

Find logs in `bank/logs/` and task records in `bank/status/`. Each worker
locks one model, validates its result privately, then moves it into
`bank/cells/` or `bank/students/`. Both TR-01 and TR-02 students live in
this bank. Once all 102 results are complete and the arrays have finished,
preview collection, then submit it separately with authorisation.

```sh
uv run --no-sync python -m "$launcher" review "$plan" --collect-only
uv run --no-sync python -m "$launcher" review "$plan" --collect-only --live
```

The collector verifies every result and matched parent, then atomically
publishes the portable `experiments/exp022/data/live/compute/`
on CSD3. It records the run ID and checksums in `bank/published.json`.
After transfer, compare the SHA-256 of `compute/run.json` with the receipt's
`run_sha256` and run the [bank verification](#portable-compute-bundle).
Keep the working bank until verification and retrieval are complete.

### 3. Recover explicitly

```sh
uv run --no-sync python -m "$launcher" recover "$plan"
```

Recovery covers only tasks requested in the submission receipts, including
intended stages after an interrupted submission. It retries collection only
if collection was requested. Wait for active subsets of the same stage to
finish before recovering that stage. The preview shows reasons, indices
and dependencies. It batches `squeue` and `sacct` reads. Leave at least 120
seconds between recurring scheduler checks.
Review the logs first. Confirm the cause is resolved before retrying.
Recovery requires the exact source revision and runtime frozen in the plan.
After a code fix, deploy a clean checkout of the corrected commit and
prepare a fresh campaign and plan.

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
   matching live bank and repairs the receipt without retraining.
