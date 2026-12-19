# Pinglab compute and experiment procedures

Read the [experiment rules](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#experiment-rules) before using these instructions.

<a id="saving-and-consuming-results"></a>
<a id="migrating-scratch-work-to-an-experiment"></a>
<a id="parallel-compute"></a>

### Task-specific references

Read only the relevant section of [Experiment Procedures](#experiment-procedures)
for native calls, migration or parallel workers. Read [Compute](#compute-rules)
when operating resources and [the live workspace guidance](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#layout-and-configuration) when producing,
consuming or managing runs.

## Compute Rules

1. Simulations require the authorization described in
   [Experiment Rules](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#execution-permission). Paid work
   requires authorization for its scope and resources; do not ask again within
   existing authorization. Inspect the recipe and resource request before launch.
2. Use the local Mac for development, small tests, plotting and analysis, not CUDA
   training. Hetzner (`ssh hetzner`) is the persistent control host: orchestration
   and monitoring only, not simulations, training or simulation-backed tests.
3. Olorin is shared: inspect availability, select an idle GPU explicitly and keep
   heavy files under `/scratch/em586`. On CSD3/Wilkes3 (`ssh csd3`), run substantial
   work inside Slurm allocations, never on login nodes. Batch scheduler requests;
   leave at least 120 seconds between recurring checks.
4. Use the maintained [HPC deployment](../libraries/hpc/README.md) and
   [Modal dispatcher](../libraries/modal_dispatcher/README.md) workflows.
   Keep run/job/call IDs and logs. Investigate ambiguous submissions before retrying;
   collect and validate outputs before cleanup. Keep credentials out of Git and chat.

Read [Compute Access](#compute-access) only for the host being operated.

## Compute access

Read the relevant host section when connecting or preparing a job. Authorization
and host roles are defined in [Compute Rules](#compute-rules).
Commands below are examples, not startup steps.

### Local Mac — development and analysis

Use for editing, small tests, plotting and analysis. Not for CUDA training.

```sh
cd /Users/eoin/pinglab
uv sync --dev
uv run python experiments/exp022/code/compute.py --help
```

### Hetzner — persistent control host

`pinglab-codex` is our always-on host for persistent sessions, orchestration and monitoring, not heavy numerical work.

```sh
ssh hetzner
tmux list-sessions
tmux attach -t <session-name>

# Olorin is also accessible from Hetzner.
ssh olorin
```

### Olorin — shared, large-memory GPUs

Shared machine with four RTX PRO 6000 Blackwell GPUs, approximately 96 GB VRAM each. No Slurm: check availability and select an idle GPU explicitly. Keep heavy files under `/scratch/em586`.

```sh
ssh olorin
nvidia-smi
cd /scratch/em586/pinglab

# Replace N with an idle GPU index.
CUDA_VISIBLE_DEVICES=N uv run python experiments/exp022/code/compute.py
```

### CSD3 / Wilkes3 — queued A100 jobs

We often refer to CSD3 / Wilkes3 as “hpc”. This is shorthand for this compute option, not a separate provider or SSH alias.

Connect with `ssh csd3`; authentication requires the CSD3 login token. Submit prepared Slurm scripts using the appropriate service level:

| Service | Account | Partition | QOS | Use |
|---|---|---|---|---|
| SL2 | `OLEARY-SL2-GPU` | `ampere` | `gpu1` | Planned production |
| SL3 | `OLEARY-SL3-GPU` | `ampere` | `gpu2` | Lower-priority work that can wait |

```sh
ssh csd3
mybalance

# Submit using one of these:
sbatch --account=OLEARY-SL2-GPU --partition=ampere --qos=gpu1 --gres=gpu:1 job.slurm
sbatch --account=OLEARY-SL3-GPU --partition=ampere --qos=gpu2 --gres=gpu:1 job.slurm

# Monitor, inspect and cancel.
squeue -u "$USER"
scontrol show job <job-id>
scancel <job-id>
```

Run substantial work inside Slurm allocations, never on login nodes. Batch status checks and leave at least 120 seconds between recurring Slurm requests; use job arrays for large batches.

### Modal

Use the [Modal dispatcher README](../libraries/modal_dispatcher/README.md)
for authentication, dispatch, explicit source inputs, collection and recovery.
Use the [HPC deployment README](../libraries/hpc/README.md) for maintained
CSD3 deployment commands rather than constructing a new submission workflow.

## Experiment procedures

Read only the section needed for the task. Standing constraints live in
[Experiment Rules](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#experiment-rules); these examples do not authorize execution.

### Scratch migration procedure

1. Allocate a never-used ID under [Identity and dependencies](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#identity-and-dependencies).
2. Adapt required source to the standard layout: settings in `code/recipe.py`, separate
   execution stages in `code/`, extra modules in `code/custom/`, tests in
   `code/test.py` and a brief `code/README.md`. Article assets stay in the article’s own directory.
3. Remove scratch imports, hard-coded scratch paths and local-file dependencies.
   Reuse maintained helpers and SNNLab; identify scientific inputs explicitly.
4. Preserve existing outputs' original settings and provenance. Follow
   [the evidence requirements](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#identity-and-dependencies) for import or recovery, or generate
   new runs; moving files does not validate evidence or change its settings.
5. Run tests, check side-effect-free imports and verify independence from the
   original scratch directory. Follow Compute and Pingstore Rules for execution.
6. Remove the scratch directory only after verification and preservation of needed
   source and results. Update migrated report paths and evidence under Writing Rules.

### Generating network diagrams

1. Save one circuit diagram per unique architecture from an actual compiled bundle:
   `bundle.visualise(diagram_path, view="circuit")` (`snnlab.lang.Bundle.visualise`).
2. Save the complete bundle separately with `bundle.write(bundle_path, visualise=False)`.
   Avoid `visualise=True` per sweep bundle; it generates all three views in SVG and PNG.
3. Reuse diagrams across parameter, seed, timestep and sweep changes; generate
   another only when the network structure changes.

### Capturing network snapshots

1. Capture resolved network settings and parameters with SNNLab's native snapshots.
2. For training, require end-of-training and best-validation-checkpoint snapshots;
   use each checkpoint's actual parameters. A pre-training snapshot is not required.
3. For simulation, including inference, require only a simulation-start snapshot.
4. Pass native snapshots directly to execution calls:

   ```python
   from snnlab.sim import SnapshotSpec

   # Simulation or inference:
   snapshot = SnapshotSpec(path=snapshot_path, stage="start", parameters=True)

   # End of training:
   snapshot = SnapshotSpec(path=snapshot_path, stage="end", parameters=True)

   # Pass snapshot=snapshot to simulate(...) or train(...).
   ```

5. Call keyword-only `simulate(...)` and `train(...)` directly, spelling out arguments
   without request-dictionary unpacking or wrappers. `ExecutionSpec` is internal
   since 0.21; `simulate` handles inference since 0.23, when `infer` was removed.
6. Group optimizations in `Performance(...)`; retain requested policy in the recipe
   and native resolved performance metrics. `SNNLAB_DEVICE` overrides automatic selection.
7. Use distinct snapshot paths per execution and retain files in Pingstore.
   Snapshots preserve metadata and parameters; they are not resumable checkpoints.
8. Bind report parameter tables to native snapshots and recorded configuration under
   [the scientific content guidelines](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/design/foundations.md#scientific-content). Keep formatting
   in reports; do not duplicate parameter payloads or add parameter-table serializers.
9. For native calls, write the bundle locally with `visualise=False` and let SNNLab
   capture `snapshot=SnapshotSpec(...)`. For custom loops, keep the native lifecycle
   adapter in `custom/`; never duplicate metadata or parameter serialization.

### Running parallel compute

1. Follow `experiments/exp124/code/compute.py` for independent work on one multi-GPU
   host, including Modal.
2. Define work items with stable IDs and device allocations. Validate resources
   before loading data and divide CPU threads between workers.
3. Use one worker function for sequential and parallel work. Prepare shared inputs
   once and verify their checksums before and after execution.
4. Give workers disjoint exports and scratch files. Use
   `hpc.concurrent_compute.run_active_workers` for spawned processes, completion
   records, output-hash validation and cancellation on failure.
5. Give one coordinator ownership of `live_stage`, output validation and merging,
   execution provenance and run completion. Workers must not edit its manifest.
6. Expose `--parallel`; Modal supplies resources and forwards it within one invocation.
   The helper is non-resumable. Follow [Compute Rules](#compute-rules) for
   dispatch and [layout and configuration](https://github.com/eoinmurray/demolab/blob/demolab-v7.2.1/demolab/templates/python-experiment/README.md#layout-and-configuration) for storage.
