# HPC experiment deployment

From the repository root, preview a CSD3 / Wilkes3 deployment:

```sh
uv run python -m libraries.hpc deploy \
  --experiment exp141 \
  --remote-dir /rds/user/em586/hpc-work/deployments/exp141-first \
  --service SL3 --walltime 04:00:00 \
  --cpus 4 --memory-gb 32 --gpus 1 \
  --receipt .scratch/hpc/exp141-first.json
```

1. Inspect the printed commit, resources, destination and experiment arguments.
   Add `--live` to upload and submit. Live deployment requires a clean committed
   checkout, including new files. Nothing contacts SSH or Slurm during preview.
2. Sources travel as a Git bundle, preserving the commit and lockfile. The new
   remote directory must not exist. Its `repo/` is a detached checkout; deployment
   metadata, the batch script and logs stay outside it. SSH uses `csd3` by default,
   including the configured authentication. Git, tar and uv must be available on
   CSD3; uv is also found in `$HOME/.local/bin`.
3. Dependency installation (`uv sync --frozen`) and execution happen inside the
   Slurm allocation. Workers load the maintained Wilkes3 module stack. SL2 selects
   `OLEARY-SL2-GPU` / `gpu1`; SL3 selects `OLEARY-SL3-GPU` / `gpu2`, both on `ampere`.
   GPU count, CPU threads, memory and walltime are explicit resource options.
   `--environment /existing/repo/.venv` reuses a complete environment without
   installing or copying dependencies. Its adjacent `uv.lock` must match the
   submitted lock; dependency consistency is checked inside the allocation.
   Deployment sources take precedence over editable project paths in that environment.
   `--gpus 0` selects CPU execution within this same partition.
4. Choose `--stage compute` or `--stage analyse`. Arguments after `--` go
   directly to the script. Each deployment runs one stage.
5. For analysis, for example, use `--stage analyse --input exp080/live/compute`
   with experiment exp080 and pass `-- --source exp080/live/compute` last.
   Repeat `--input` for each source. Ancestors are transferred unless you
   specify `--direct-inputs-only`. Provision external datasets separately.
   Use `--dataset-cache /shared/cache` to set `PINGLAB_DATASET_CACHE`.
6. The receipt is created before any remote mutation and records the acknowledged
   job ID. Never retry a receipt after a failed or ambiguous response: inspect
   its status, destination and Slurm first. Use a fresh destination and receipt
   for a deliberately new job. No automatic resubmission or cleanup occurs.
7. Use `ssh csd3 'squeue -j JOB_ID'` for a status check and retain at least
   120 seconds between recurring scheduler queries. Logs are in the deployment's
   `logs/`; scientific outputs are under `repo/experiments/expXXX/data/` for active
   experiments and `repo/experiments/archive/expXXX/data/` for archived ones.
8. After successful completion, transfer the deployment's `completion.json`
   and the experiment’s `data/live/` into a fresh local directory,
   preserving the relative paths. Run
   `uv run python -m libraries.hpc collect --receipt .scratch/hpc/exp141-first.json --directory PATH`.
   Collection checks the job, stage, file sizes and original selections before
   replacing live. Retry incomplete transfers in the same staging directory.

The other modules preserve the existing experiment-specific array/collector
adapters: `slurm_submit.py`, `slurm-stage.sbatch`, the Wilkes/MNIST shell helpers,
and `concurrent_compute.py`. Existing adapters now import them from `libraries.hpc`.
Use the generic CLI for new deployments; it does not assume these specialized
bank protocols.
