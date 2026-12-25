# Modal dispatcher

Run an experiment's compute stage on Modal and collect it locally.
Dispatch launches paid work and requires explicit authorisation.

## Commands

Authenticate once:

```sh
uvx --from 'modal>=1.1,<2' modal setup
```

Dispatch, then use the exact printed job ID for collection:

```sh
uv run --no-project --python 3.12 --with 'modal>=1.1,<2' \
  python -m libraries.modal_dispatcher dispatch --experiment exp141 --gpu H100

uv run --no-project --python 3.12 --with 'modal>=1.1,<2' \
  python -m libraries.modal_dispatcher check --run-id JOB_ID --collect
```

`dispatch --help` lists resource options. Defaults are one A10G, four CPUs,
16384 MiB RAM and a 24-hour timeout. Use `--gpu none` for CPU-only work, or a Modal
GPU count such as `--gpu A100-80GB:2`. The caller selects resources appropriate to
the recipe. The dispatcher sets native
`SNNLAB_DEVICE`, existing legacy device variables and CPU thread environment
variables. Experiments may impose their own resource/thread settings.

Arguments after `--` go directly to the experiment's compute CLI, without a shell.
Scientific configuration stays in the recipe; this tool adds no training knobs.
`--smoke` sets `PINGLAB_SMOKE` for experiments declaring that profile in their
compute entrypoint or recipe; others reject the request before dispatch.
Check the experiment's help for its actual protocol names and supported arguments.

## Source directories

Declare each direct input with its experiment role and pass the same selection
to the script. For a compute script that accepts a trained network via `--source`, set `EXPERIMENT` to its ID and use

```sh
uv run --no-project --python 3.12 --with 'modal>=1.1,<2' \
  python -m libraries.modal_dispatcher dispatch --experiment "$EXPERIMENT" \
  --gpu none --cpu 1 --timeout 21600 \
  --input trained_network=exp022/archive/original-bank/compute \
  -- --source exp022/archive/original-bank/compute
```

The dispatcher transfers selected directories and their ancestors to an isolated
worker. Use `--direct-inputs-only` only if no ancestor files are needed.
`--root PATH` selects the local experiments directory. The worker runs the
ordinary compute CLI. Check Linux compatibility and required datasets first.

The image installs the submitted `uv.lock` and retains Git HEAD as its baseline.
Current `experiments/`, `libraries/`, `pyproject.toml` and `uv.lock`, including local
edits and deletions, replace that baseline on the worker. Local datasets,
credentials and scientific directories are not uploaded wholesale; only explicit input runs
are transferred. Other data must be acquired by the experiment itself.

HEAD normally must be fetchable from the public repository. An explicit
`PINGLAB_MODAL_GIT_BUNDLE` containing the exact checkout HEAD can supply local
commits over `PINGLAB_MODAL_BASE_COMMIT`, a public full commit hash. Optional
`PINGLAB_MODAL_IMAGE_ID` reuses a chosen built image; the worker still checks the
installed SNNLab version against the submitted lock. Set
`PINGLAB_MODAL_CUDA_DEVEL=1` to build with the CUDA 12.8 development toolkit
when the worker needs to compile CUDA code. Do not edit mounted sources
during upload.

## Durability and collection

Dispatch invokes `modal run --detach` and `Function.spawn()`. The worker continues
independently after acknowledged submission, following Modal's
[asynchronous invocation durability](https://modal.com/docs/guide/function-invocation-methods#durability).
The local process saves the receipt before spawning, then saves the acknowledged
call ID. The receipt retains the exact command, environment, resources and input
pins under `experiments/.jobs/JOB_ID/`. The job ID identifies a transfer.
The experiment creates its own scientific identity.

1. `pending`: the worker has not returned; checks use `get(timeout=0)`.
2. `completed`: remote results are ready; `--collect` downloads and validates them.
3. `collected`: the local completed run validates; repeat checks need no network.
4. `submission_unknown`: no call ID was acknowledged and no completion marker
   exists. Investigate the saved app/dispatch rather than submitting again.

Checks never load the training app, build images or restart work. Interrupted
collection can be retried under the same job ID; concurrent collectors are
rejected. The worker commits validated results and a completion marker to the
existing `pinglab-compute-results` volume before returning. Collection prefers
that durable marker, including after call-result retention expires. Execution
metadata is retained under `execution.modal` in the completed `details.json`.
Remote errors propagate. There is no automatic retry or training resumption.

The Mac needs connectivity for dispatch and collection, not throughout training.
For progress use `modal app logs APP_ID` with the saved app ID. Missing a check
while the Mac sleeps has no effect on remote execution.

## Implementation and verification

1. `__main__.py`: common dispatch/check CLI.
2. `request.py`: experiment validation and frozen execution request.
3. `app.py`: Modal image, detached submission and remote worker.
4. `jobs.py`: receipts, status and collection.
5. `inputs.py`: validated source-run transfer and restoration.

Run `uv run python -m pytest libraries/modal_dispatcher/tests -q` for local tests.
These tests use mocks and a tiny local subprocess fixture, with no Modal calls,
scientific execution, data downloads or paid resources.
