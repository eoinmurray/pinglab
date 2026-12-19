# exp152 — Spiking control of a rotary joint

Control a rotary joint using separate flexor, extensor and plant ROS2 processes. Record
neural activity, joint motion and execution timing; the streaming controller is not hard
real-time.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp152/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp152/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute runs a ROS2 acquisition and requires explicit authorisation.

```sh
bash experiments/archive/exp152/code/custom/run.sh --duration 30 --max-lag-ms 8000 --compile
uv run python experiments/archive/exp152/code/analyse.py --source exp152/live/compute
uv run python experiments/archive/exp152/code/custom/plots.py --source exp152/live/analyse
```

Acquisition requires Docker/Colima with four CPUs. `SNNLAB_DOCKER_CONTEXT` overrides the
default `colima-snnlab-ros2` context.

To run automated checks:

```sh
uv run pytest experiments/archive/exp152/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — acquire ROS2 recordings and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `custom/plots.py` — preview new figures from an explicit analysis.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `Dockerfile` — container environment for ROS2 acquisition.
7. `../report/` — Demolab Article, evidence manifest and figure restoration.
8. `test.py` — automated checks.
