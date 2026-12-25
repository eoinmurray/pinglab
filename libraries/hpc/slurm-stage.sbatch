#!/bin/bash
set -euo pipefail

plan="${1:?reviewed plan path is required}"
stage="${2:?stage is required}"
repo="${3:?frozen checkout path is required}"
environment="${4:?gpu or cpu environment is required}"
experiment="${5:?experiment module is required}"

cd "$repo"
if [[ "$environment" == "gpu" ]]; then
  source libraries/hpc/load-wilkes-modules.sh
elif [[ "$environment" == "cpu" ]]; then
  source /etc/profile.d/modules.sh
  module purge
  module load rhel8/default-icl
else
  echo "unknown execution environment: $environment" >&2
  exit 2
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PINGLAB_NO_SYNC=1
cache="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["mnist_cache"])' "$plan")"
libraries/hpc/ensure-mnist-link.sh "$cache"
module="experiments.${experiment}.hpc"
if [[ "$experiment" == exp022 ]]; then
  module=experiments.exp022.code.custom.hpc
  export PINGLAB_DEVICE=cuda SNNLAB_DEVICE=cuda PINGLAB_DATASET_CACHE=/tmp/mnist
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
fi
exec .venv/bin/python -m "$module" worker "$plan" "$stage"
