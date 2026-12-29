#!/bin/bash
#SBATCH --account=OLEARY-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --qos=gpu1
#SBATCH --job-name=exp022-quick
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:09:00
#SBATCH --no-requeue
#SBATCH --output=../exp022-quick-%j.log
set -euo pipefail

output="${1:?supply a fresh output path outside the checkout}"
source libraries/hpc/load-wilkes-modules.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PINGLAB_DEVICE=cuda SNNLAB_DEVICE=cuda PYTHONUNBUFFERED=1
cache=/rds/user/em586/hpc-work/datasets/mnist
libraries/hpc/ensure-mnist-link.sh "$cache"
exec uv run --no-sync python -B experiments/exp022/code/compute.py \
    --preflight "$output" --mnist-cache "$cache" --quick
