#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mpirun -n 12 .venv/bin/python scripts/new_bias_variance/sq_util_function_of_y.py --d 3 --noise 0.0001 --sample 500