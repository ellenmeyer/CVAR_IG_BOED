#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1


for s in 100000
do 
    echo "Noise 0.5"
    mpirun -n 12 .venv/bin/python scripts/new_bias_variance/sq_b_v_reuse_alpha_N.py --d 3 --noise 0.5 --batch_size 128 --sample "$s" --alphas 0.0 0.1 0.2 0.25 0.3 0.4 0.5 0.6 0.7 0.75 0.8 0.9 0.95
    echo "Noise 0.0001"
    mpirun -n 12 .venv/bin/python scripts/new_bias_variance/sq_b_v_reuse_alpha_N.py --d 3 --noise 0.0001 --batch_size 128 --sample "$s" --alphas 0.0 0.1 0.2 0.25 0.3 0.4 0.5 0.6 0.7 0.75 0.8 0.9 0.95
done


