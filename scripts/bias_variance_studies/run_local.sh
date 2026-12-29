#!/bin/bash

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mpirun -np 12 python scripts/bias_variance_studies/reuse_study_fast_mpi.py \
    --d 3.0 \
    --noise 1e-5 \
    --trials 1000 \
    --samples 100 500 1000 10000 \
    --alphas 0 0.25 0.5 0.75 0.9