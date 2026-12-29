#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON=.venv/bin/python
SCRIPT=scripts/bias_variance_studies/no_reuse_nml_mpi.py
DATA_DIR=data/reuse_study/no_reuse_nml_small_alpha
PLOT_DIR=plots/reuse_study/no_reuse_nml_small_alpha

run_config() {
    local sweep=$1 value=$2 n=10000 m=10000 l=10000 path
    case "$sweep" in
        N) n=$value ;;
        M) m=$value ;;
        L) l=$value ;;
    esac
    path="$DATA_DIR/no_reuse_ratio_vary=${sweep}_N=${n}_M=${m}_L=${l}_d=3.0_noise=0.5_trials=500_seed=12345.npz"
    if [[ -f "$path" ]]; then
        echo "Already saved: $path"
    else
        mpirun -n 14 "$PYTHON" "$SCRIPT" --vary "$sweep" --values "$value" \
            --fixed 10000 --d 3.0 --noise 0.5 --trials 500 --seed 12345 \
            --alphas 0.001 0.01 0.05 0.1 0.15 --output-dir "$DATA_DIR"
    fi
}

for sweep in L M N; do
    for value in 1000 5000 10000 50000; do
        run_config "$sweep" "$value"
    done
done

"$PYTHON" plotting/reuse_study/plot_no_reuse_nml.py \
    --data-dir "$DATA_DIR" --output-dir "$PLOT_DIR"
