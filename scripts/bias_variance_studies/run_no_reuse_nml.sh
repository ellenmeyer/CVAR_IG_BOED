#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON=.venv/bin/python
SCRIPT=scripts/bias_variance_studies/no_reuse_nml_mpi.py
DATA_DIR=data/reuse_study/no_reuse_nml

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
            --fixed 10000 --d 3.0 --noise 0.5 --trials 500 --seed 12345
    fi
}

run_config L 1000

"$PYTHON" -c 'import numpy as np
path = "data/reuse_study/no_reuse_nml/no_reuse_ratio_vary=L_N=10000_M=10000_L=1000_d=3.0_noise=0.5_trials=500_seed=12345.npz"
with np.load(path) as data:
    first_seconds = float(data["runtime_sec"])
values = (1000, 5000, 10000, 50000)
costs = []
for sweep in ("L", "M", "N"):
    for value in values:
        config = {"N": 10000, "M": 10000, "L": 10000}
        config[sweep] = value
        costs.append(config["N"] * (config["M"] + config["L"]))
remaining_hours = first_seconds * (sum(costs) - costs[0]) / costs[0] / 3600
print(f"First configuration: {first_seconds / 60:.1f} minutes; rough time remaining: {remaining_hours:.1f} hours", flush=True)'

for sweep in L M N; do
    for value in 1000 5000 10000 50000; do
        if [[ "$sweep" == L && "$value" == 1000 ]]; then
            continue
        fi
        run_config "$sweep" "$value"
    done
done

"$PYTHON" plotting/reuse_study/plot_no_reuse_nml.py
