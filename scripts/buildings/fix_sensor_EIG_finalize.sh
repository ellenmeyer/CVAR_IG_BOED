#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
DATA_DIR="data/buildings/fixed_sensor_eig"
LOG="$DATA_DIR/finalize_N5000.log"
exec >> "$LOG" 2>&1

echo "Watching for completed N=5000 buildings: $(date)"
buildings=(0 2 3 8 10 12 13 15 23)
alphas=(0 0.25 0.5 0.75 0.9)
for building in "${buildings[@]}"; do
    while true; do
        complete=true
        for alpha in "${alphas[@]}"; do
            path="$DATA_DIR/building=${building}_alpha=${alpha}_noise=0.0001_samples=5000_grid_num=101_seed=6.npz"
            if [[ ! -f "$path" ]]; then
                complete=false
                break
            fi
        done
        if "$complete"; then
            break
        fi
        if grep -q 'Traceback\|MPI_ABORT' "$DATA_DIR/run_N5000.log"; then
            echo "The MPI run reported an error before building $building completed."
            exit 1
        fi
        sleep 30
    done
    echo "Plotting building $building: $(date)"
    MPLCONFIGDIR=/private/tmp/fixed_eig_mpl XDG_CACHE_HOME=/private/tmp/fixed_eig_cache \
        python plotting/buildings/plot_fix_sensor_EIG.py --buildings "$building" --samples 5000
done
echo "All nine N=5000 figures saved: $(date)"
