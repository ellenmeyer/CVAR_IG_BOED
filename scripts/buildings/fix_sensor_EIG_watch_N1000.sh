#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
DATA_DIR="data/buildings/fixed_sensor_eig"
exec >> "$DATA_DIR/watch_N1000.log" 2>&1

echo "Watching N=1000 results: $(date)"
for building in 0 2 3 8 10 12 13 15 23; do
    for alpha in 0 0.25 0.5 0.75 0.9; do
        path="$DATA_DIR/building=${building}_alpha=${alpha}_noise=0.0001_samples=1000_grid_num=101_seed=6.npz"
        while [[ ! -f "$path" ]]; do
            if grep -q 'Traceback\|MPI_ABORT' "$DATA_DIR/run_N1000.log"; then
                echo "The MPI run reported an error before $path was saved."
                exit 1
            fi
            sleep 5
        done
        echo "Plotting building $building after alpha=$alpha: $(date)"
        MPLCONFIGDIR=/private/tmp/fixed_eig_mpl XDG_CACHE_HOME=/private/tmp/fixed_eig_cache \
            python plotting/buildings/plot_fix_sensor_EIG.py \
            --buildings "$building" --samples 1000 --allow-partial
        if [[ "$alpha" == 0.9 ]]; then
            MPLCONFIGDIR=/private/tmp/fixed_eig_mpl XDG_CACHE_HOME=/private/tmp/fixed_eig_cache \
                python plotting/buildings/plot_fix_sensor_EIG_difference.py \
                --buildings "$building" --samples 1000
        fi
    done
done
echo "All N=1000 figures saved: $(date)"
