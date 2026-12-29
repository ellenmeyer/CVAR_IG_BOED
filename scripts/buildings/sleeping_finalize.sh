#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p data/buildings/sleeping_bo
exec >> data/buildings/sleeping_bo/finalizer.log 2>&1

echo "Finalizer waiting: $(date)"
while true; do
    if grep -q 'Sleeping symmetry BO completed' data/buildings/sleeping_bo/run.log; then
        echo "BO batch completed: $(date)"
        python scripts/buildings/sleeping_compare_grid.py --phase final
        python plotting/buildings/sleeping_plot_bo.py
        python scripts/buildings/sleeping_audit.py
        python scripts/buildings/sleeping_export_summary.py
        echo "Finalizer complete: $(date)"
        exit 0
    fi
    if grep -q 'DONE building=29 sensors=3' data/buildings/sleeping_bo/run.log; then
        # Allow the main driver time to finish its own optional plotting pass.
        sleep 600
        if ! grep -q 'Sleeping symmetry BO completed' data/buildings/sleeping_bo/run.log; then
            echo "Main driver did not finish plotting; finalizing separately: $(date)"
            python scripts/buildings/sleeping_compare_grid.py --phase final
            python plotting/buildings/sleeping_plot_bo.py
            python scripts/buildings/sleeping_audit.py
            python scripts/buildings/sleeping_export_summary.py
            exit 0
        fi
    fi
    sleep 60
done
