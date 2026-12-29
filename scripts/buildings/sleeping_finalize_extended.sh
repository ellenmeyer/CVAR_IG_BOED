#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
exec >> data/buildings/sleeping_bo/extended_finalizer.log 2>&1

echo "Extended finalizer waiting: $(date)"
while ! grep -q 'Multi-sensor extension completed' data/buildings/sleeping_bo/extended_run.log; do
    sleep 60
done
echo "Extended batch completed: $(date)"
python scripts/buildings/sleeping_extended_summary.py
MPLCONFIGDIR=/private/tmp/sleeping_mpl XDG_CACHE_HOME=/private/tmp/sleeping_cache \
    python plotting/buildings/sleeping_plot_extended.py
echo "Extended finalizer complete: $(date)"
