#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p data/buildings/sleeping_bo/pilot
exec >> data/buildings/sleeping_bo/multi_convergence_pilot.log 2>&1

# Resume copies of the selected 30-evaluation runs; preserve final results.
cp -n data/buildings/sleeping_bo/final/building=29_sensors=2_alpha=0.5_*.npz data/buildings/sleeping_bo/pilot/
cp -n data/buildings/sleeping_bo/final/building=19_sensors=3_alpha=0.9_*.npz data/buildings/sleeping_bo/pilot/
cp -n data/buildings/sleeping_bo/final/building=27_sensors=3_alpha=0.9_*.npz data/buildings/sleeping_bo/pilot/

echo "Multi-sensor convergence pilot started: $(date)"
python -u scripts/buildings/sleeping_symmetry_bo.py --b 29 --sensors 2 --Ysm --alphas 0.5 --noise 1e-4 --samples 10000 --seed 6 --n-calls 100 --n-initial-points 8 --n-candidates 5000 --kappa 2 --phase pilot
python -u scripts/buildings/sleeping_symmetry_bo.py --b 19 --sensors 3 --Xsm --Ysm --alphas 0.9 --noise 1e-4 --samples 10000 --seed 6 --n-calls 100 --n-initial-points 8 --n-candidates 5000 --kappa 2 --phase pilot
python -u scripts/buildings/sleeping_symmetry_bo.py --b 27 --sensors 3 --Ysm --alphas 0.9 --noise 1e-4 --samples 10000 --seed 6 --n-calls 100 --n-initial-points 8 --n-candidates 5000 --kappa 2 --phase pilot
echo "Multi-sensor convergence pilot completed: $(date)"
