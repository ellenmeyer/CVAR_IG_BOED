#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p data/buildings/sleeping_bo
exec >> data/buildings/sleeping_bo/run.log 2>&1

echo "Sleeping symmetry BO started: $(date)"

symmetry_flags() {
    local building="$1"
    FLAGS=()
    case "$building" in
        8) FLAGS+=(--Xsm) ;;
        23|27|29) FLAGS+=(--Ysm) ;;
        17|18|19|24|25|26) FLAGS+=(--Xsm --Ysm) ;;
        13|14|15|16) FLAGS+=(--Dsm) ;;
        0|1|2|3|4|5|9|10|11|12|20|21) FLAGS+=(--Xsm --Ysm --Dsm) ;;
        22|28) ;;
        *) echo "Unsupported building $building" >&2; return 1 ;;
    esac
}

run_case() {
    local building="$1" sensors="$2" calls="$3" alpha="${4:-}"
    symmetry_flags "$building"
    local options=(--b "$building" --sensors "$sensors" --noise 1e-4
                   --samples 10000 --seed 6 --n-calls "$calls"
                   --n-initial-points 8 --n-candidates 5000 --kappa 2.0
                   --phase final)
    if [[ -n "$alpha" ]]; then
        options+=(--alphas "$alpha")
    fi
    echo "$(date) START building=$building sensors=$sensors calls=$calls alpha=${alpha:-all}"
    if [[ "$building" == 22 || "$building" == 28 ]]; then
        python -u scripts/buildings/sleeping_symmetry_bo.py "${options[@]}"
    else
        python -u scripts/buildings/sleeping_symmetry_bo.py "${options[@]}" "${FLAGS[@]}"
    fi
    echo "$(date) DONE building=$building sensors=$sensors calls=$calls alpha=${alpha:-all}"
}

# Buildings 6 and 7 have no saved surrogate model.
BUILDINGS=(0 1 2 3 4 5 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29)

for building in "${BUILDINGS[@]}"; do
    run_case "$building" 1 40
done

python scripts/buildings/sleeping_compare_grid.py --phase final
while read -r building alpha; do
    [[ -z "$building" ]] && continue
    run_case "$building" 1 80 "$alpha"
done < data/buildings/sleeping_bo/final_refine_cases.txt
python scripts/buildings/sleeping_compare_grid.py --phase final

for sensors in 2 3; do
    for building in "${BUILDINGS[@]}"; do
        run_case "$building" "$sensors" 30
    done
done

python plotting/buildings/sleeping_plot_bo.py
echo "Sleeping symmetry BO completed: $(date)"
