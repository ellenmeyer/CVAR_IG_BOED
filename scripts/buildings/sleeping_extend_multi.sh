#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p data/buildings/sleeping_bo/extended
exec >> data/buildings/sleeping_bo/extended_run.log 2>&1

# Keep the original 30-evaluation results intact. Reuse the three completed
# 100-evaluation pilots, then seed the remaining runs from their saved paths.
copy_if_missing() {
    local source="$1" target="data/buildings/sleeping_bo/extended/${1##*/}"
    if [[ ! -e "$target" ]]; then
        cp "$source" "$target"
    fi
}
for source in data/buildings/sleeping_bo/pilot/building=29_sensors=2_alpha=0.5_*.npz \
              data/buildings/sleeping_bo/pilot/building=19_sensors=3_alpha=0.9_*.npz \
              data/buildings/sleeping_bo/pilot/building=27_sensors=3_alpha=0.9_*.npz \
              data/buildings/sleeping_bo/final/building=*_sensors=2_alpha=*.npz \
              data/buildings/sleeping_bo/final/building=*_sensors=3_alpha=*.npz; do
    copy_if_missing "$source"
done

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

BUILDINGS=(0 1 2 3 4 5 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29)

echo "Multi-sensor extension started: $(date)"
for sensors in 2 3; do
    for building in "${BUILDINGS[@]}"; do
        symmetry_flags "$building"
        options=(--b "$building" --sensors "$sensors" --noise 1e-4
                 --samples 10000 --seed 6 --n-calls 100
                 --n-initial-points 8 --n-candidates 5000 --kappa 2
                 --phase extended)
        echo "$(date) START building=$building sensors=$sensors"
        if [[ "$building" == 22 || "$building" == 28 ]]; then
            python -u scripts/buildings/sleeping_symmetry_bo.py "${options[@]}"
        else
            python -u scripts/buildings/sleeping_symmetry_bo.py "${options[@]}" "${FLAGS[@]}"
        fi
        echo "$(date) DONE building=$building sensors=$sensors"
    done
done
echo "Multi-sensor extension completed: $(date)"
