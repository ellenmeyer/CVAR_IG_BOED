#!/bin/bash

for b in {0..29}
do
    echo "Running building $b..."
    mpirun -n 14 python scripts/buildings/buildings.py --b "$b" --noise 1e-4 --seed 6
done

echo "All buildings completed."