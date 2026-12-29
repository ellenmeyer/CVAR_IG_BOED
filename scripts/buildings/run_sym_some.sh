#!/bin/bash

echo "Running buildings with D sym"
for b in 13 14 15 16 
do
    echo "Running building $b..."
    mpirun -n 14 python scripts/buildings/buildings.py --b "$b" --noise 1e-4 --seed 6 --Dsm
done

echo "Running buildings with X,Y, and D sym"
for b in 0 1 2 3 4 5 9 10 11 12 20 21
do
    echo "Running building $b..."
    mpirun -n 14 python scripts/buildings/buildings.py --b "$b" --noise 1e-4 --seed 6 --Xsm --Ysm --Dsm
done

echo "All buildings completed."
