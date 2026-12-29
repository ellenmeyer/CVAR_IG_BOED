#!/bin/bash

echo "Running buildings with X sym"
for b in 8
do
    echo "Running building $b..."
    mpirun -n 14 python scripts/buildings/buildings_post_var.py --b "$b" --noise 1e-4 --seed 6 --Xsm
done

echo "Running buildings with Y sym"
for b in 23 27 29
do
    echo "Running building $b..."
    mpirun -n 14 python scripts/buildings/buildings_post_var.py --b "$b" --noise 1e-4 --seed 6 --Ysm
done

echo "Running buildings with X and Y sym"
for b in 17 18 19 24 25 26 
do
    echo "Running building $b..."
    mpirun -n 14 python scripts/buildings/buildings_post_var.py --b "$b" --noise 1e-4 --seed 6 --Xsm --Ysm
done

echo "Running buildings with D sym"
for b in 13 14 15 16 
do
    echo "Running building $b..."
    mpirun -n 14 python scripts/buildings/buildings_post_var.py --b "$b" --noise 1e-4 --seed 6 --Dsm
done

echo "Running buildings with X,Y, and D sym"
for b in 0 1 2 3 4 5 9 10 11 12 20 21
do
    echo "Running building $b..."
    mpirun -n 14 python scripts/buildings/buildings_post_var.py --b "$b" --noise 1e-4 --seed 6 --Xsm --Ysm --Dsm
done

echo "All buildings completed."