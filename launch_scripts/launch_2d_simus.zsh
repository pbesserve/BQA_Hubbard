#!/bin/zsh

for Nsites in 2 3 4 5 6 7; do
    for U in 0.1 5 10; do
        python -u ../python/scripts/run_2d_simu.py $Nsites $U 0 &> ../data/log_2d_hubbard_U${U}_${Nsites}_sites.txt &;
    done
done