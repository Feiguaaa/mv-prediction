#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh 
conda activate grace-test

export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6