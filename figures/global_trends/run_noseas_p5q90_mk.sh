#!/bin/bash
# Global run, POOL 5 / PERC 0.90, no seasonal-cycle removal, Zhang in-base bootstrap, REF 1961-1990,
# with the Mann-Kendall / Hamed-Rao test and Sen 95% CI (--mk).
set -e
cd ~/claude_exp/gpu_trends
export TMPDIR=~/claude_exp/tmp
Z=/home/tsternal/phd/WeatherExtremes2/data/preprocessed/rechunked/t2max_rechunked.zarr
echo "=== run start $(date -Is)"; t0=$(date +%s)
venv/bin/python run_global.py $Z variants/r6190_boot_noseas_p5q90_mk.zarr --seas none --ref 1961,1990 --pools 5 --percs 0.90 --mk --rows 4 --batch 256
echo "=== run done in $(( $(date +%s) - t0 )) s"
