#!/bin/bash
# Global run, POOL 5 / PERC 0.90 only, without seasonal-cycle removal (Zhang in-base bootstrap on, REF 1961-1990), then the Theil-Sen map.
set -e
cd ~/claude_exp/gpu_trends
export TMPDIR=~/claude_exp/tmp
Z=/home/tsternal/phd/WeatherExtremes2/data/preprocessed/rechunked/t2max_rechunked.zarr
echo "=== run start $(date -Is)"; t0=$(date +%s)
venv/bin/python run_global.py $Z variants/r6190_boot_noseas_p5q90.zarr --seas none --ref 1961,1990 --pools 5 --percs 0.90 --rows 4 --batch 256
echo "=== run done in $(( $(date +%s) - t0 )) s"
venv/bin/python plot_ts_map.py variants/r6190_boot_noseas_p5q90.zarr figs_ts/ts_map_p90_pool5_ref6190_noseas --seas none --pool 5 --perc 0.90
echo "=== all done $(date -Is)"
