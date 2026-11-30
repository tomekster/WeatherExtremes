#!/bin/bash
# Four one-change-at-a-time variants of the base config (REF 1961-1990, PERC 0.90, POOL 5, no seasonal removal,
# Zhang bootstrap on, trend years 1961-2020), each with the Mann-Kendall / Hamed-Rao test (--mk).
set -e
cd ~/claude_exp/gpu_trends
export TMPDIR=~/claude_exp/tmp
Z=/home/tsternal/phd/WeatherExtremes2/data/preprocessed/rechunked/t2max_rechunked.zarr
COMMON="--rows 4 --batch 256 --mk"
for spec in "p_ref9120:--seas none --ref 1991,2020 --pools 5 --percs 0.90" \
            "p_perc99:--seas none --ref 1961,1990 --pools 5 --percs 0.99" \
            "p_pool31:--seas none --ref 1961,1990 --pools 31 --percs 0.90" \
            "p_doymean:--seas doymean --ref 1961,1990 --pools 5 --percs 0.90"; do
  name=${spec%%:*}; opts=${spec#*:}
  echo "=== $name ($opts) start $(date -Is)"; t0=$(date +%s)
  venv/bin/python run_global.py $Z variants/$name.zarr $opts $COMMON
  echo "=== $name done in $(( $(date +%s) - t0 )) s"
done
echo "=== all done $(date -Is)"
