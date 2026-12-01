#!/bin/bash
# Precipitation version of Fig. 2: the same five configurations as run_noseas_p5q90_mk.sh + run_panels_mk.sh
# (base: REF 1961-1990, PERC 0.90, POOL 5, no seasonal removal, Zhang bootstrap, trend years 1961-2020).
# precip is the daily mean in m/h; it is scaled to mm/day on reading (no scaled copy on disk). Percentiles use all
# days; a day counts as an exceedance only if it is also a wet day (>= 1 mm). 'base_nocut' is the base without that
# condition, only for comparison.
set -e
cd ~/claude_exp/gpu_trends_precip
export TMPDIR=~/claude_exp/tmp
PY=~/claude_exp/gpu_trends/venv/bin/python
Z=/home/tsternal/phd/WeatherExtremes2/data/preprocessed/rechunked/precip_rechunked.zarr
COMMON="--var precip --scale 24000 --offset 0 --rows 4 --batch 256 --mk"
mkdir -p variants
for spec in "base:--seas none --ref 1961,1990 --pools 5 --percs 0.90 --min-value 1" \
            "p_ref9120:--seas none --ref 1991,2020 --pools 5 --percs 0.90 --min-value 1" \
            "p_perc99:--seas none --ref 1961,1990 --pools 5 --percs 0.99 --min-value 1" \
            "p_pool31:--seas none --ref 1961,1990 --pools 31 --percs 0.90 --min-value 1" \
            "p_doymean:--seas doymean --ref 1961,1990 --pools 5 --percs 0.90 --min-value 1" \
            "base_nocut:--seas none --ref 1961,1990 --pools 5 --percs 0.90"; do
  name=${spec%%:*}; opts=${spec#*:}
  echo "=== $name ($opts) start $(date -Is)"; t0=$(date +%s)
  $PY run_global.py $Z variants/$name.zarr $opts $COMMON
  echo "=== $name done in $(( $(date +%s) - t0 )) s"
done
echo "=== all done $(date -Is)"
