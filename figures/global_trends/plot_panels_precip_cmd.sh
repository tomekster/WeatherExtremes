#!/bin/bash
# Precipitation version of Fig. 2 (stores from run_panels_precip.sh): panel a (baseline map) and panels b-e (variant minus
# baseline). Grey: baseline P90 below 1 mm/day on more than half of the calendar days (same mask in all panels).
# Colour scales are symmetric; arrows mark the few clipped cells.
set -e
cd ~/claude_exp/gpu_trends_precip
export TMPDIR=~/claude_exp/tmp
PY=~/claude_exp/gpu_trends/venv/bin/python
mkdir -p figs
$PY plot_ts_map_mk.py variants/base.zarr figs/precip_map_p90_pool5_ref6190_noseas_ols \
  --label "Wet extremes (precipitation" --dry-max 0.5 --vmin -6 --vmax 6 --ticks=-6,-4,-2,0,2,4,6
$PY plot_panels_diff_paper.py figs/precip_panels_one_change_diff_paper \
  variants/base.zarr:none:5:0.90 \
  "REF 1991-2020=variants/p_ref9120.zarr:none:5:0.90" \
  "PERC 0.99=variants/p_perc99.zarr:none:5:0.99" \
  "POOL 31 d=variants/p_pool31.zarr:none:31:0.90" \
  "seasonal mean removed=variants/p_doymean.zarr:doymean:5:0.90" \
  --dry-max 0.5 --split-rows --vmin -5 --vmax 5 --vmin2 -1 --vmax2 1 "$@"
