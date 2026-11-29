#!/bin/bash
# 4-panel figure: one setting changed at a time from the base (REF 1961-1990, P90, POOL 5, no seasonal removal,
# Zhang bootstrap, trend years 1961-2020). Stores written by run_panels_mk.sh.
cd ~/claude_exp/gpu_trends
TMPDIR=~/claude_exp/tmp venv/bin/python plot_panels_mk.py figs_ts/ts_panels_one_change_mk \
  "REF 1991–2020=variants/p_ref9120.zarr:none:5:0.90" \
  "PERC 0.99=variants/p_perc99.zarr:none:5:0.99" \
  "POOL 31 d=variants/p_pool31.zarr:none:31:0.90" \
  "seasonal mean removed (per-DOY)=variants/p_doymean.zarr:doymean:5:0.90"
