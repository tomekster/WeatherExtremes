#!/bin/bash
# Paper Figure 3 (OLS trends; pass --trend ts for Theil-Sen): each one-change variant minus the base run (REF 1961-1990, P90, POOL 5, no seasonal removal).
# Top row (REF, PERC: -50..+10) and bottom row (POOL, seasonal mean: own symmetric scale) have separate colour bars.
# Letters only; caption lives in sections/04_results.tex. One shared colour scale (-50..+10, white at 0: covers the full range of differences, -46.3..+7.3).
cd ~/claude_exp/gpu_trends
TMPDIR=~/claude_exp/tmp venv/bin/python plot_panels_diff_paper.py figs_ts/ts_panels_one_change_diff_paper \
  variants/r6190_boot_noseas_p5q90_mk.zarr:none:5:0.90 \
  "REF 1991-2020=variants/p_ref9120.zarr:none:5:0.90" \
  "PERC 0.99=variants/p_perc99.zarr:none:5:0.99" \
  "POOL 31 d=variants/p_pool31.zarr:none:31:0.90" \
  "seasonal mean removed=variants/p_doymean.zarr:doymean:5:0.90" --vmin -50 --vmax 10 --split-rows "$@"
