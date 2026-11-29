#!/bin/bash
# Paper Figure 2 b-e (OLS trends; pass --trend ts for Theil-Sen): each one-change variant minus the base run (REF 1961-1990, P90, POOL 5, no seasonal removal).
# Letters only (relettered b-e in figures/combined/fig_baseline_one_change.tex); caption lives in sections/04_results.tex.
# Two colour scales, white at 0, each covering its full range: top row REF/PERC -50..+10 (data -46.3..+7.3),
# bottom row POOL/seasonal mean -8..+2 (data -8.0..+1.5).
cd ~/claude_exp/gpu_trends
TMPDIR=~/claude_exp/tmp venv/bin/python plot_panels_diff_paper.py figs_ts/ts_panels_one_change_diff_paper \
  variants/r6190_boot_noseas_p5q90_mk.zarr:none:5:0.90 \
  "REF 1991-2020=variants/p_ref9120.zarr:none:5:0.90" \
  "PERC 0.99=variants/p_perc99.zarr:none:5:0.99" \
  "POOL 31 d=variants/p_pool31.zarr:none:31:0.90" \
  "seasonal mean removed=variants/p_doymean.zarr:doymean:5:0.90" --vmin -50 --vmax 10 --split-rows --vmin2 -8 --vmax2 2 "$@"
