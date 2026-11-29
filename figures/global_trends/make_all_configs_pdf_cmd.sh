#!/bin/bash
# 145-page PDF: legend/contents + OLS and Theil-Sen maps for each of the 144 configurations of the full grid.
cd ~/claude_exp/gpu_trends
TMPDIR=~/claude_exp/tmp venv/bin/python make_all_configs_pdf.py full_grid/trends_all.zarr figs_ts/trends_all_configs.pdf --dpi 110 --q 0.10
