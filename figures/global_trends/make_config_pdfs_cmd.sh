#!/bin/bash
# Both PDFs from the full grid, pages rendered in parallel (spawned workers).
cd ~/claude_exp/gpu_trends
export TMPDIR=~/claude_exp/tmp
venv/bin/python make_config_pdfs.py trends full_grid/trends_all.zarr figs_ts/trends_all_configs.pdf --dpi 110 --workers 12
venv/bin/python make_config_pdfs.py seasdiff full_grid/trends_all.zarr figs_ts/trends_seasdiff_configs.pdf --dpi 110 --workers 12
venv/bin/python make_config_pdfs.py zhangdiff full_grid/trends_all.zarr figs_ts/trends_zhangdiff_configs.pdf --dpi 110 --workers 12
