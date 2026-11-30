#!/bin/bash
cd ~/claude_exp/gpu_trends
TMPDIR=~/claude_exp/tmp venv/bin/python counts_vienna_lagos.py /home/tsternal/phd/WeatherExtremes2/data/preprocessed/rechunked/t2max_rechunked.zarr /home/tsternal/phd/WeatherExtremes2 figs_ts/counts_vienna_lagos
