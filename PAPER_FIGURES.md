# Paper figures and tables → scripts

Paper: `Extreme-frequency-trends/` (submodule). Figure numbers follow the current `main` of the paper repo.

Most ERA5 scripts were run on legion from `~/claude_exp/gpu_trends` (see the `cd` in each `*_cmd.sh`), reading
`/home/tsternal/phd/WeatherExtremes2/data/preprocessed/rechunked/t2max_rechunked.zarr` and writing the global trend
stores to `variants/*.zarr` and the per-grid-point fit parameters to `tmax_stats.zarr`. Their outputs (PNG/PDF/zarr/CSV)
sit next to the scripts and are git-ignored; only the code is tracked.

| Paper item | Output file in the paper repo | Script(s) |
|---|---|---|
| Fig. 1 `fig:fig1` (general properties of ERA5 T) | `figures/fig_01.png` | made by a co-author; script not in this repo |
| Fig. 2 `fig:era5_trends` (a: baseline map) | `figures/ts_map_p90_pool5_ref6190_noseas_ols.pdf` | `figures/global_trends/plot_ts_map_mk.py` on `variants/r6190_boot_noseas_p5q90_mk.zarr` (store from `run_global.py` via `run_noseas_p5q90_mk.sh`; the exact plot command was not saved) |
| Fig. 2 (b–e: one-change differences) | `figures/ts_panels_one_change_diff_paper.pdf` | `figures/global_trends/plot_panels_diff_paper.py` via `plot_panels_diff_paper_cmd.sh` (variant stores from `run_panels_mk.sh`; `--split-rows`: b–c on −50…+10, d–e on −8…+2) |
| Fig. 2 (combined a–e) | `figures/combined/fig_baseline_one_change.pdf` | `figures/combined/fig_baseline_one_change.tex` in the paper repo (`cd figures/combined && xelatex fig_baseline_one_change.tex`) |
| Table in Sec. 3.1 (global-mean β, Δβ, r) | in `sections/04_results.tex` | numbers printed by `plot_panels_diff_paper.py` (area mean, corr with base) |
| Fig. 3 `fig:regions_macro` | `figures/regional_sensitivity_macro.pdf` | `figures/global_trends/regional_sensitivity_ar6.py` (second figure in the file) |
| App. A `fig:regions` (61 AR6 regions) | `figures/regional_sensitivity_ar6.pdf` | `figures/global_trends/regional_sensitivity_ar6.py` (first figure) |
| Fig. 4 `fig:vienna_pool_pair` | `figures/fig_vienna_pool_pair_example.pdf` | `pool_paired/scripts/fig4_x1961-2020/make_counts.py vienna_tmax.npz` then `plot_pool_paired.py` (x-axis 1961–2020); older 1940–2022 version: `pool_paired/scripts/vienna_paired.py` + `plot_pool_paired.py` |
| Fig. 5 `fig:synth_theory` | `figures/fig_synth_theory.pdf` | `figures/synthetic_theory/make_fig_synth_theory.py` (helpers in `common.py` next to it; run from the repo root with `PYTHONPATH=figures/synthetic_theory`) |
| App. A per-configuration maps | `figures/global_trends/fig_global_trend_per_config_{00,01,10,11}.png` | `pool_paired/global_minmax/global_minmax.py` (trends, `--deseason`/`--bootstrap`), then `plot_config_grid.py` |
| App. B `tab:app_mc` | in `sections/B_expected_extreme_counts.tex` | `scripts/expected_extreme_counts_mc.py` in the paper repo |
| App. C `tab:app_vienna_like` and the ERA5-vs-theory check | in `sections/C_era5_vienna_like.tex` | `figures/synthetic_theory/validate_fig7_era5.py`, `explain_era5_excess.py` |
| `tab:temperature_models`, `tab:extreme_parameters`, literature-settings table | `.tex` only | written by hand (no data) |

Other scripts in `figures/` and `pool_paired/` produced exploratory or superseded figures (e.g. `regional_sensitivity.py`
with latitude bands, `make_*config_pdfs.py`, the city and Europe POOL-pairing figures, `rho_sigma/`). They are kept
because the paper text quotes some of their numbers. `pool_paired/README.md` describes the POOL-pairing data and scripts;
paths at the top of those scripts point at the machine they ran on and need editing to rerun elsewhere.

## Notes
- Fig. 1 (`fig_01.png`) was made by a co-author; its script is not in this repo.
- `figures/synthetic_theory/common.py` (shared setup and Gaussian expected counts) and `make_fig_synth.py` (simulation
  version of the synthetic figure) were copied from `~/claude_exp` on legion, where they ran with `PYTHONPATH=~/claude_exp`
  from `~/phd/WeatherExtremes2`. `make_fig_synth*.py` write to `~/claude_exp/figs/`.
- `pool_paired/global_minmax/global_minmax.py` and others import `gpu_trends` from `~/claude_exp/gpu_trends`; the copy
  tracked here is `figures/global_trends/gpu_trends.py`.
