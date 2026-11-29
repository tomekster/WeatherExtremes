# Paired POOL comparison of exceedance-count trends

Question: the 95% whiskers in `fig_vienna_trends_p90` overlap, so how can we make precise claims about how
the trend β changes with the pooling window POOL?

Every configuration is computed from the same 83 years (ERA5 1940–2022), so a hot summer raises the counts of
all POOLs together. The trend of the yearly difference series N_y(POOL) − N_y(POOL 1) cancels that shared noise.
Its 95% interval is the paired CI of Δβ = β(POOL) − β(POOL 1). The reference is POOL 1 (`POOL_BASE` in
`pool_paired.py`).

All t-intervals (β and Δβ) are widened for lag-1 autocorrelation r1 of the residuals, using
n_eff = n (1 − r1) / (1 + r1) (Santer et al. 2000). This matters for the variants without the in-base bootstrap:
there the difference series has a step at the reference period (the Zhang et al. 2005 jump, which is strongest for
POOL 1), so r1 of the difference reaches 0.5 and the plain t-interval is too narrow. With the in-base bootstrap r1 ≈ 0.
A joint moving-block bootstrap (5-year blocks) gives intervals 0.75–1.15 times as wide as the adjusted ones.

## Data
Exported from legion (`~/phd/WeatherExtremes2/data/preprocessed/rechunked/t2max_rechunked.zarr`, loaded as in
`~/claude_exp/vienna_trends.py`) into `~/phd/WeatherExtremes/pool_paired/` on the Mac:
- `vienna_tmax.npz`: Vienna grid point 48.25°N 16.25°E, (83, 365) °C, no-leap.
- `europe_tmax_2deg.npz`: 36–70°N, 10°W–40°E every 2°, (83, 365, 18, 26) °C. Land = ERA5 land-sea mask > 0.5
  (WeatherBench2 static field), 258 points.

The Vienna counts reproduce `figures/vienna_trends_p90.csv` to 3e-15.

## Results
- `results/vienna_pool_paired_p90.csv`, `_p99.csv`: per REF × variant × POOL: β and its half-width, β block-bootstrap
  interval, Δβ vs POOL 1 with paired half-width (`dbeta_half`, autocorrelation-adjusted; `dbeta_half_iid`, plain t),
  block-bootstrap interval, r1 of the difference residuals, correlation with POOL 1, mean count.
- `results/europe_paired_p90.npz`: `res[lat, lon, ref, variant, pool, key]` with `keys` as in the CSV; REFs
  1961–1990 and 1991–2020.
- Block bootstrap: joint moving-block residual bootstrap, 5-year blocks, same blocks for all POOLs (4000 reps for Vienna,
  2000 per European point).
- Map stippling: paired CI excludes 0 after Benjamini–Hochberg FDR at 10% over land points (Wilks 2016).
- The European in-base bootstrap uses `fast_in_base_bootstrap.py` (numba). On the float32 ERA5 data its yearly counts
  differ from the repo's `compute_in_base_exceedance_rates` by at most 0.035 days, from float rounding at ties.

## Scripts (paths at the top point at the cloud scratch folder; edit them to rerun elsewhere)
- `pool_paired.py`: yearly counts (as `ExceedancesCalculator.compute_exceedances`), OLS with the autocorrelation
  adjustment, joint block bootstrap, paired table.
- `vienna_paired.py`: Vienna tables for P90 and P99.
- `europe_compute.py`: European grid.
- `plot_pool_paired.py`: all figures.
- `paired_mc.py`: synthetic Monte Carlo check that the paired interval is calibrated (coverage 97–99%).

## Five more cities
One large city per continent besides Vienna, at the nearest ERA5 land cell (land-sea mask > 0.5). Each is loaded
exactly like Vienna (`lat_lon_to_grid_index` + `sel`, °C, no-leap, 1940–2022) into `cities_tmax.npz`, shape (5, 83, 365).

| City | ERA5 cell | Index (lat, lon) | Land fraction |
|---|---|---|---|
| New York | 40.75°N 74.00°W | (523, 424) | 0.71 |
| São Paulo | 23.50°S 46.75°W | (266, 533) | 0.98 |
| Lagos | 6.50°N 3.50°E | (386, 734) | 0.53 |
| Delhi | 28.50°N 77.25°E | (474, 1029) | 0.99 |
| Sydney | 33.75°S 151.00°E | (225, 1324) | 0.96 |

Sydney's nearest cell (151.25°E) is mostly sea (land fraction 0.46), so the next cell west is used.

The computation is the same as for Vienna (the repo's in-base bootstrap, 4000 block-bootstrap replicates). Run on the
Vienna series, `cities_paired.py` reproduces `vienna_pool_paired_p90.csv` exactly.
- `figures/cities/fig_<city>_pool_paired_p90|p99`: same layout as the Vienna figures.
- `figures/cities/fig_cities_pool_paired_summary`: Δβ(POOL 31 − POOL 1) with its paired CI in all six cities.
- `results/cities/<city>_pool_paired_p90|p99.csv`: same columns as the Vienna CSVs.

Findings (six cities, 288 contrasts per percentile):
- With the in-base bootstrap, every significant Δβ (88 at P90, 144 at P99) has the opposite sign to β: a larger POOL
  pulls the trend towards zero.
- P99: 283 of 288 contrasts are significant. With both corrections, POOL 31 gives a trend 27–71% smaller in magnitude
  than POOL 1 (Delhi ~30%, the others 46–71%).
- P90, both corrections: POOL 31 is 9–28% smaller for REF 1981–2010 and 1991–2020 (significant in all cities but
  Delhi). For REF 1961–1990 and 1971–2000 it is significant only in São Paulo and Lagos (5–6%), plus New York for
  1971–2000 (13%).
- P90 without the in-base bootstrap, REF 1991–2020: Δβ is positive in Vienna, New York and Sydney (POOL 31 with raw
  thresholds: +26%, +76% and +81% of β), from the in-base jump. São Paulo and Lagos do not show it.
- The paired interval is 5–17 times narrower than the independent one at P90 (median ratio 0.06–0.20 per city) and
  2–4 times narrower at P99 (0.24–0.60).
- Delhi's ERA5 series cools: mean Tmax is 32.3 °C in the 1940s and about 31 °C afterwards, and Tmax from January to May
  falls by about 0.25 °C per decade. Its exceedance trends are therefore negative (β ≈ −7 days per decade at P90), and Δβ > 0
  still means "towards zero". The 1940s step may partly be an artefact of sparse early observations in ERA5; this
  was not checked.

Scripts: `cities_paired.py` (tables), `plot_cities.py` (city and summary figures). `plot_pool_paired.py` now has
`fig_city`, of which `fig_vienna` is a call; the Vienna figures are unchanged pixel for pixel.

## One baseline per percentile (ETCCDI-style)
`figures/baseline_per_percentile/fig_<city>_baseline_per_percentile_p90_p95_p99`, tables
`results/baseline_per_percentile/<city>_baseline_per_percentile.csv`, script `baseline_per_percentile.py`.

Above, each point is compared with POOL 1 *at its own* REF and variant. Here, within each percentile, every
configuration (all REFs, POOLs and variants, POOL 1 included) is compared with one fixed baseline at that percentile:

**REF 1961–1990, POOL 5, in-base bootstrap, no seasonal-mean removal** (the star in each row).

Why this baseline: at P90 it is the definition of the ETCCDI/CLIMDEX warm-day index TX90p (Zhang et al. 2005;
Zhang et al. 2011, WIREs Clim. Change 2, 851; the `climdex.pcic` implementation): daily Tmax above the calendar-day
90th percentile of a 5-day window centred on that day, from base period 1961–1990, with the in-base bootstrap to keep
the base period consistent with the years outside it. Most published warm-extreme trends (HadEX, GHCNDEX, IPCC AR6
Ch. 11) use it. P95 and P99 use the same settings with only the percentile changed, so each point reads as "how far
this choice moves the trend from the standard index at the same percentile".

Percentiles are never compared with each other, so counts stay in exceedance days and Δβ is in exceedance days per
decade. Δβ is the trend of N_y(config) − N_y(baseline) with the same AR(1)-adjusted 95% interval as before. Median
correlation with the baseline is 0.97–0.99 at P90, 0.95–0.98 at P95 and 0.84–0.98 at P99. All rows of a figure share
one y scale.

Absolute values: each row's title gives its baseline's mean count (days per year) and its trend β ± 95% half-width.
The right-hand axis of each row is the same scale shifted by that baseline β, so any point's height also reads as
its absolute trend β = Δβ + β(baseline). Where it falls inside the plotted range, a dotted line marks β = 0: points on the
far side of it trend in the opposite direction to the baseline.

(An earlier version used a single P90 baseline for all percentiles with counts normalised by 365 (1 − p). It was
dropped as too indirect; it is superseded by this section.)

## Where the absolute trend changes sign
`figures/sign_change/fig_{east_java,sw_bangladesh}_baseline_per_percentile_p90_p95_p99`, tables
`results/sign_change/`, scripts `select_candidates.py`, `cand_screen.py`, `cand_figs.py`.

Search: the existing global 0.25° runs on legion (analysis 1961–2020; REF 1961–90 and 1991–2020, bootstrap on/off,
two seasonal cycles, POOL 1/5/15/31) were screened for land cells (|lat| ≤ 70°) whose trend has both signs across
settings at one percentile (9 % of land at P90, 6 % at P95, 20 % at P99). The 40 cells with the most balanced split
(one per 2° box) and the six cities were rerun with the full 1940–2022, 64-configuration analysis (`cand_screen.csv`:
counts of positive / negative and of significantly positive / negative trends per cell and percentile).

Result: the sign changes are real at the 1940–2022 setup too, and they come from the **reference period**, not from
POOL, seasonal-mean removal or the bootstrap.
- East Java (7.25°S 112.00°E), P99: all 16 REF 1961–1990 configurations are significantly positive (+2.0 to +3.6
  days per decade); 6 REF 1991–2020 configurations are significantly negative (−2.3 to −3.1).
- SW Bangladesh (23.50°N 89.00°E), P99: 3 significantly positive (REF 1961–1990, about +1.1) and 26 significantly
  negative (REF 1981–2010 and 1991–2020, down to −3.6).
Likely cause (inferred, not tested): at both cells the day-to-day Tmax variability in ERA5 is much larger in
1940–1969 than later (the 99th percentile of daily anomalies drops from 6–8 °C to about 4 °C in Bangladesh), while
the mean warms only weakly. The yearly counts are then not linear in time, and which REF sets the threshold decides
whether the many early extremes or the late warming dominate the fitted slope. The early ERA5 years in these regions
rest on few observations, so this is probably partly a data artefact.
