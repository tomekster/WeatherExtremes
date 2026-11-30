"""ERA5 Vienna: linear trends of yearly exceedance counts for many method configurations, in one plot.
Run from ~/phd/WeatherExtremes2 (read-only use of its src/ and data/); outputs go to ~/claude_exp/vienna_trends/.
Configurations: REF (5 x 30 yr) x POOL {1,5,15,31} x seasonal-mean removal {off,on} x in-base bootstrap {off,on},
each fitted with OLS and Theil-Sen. AGG=1 d (daily max T), analysis period = all full years 1940-2022.
Usage: python vienna_trends.py [PERC]   (default 0.90)
"""
import csv
import os
import sys
sys.path.insert(0, ".")

import cftime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

from scripts.load_vienna_data import open_t2max_celsius, VIENNA
from src.utils.utils import lat_lon_to_grid_index
from src.synthetic_vienna.exceedances import ExceedancesCalculator

PERC = float(sys.argv[1]) if len(sys.argv) > 1 else 0.90
OUT = os.path.expanduser("~/claude_exp/vienna_trends/")
D = cftime.DatetimeNoLeap
FIRST, LAST = 1940, 2022
REFS = [(1961, 1990), (1971, 2000), (1981, 2010), (1991, 2020)]
POOLS = [1, 5, 15, 31]
VARIANTS = [(False, False), (True, False), (False, True), (True, True)]  # (seasonal-mean removal, in-base bootstrap)
VAR_LABEL = {(False, False): "raw thresholds", (True, False): "seasonal mean removed",
             (False, True): "in-base bootstrap", (True, True): "seasonal mean removed + bootstrap"}
VAR_COL = {(False, False): "#7f7f7f", (True, False): "#1f77b4", (False, True): "#ff7f0e", (True, True): "#2ca02c"}


def load():
    ds = open_t2max_celsius()
    i, j = lat_lon_to_grid_index(VIENNA.lat, VIENNA.lon)
    s = ds.sel(latitude=i, longitude=j).convert_calendar("noleap")
    return s.sel(time=slice(f"{FIRST}-01-01", f"{LAST}-12-31")).load()


def fits(counts, years):
    ols = stats.linregress(years, counts)
    tcrit = stats.t.ppf(0.975, len(years) - 2)
    ts, _, lo, hi = stats.theilslopes(counts, years, alpha=0.95)
    return dict(ols=10 * ols.slope, ols_lo=10 * (ols.slope - tcrit * ols.stderr), ols_hi=10 * (ols.slope + tcrit * ols.stderr),
                ts=10 * ts, ts_lo=10 * lo, ts_hi=10 * hi, mean_count=counts.mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load()
    years = np.arange(FIRST, LAST + 1)
    ec = ExceedancesCalculator()
    rows = []
    for r0, r1 in REFS:
        for pool in POOLS:
            for ds_, zb in VARIANTS:
                ex = ec.compute_exceedances(data=data, percentile=PERC, boosting_window=pool, aggregation_window=1,
                                            agg_method="mean", reference_window=(D(r0, 1, 1), D(r1, 12, 31)),
                                            analysis_window=(D(FIRST, 1, 1), D(LAST, 12, 31)),
                                            subtract_seasonal_cycle=ds_, in_base_bootstrap=zb)
                rows.append(dict(ref=f"{r0}-{r1}", pool=pool, deseason=ds_, bootstrap=zb, **fits(ex.sum(axis=1), years)))
                print(rows[-1]["ref"], pool, ds_, zb, f"OLS {rows[-1]['ols']:.2f}  TS {rows[-1]['ts']:.2f}", flush=True)
    tag = f"p{int(round(PERC * 100))}"
    with open(OUT + f"vienna_trends_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    plot(rows, tag)


def plot(rows, tag):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    slot, gap_pool, gap_ref = 1.0, 1.2, 2.0
    x, xt, xtl, ref_centres = 0.0, [], [], []
    for r0, r1 in REFS:
        ref = f"{r0}-{r1}"; start = x
        for pool in POOLS:
            p0 = x
            for v in VARIANTS:
                r = next(q for q in rows if q["ref"] == ref and q["pool"] == pool and (q["deseason"], q["bootstrap"]) == v)
                c = VAR_COL[v]
                ax.errorbar(x - 0.18, r["ols"], yerr=[[r["ols"] - r["ols_lo"]], [r["ols_hi"] - r["ols"]]], fmt="o", ms=4,
                            color=c, elinewidth=0.8, capsize=0)
                ax.errorbar(x + 0.18, r["ts"], yerr=[[r["ts"] - r["ts_lo"]], [r["ts_hi"] - r["ts"]]], fmt="^", ms=4,
                            color=c, mfc="white", elinewidth=0.8, capsize=0, ls="none")
                x += slot
            xt.append((p0 + x - slot) / 2); xtl.append(str(pool))
            x += gap_pool - slot + slot * 0.2
        ref_centres.append(((start + x - gap_pool) / 2, ref))
        ax.axvline(x - gap_pool / 2 + gap_ref / 2 - 0.4, color="0.85", lw=0.8)
        x += gap_ref
    ax.set_xticks(xt); ax.set_xticklabels(xtl, fontsize=8)
    ax.set_xlabel("Pooling window POOL (days)")
    for xc, ref in ref_centres:
        ax.text(xc, 1.01, f"Reference period {ref.replace('-', '–')}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("β (exceedance days per decade)")
    ax.set_xlim(-1, x - gap_ref + 0.2)
    h = [Line2D([], [], color=VAR_COL[v], lw=6, alpha=0.8, label=VAR_LABEL[v]) for v in VARIANTS]
    h += [Line2D([], [], color="k", marker="o", ls="none", label="OLS (95% CI)"),
          Line2D([], [], color="k", marker="^", mfc="white", ls="none", label="Theil–Sen (95% CI)")]
    ax.legend(handles=h, fontsize=7.5, ncol=3, loc="upper right", frameon=False)
    ax.set_title(f"Trend of the annual number of days with daily maximum temperature above the {tag[1:]}th percentile, "
                 f"Vienna (ERA5, {FIRST}–{LAST})", fontsize=10, pad=18)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT + f"fig_vienna_trends_{tag}.{ext}", dpi=300)


if __name__ == "__main__":
    main()
