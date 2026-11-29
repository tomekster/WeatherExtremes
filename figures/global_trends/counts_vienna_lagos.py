"""Yearly exceedance counts at Vienna and Lagos for three configurations (baseline, later REF, higher percentile),
with OLS and Theil-Sen trend lines, and diagnostics of how the flatter slopes arise.
Counts use the same code path as run_global.py (gpu_trends: thresholds, in-base bootstrap rates, no seasonal-cycle
removal) and are checked against the stored Theil-Sen slopes and against the original ExceedancesCalculator.
Usage: python counts_vienna_lagos.py ZARR WE2_REPO OUTBASE"""
import sys, numpy as np, torch, xarray as xr, statsmodels.api as sm, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, sys.argv[2])
from src.synthetic_vienna.exceedances import ExceedancesCalculator
import gpu_trends as G

zarr, out = sys.argv[1], sys.argv[3]
YEARS = np.arange(1961, 2021)
SITES = {"Vienna": (48.21, 16.37), "Lagos": (6.45, 3.39)}
# name: (REF start index in YEARS, PERC, POOL, colour, stored run for the slope check)
CONFIGS = {"baseline (REF 1961–1990, P90)": (0, 0.90, 5, "#1f77b4", "variants/r6190_boot_noseas_p5q90_mk.zarr"),
           "later REF (1991–2020, P90)": (30, 0.90, 5, "#d62728", "variants/p_ref9120.zarr"),
           "higher percentile (REF 1961–1990, P99)": (0, 0.99, 5, "#2ca02c", "variants/p_perc99.zarr")}
src = xr.open_zarr(zarr)["daily_max_2m_temperature"]


def counts_gpu(x, ref_start, perc, pool):
    """Yearly counts (60,) exactly as compute_point_batch builds them (seasonal cycle not removed, bootstrap on)."""
    t = torch.tensor(x[None], dtype=torch.float64, device="cuda")
    rs = slice(ref_start, ref_start + 30)
    ref = t[:, rs]
    thr = G.thresholds(ref, pool, [perc])[0]
    ex = (t >= thr[:, None, :]).double()
    ex[:, rs] = G.in_base_rates(ref, t[:, rs], pool, [perc])[0]
    return ex.sum(-1)[0].cpu().numpy()


def counts_orig(x, ref_start, perc, pool):
    calc = ExceedancesCalculator(); rs = slice(ref_start, ref_start + 30)
    ex = (x >= calc.compute_thresholds(x[rs], pool, perc)).astype(float)
    ex[rs] = calc.compute_in_base_exceedance_rates(x[rs], x[rs], np.arange(30), pool, perc)
    return ex.sum(1)


rows, check = [], []
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), sharex=True)
for ax, (site, (la, lo)) in zip(axs, SITES.items()):
    i, j = int(round((la + 90) * 4)), int(round((lo + 180) * 4))
    clat, clon = -90 + 0.25 * i, -180 + 0.25 * j
    da = src.isel(latitude=i, longitude=j).sel(time=slice("1961-01-01", "2020-12-31")).convert_calendar("noleap").load()
    x = (da.values - 273.15).astype(np.float64).reshape(60, 365)
    for name, (r0, perc, pool, col, store) in CONFIGS.items():
        c = counts_gpu(x, r0, perc, pool)
        co = counts_orig(x, r0, perc, pool)
        ols = stats.linregress(YEARS, c); ts = stats.theilslopes(c, YEARS)
        stored = 10 * float(xr.open_zarr(store).ts.isel(latitude=i, longitude=j).sel(seas="none", pool=pool, perc=perc).values)
        check.append((site, name, float(np.abs(c - co).max()), abs(10 * ts[0] - stored)))
        # diagnostics
        tc = YEARS - YEARS.mean()
        q = sm.OLS(c, sm.add_constant(np.column_stack([tc, tc ** 2]))).fit()
        early, late = slice(0, 30), slice(30, 60)
        s_e = 10 * stats.theilslopes(c[early], YEARS[early])[0]; s_l = 10 * stats.theilslopes(c[late], YEARS[late])[0]
        rows.append(dict(site=site, cfg=name, cell=f"{clat:.2f}N {clon:.2f}E", m_early=c[early].mean(), m_late=c[late].mean(),
                         ols=10 * ols.slope, ts=10 * ts[0], quad=100 * q.params[2], quad_p=q.pvalues[2], ts_early=s_e, ts_late=s_l))
        # plot: points + thin line, OLS dashed, Theil-Sen solid, in-base (REF) years marked by hollow markers
        inb = np.zeros(60, bool); inb[r0:r0 + 30] = True
        ax.plot(YEARS, c, color=col, lw=0.7, alpha=0.6)
        ax.scatter(YEARS[~inb], c[~inb], s=12, color=col, zorder=3)
        ax.scatter(YEARS[inb], c[inb], s=12, facecolors="white", edgecolors=col, linewidths=0.9, zorder=3)
        ax.plot(YEARS, ols.intercept + ols.slope * YEARS, color=col, ls="--", lw=1.2)
        ax.plot(YEARS, ts[1] + ts[0] * YEARS, color=col, ls="-", lw=1.8,
                label=f"{name}: TS {10 * ts[0]:+.1f}, OLS {10 * ols.slope:+.1f} /decade")
    ax.axhline(36.5, color="#999", lw=0.6, ls=":"); ax.axhline(3.65, color="#999", lw=0.6, ls=":")
    ax.axvline(1990.5, color="#bbb", lw=0.8)
    ax.set_title(f"{site} (grid cell {clat:.2f}°N, {clon:.2f}°E)", fontsize=11)
    ax.set_xlabel("year"); ax.set_ylabel("exceedance days per year"); ax.set_xlim(1960, 2021)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
fig.suptitle("Yearly hot-day counts and their trends at two contrasting cells: a later reference period or a higher "
             "percentile flattens the slope", fontsize=12)
fig.text(0.05, 0.015, "ERA5 daily Tmax, POOL 5 d, no seasonal removal, Zhang in-base bootstrap; trends fitted over 1961–2020 "
         "in all cases.\nSolid: Theil–Sen, dashed: OLS. Hollow markers: in-base (REF) years, filled: out-of-base. "
         "Dotted lines: nominal 36.5 (P90) and 3.65 (P99) days/yr.", fontsize=8)
fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.16, wspace=0.12)
for e in ("png", "pdf"):
    fig.savefig(f"{out}.{e}", dpi=200)

print("check: max |count GPU - original| and |TS slope - stored| (/decade):")
for s, n, dc, dts in check:
    print(f"  {s:7s} {n:40s} counts {dc:.1e}  TS slope {dts:.1e}")
print("\nsite    config                                   cell           mean61-90 mean91-20  OLS/dec  TS/dec  quad(per 100y^2) p_quad  TS61-90 TS91-20")
for r in rows:
    print(f"{r['site']:7s} {r['cfg']:40s} {r['cell']:14s} {r['m_early']:9.1f} {r['m_late']:9.1f} {r['ols']:+8.2f} {r['ts']:+7.2f} "
          f"{r['quad']:+14.3f} {r['quad_p']:8.1e} {r['ts_early']:+7.2f} {r['ts_late']:+7.2f}")
