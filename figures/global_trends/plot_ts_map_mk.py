"""Global map of the OLS (default) or Theil-Sen (--trend ts) trend of yearly exceedance counts with Mann-Kendall significance (Hamed & Rao 1998
autocorrelation correction) and false-discovery-rate control (Benjamini-Hochberg over all grid cells, q = 0.10
following Wilks 2016). Needs a run_global.py store written with --mk.
Usage: python plot_ts_map_mk.py STORE OUTBASE [--seas none] [--pool 5] [--perc 0.90] [--q 0.10] [--vmin -15] [--vmax 60] [--trend ols|ts]
Writes OUTBASE.png (dpi 200) and OUTBASE.pdf. Grid convention: lat = -90 + 0.25*row, lon = -180 + 0.25*col."""
import argparse, numpy as np, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import cartopy.feature as cfeature

ap = argparse.ArgumentParser(); ap.add_argument("store"); ap.add_argument("outbase")
ap.add_argument("--seas", default="none"); ap.add_argument("--pool", type=int, default=5); ap.add_argument("--perc", type=float, default=0.90)
ap.add_argument("--q", type=float, default=0.10, help="FDR level")
ap.add_argument("--trend", choices=("ols", "ts"), default="ols", help="trend estimator to map; significance is always Mann-Kendall")
ap.add_argument("--vmin", type=float, default=-15); ap.add_argument("--vmax", type=float, default=60)  # same scale on every map
ap.add_argument("--label", default="Hot days (Tmax", help="start of the title")
ap.add_argument("--dry-max", type=float, default=None, help="grey out cells where more than this fraction of DOY thresholds is below the wet-day cut-off (needs a store written with --min-value)")
ap.add_argument("--ticks", default=None, help="comma list of colour-bar ticks (--ticks=-6,-4,...); default: nice_ticks")
a = ap.parse_args()


def nice_ticks(vmin, vmax):
    """Ticks on both sides of 0 (TwoSlopeNorm stretches them differently)."""
    step = 5 if vmax <= 40 else 10
    neg = [t for t in (-1, -2, -5, -10, -20) if t >= vmin][-1:]
    return sorted(set([vmin] + neg + list(np.arange(0, vmax + 1e-9, step))))
SEAS_TEXT = {"harm3": "seasonal cycle removed (3-harmonic fit)", "doymean": "seasonal cycle removed (per-DOY mean)",
             "none": "no seasonal-cycle removal"}
ds = xr.open_zarr(a.store).sel(seas=a.seas, pool=a.pool, perc=a.perc)
ts = 10 * ds[a.trend].values.astype(np.float64)                 # exceedance days/yr per decade (variable name kept for history)
p = ds.mk_p.values.astype(np.float64)                           # Mann-Kendall, Hamed-Rao corrected, two-sided
# Where the Hamed-Rao factor n/n* is <= 0 (strongly negative rank autocorrelations over all lags) the corrected
# variance is invalid; there the uncorrected tie-corrected MK variance var_s / n_ns is used instead.
from scipy.stats import norm
n_ns, var_s, S = (ds[k].values.astype(np.float64) for k in ("mk_n_ns", "mk_var_s", "mk_s"))
fb = ~np.isfinite(p) & (n_ns != 0)
var0 = np.where(fb, var_s / np.where(n_ns != 0, n_ns, 1), np.nan)
z0 = np.where(S > 0, S - 1, np.where(S < 0, S + 1, 0)) / np.sqrt(np.where(var0 > 0, var0, np.nan))
p = np.where(fb & (var0 > 0), 2 * norm.sf(np.abs(z0)), p)
se = 10 * ds.se.values.astype(np.float64)
keep = np.ones(ts.shape, bool) if a.dry_max is None else ds.dry.values <= a.dry_max   # masked cells: grey, no test, in no statistic
p = np.where(keep, p, np.nan); ts = np.where(keep, ts, np.nan); fb = fb & keep
nlat, nlon = ts.shape
lat = -90 + 0.25 * np.arange(nlat); lon = -180 + 0.25 * np.arange(nlon)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
vmin, vmax = a.vmin, a.vmax                                             # fixed scale shared by all maps
w = np.where(keep, w, 0)
area = lambda m: float(np.nansum(w * m) / w.sum())

# Benjamini-Hochberg over all cells with a valid test (NaN p: no valid test, counted as not significant)
ok = np.isfinite(p); ps = np.sort(p[ok]); m = ps.size
below = ps <= a.q * np.arange(1, m + 1) / m
p_star = float(ps[np.nonzero(below)[0].max()]) if below.any() else 0.0
sig = ok & (p <= p_star)
sig_pos, sig_neg = sig & (ts > 0), sig & (ts < 0)
naive = (np.abs(ts) > 2 * se)                                   # the earlier rough criterion, for comparison
wmean = area(ts)

# stippling on a 2-degree grid: dots where most of a box is NOT significant, circles where most is significant negative
k = 8; ny, nx = nlat // k, nlon // k
blk = lambda mm: mm[:ny * k, :nx * k].reshape(ny, k, nx, k).mean((1, 3))
clat = lat[:ny * k].reshape(ny, k).mean(1); clon = lon[:nx * k].reshape(nx, k).mean(1)
NS, N = blk((~sig & keep).astype(float)) > 0.5, blk(sig_neg.astype(float)) > 0.5
LO, LA = np.meshgrid(clon, clat)

fig, ax = plt.subplots(figsize=(13, 6.3))
ax.set_facecolor("0.75")                                        # masked (NaN) cells
im = ax.imshow(ts, origin="lower", extent=[-180.125, 179.875, -90.125, 90.125], cmap="RdBu_r",
               norm=TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax), interpolation="nearest", aspect="equal")
for geom in cfeature.COASTLINE.with_scale("110m").geometries():
    for part in getattr(geom, "geoms", [geom]):
        x, y = part.xy; ax.plot(x, y, color="k", lw=0.5)
ax.scatter(LO[NS], LA[NS], s=1.2, c="k", marker=".", linewidths=0)
ax.scatter(LO[N], LA[N], s=8, facecolors="none", edgecolors="k", marker="o", linewidths=0.5)
ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
ax.set_xticklabels([f"{abs(v)}°{'E' if v > 0 else 'W' if v < 0 else ''}" for v in range(-180, 181, 60)])
ax.set_yticklabels([f"{abs(v)}°{'N' if v > 0 else 'S' if v < 0 else ''}" for v in range(-90, 91, 30)])
lo_, hi_ = np.nanmin(ts), np.nanmax(ts)
ext = "both" if lo_ < vmin and hi_ > vmax else "min" if lo_ < vmin else "max" if hi_ > vmax else "neither"
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.015, extend=ext)
cb.set_ticks([float(t) for t in a.ticks.split(",")] if a.ticks else nice_ticks(vmin, vmax))
if a.ticks: cb.ax.yaxis.set_major_formatter("{x:g}")
cb.set_label("days/yr per decade")
ax.set_title(f"{a.label} > p{100 * a.perc:g}), 1961–2020: global mean {wmean:+.1f} days/yr per decade\n"
             f"Mann–Kendall (FDR {100 * a.q:g}%): significant increase on {100 * area(sig_pos):.0f}% of the area, "
             f"decrease on {100 * area(sig_neg):.2f}%", fontsize=11)
fig.text(0.05, 0.015, f"{'OLS' if a.trend == 'ols' else 'Theil–Sen'} trend of yearly exceedance counts, ERA5. Thresholds: REF 1961–1990, POOL {a.pool} d, "
         f"{SEAS_TEXT[a.seas]}, Zhang bootstrap in-base.\nTest: Mann–Kendall with Hamed–Rao autocorrelation "
         f"correction (uncorrected where it fails, {100 * area(fb):.1f}% of area), Benjamini–Hochberg FDR q = {a.q:g} (p ≤ {p_star:.3f}). Dots: not significant; circle: "
         f"significant decrease.", fontsize=7.5)
fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.09)
for e in ("png", "pdf"):
    fig.savefig(f"{a.outbase}.{e}", dpi=200)
ci_excl = np.isfinite(ds.ts_lo.values) & ((ds.ts_lo.values > 0) | (ds.ts_hi.values < 0))
print(f"mean {wmean:+.3f} /dec; valid tests {ok.mean():.5f} of cells; BH p* {p_star:.4g}; "
      f"FDR-significant: pos {area(sig_pos):.4f}, neg {area(sig_neg):.5f} of area; "
      f"unadjusted p<0.05: {area(ok & (p < 0.05)):.4f}; Sen 95% CI excludes 0: {area(ci_excl):.4f}; "
      f"earlier |TS|>2SE: {area(naive):.4f}; agreement FDR vs |TS|>2SE: {area(sig == naive):.4f}; "
      f"fallback to uncorrected variance on {fb.mean():.4f} of cells ({area(fb):.4f} of area); "
      f"Hamed-Rao n/n* median {np.nanmedian(ds.mk_n_ns.values):.2f}, >1 on {area(ds.mk_n_ns.values > 1):.3f}; "
      f"stipple boxes not-significant {int(NS.sum())} neg {int(N.sum())}")
