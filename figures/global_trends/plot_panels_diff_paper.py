"""Paper version of plot_panels_diff.py: four maps of (variant - baseline) trends (OLS by default, --trend ts for Theil-Sen) of yearly exceedance counts.
No suptitle, footer or panel titles: only the letters a)-d) (the caption lives in LaTeX). One shared symmetric colour
bar (RdBu_r, white at 0; --vmin/--vmax for an asymmetric range) so that the panels are directly comparable; its limit is --lim, or by default the 99.5th
percentile of |difference| over all four panels rounded up to a nice value (arrows mark clipped cells).
Prints per-panel statistics (area-weighted mean, RMS, min/max with locations, percentiles) for the text.
Usage: python plot_panels_diff_paper.py OUTBASE BASE_STORE:SEAS:POOL:PERC "NAME=STORE:SEAS:POOL:PERC" x4 [--lim L] [--split-rows [--vmin2 A --vmax2 B]]"""
import argparse, numpy as np, xarray as xr, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm


def nice(x):
    """Round |x| up to 1, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten."""
    x = abs(x); e = 10 ** np.floor(np.log10(x))
    return float(min(m for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * e >= x - 1e-12) * e)


ap = argparse.ArgumentParser(); ap.add_argument("outbase"); ap.add_argument("base"); ap.add_argument("panels", nargs=4)
ap.add_argument("--lim", type=float, default=None)
ap.add_argument("--trend", choices=("ols", "ts"), default="ols", help="trend estimator stored in the zarr: ols (default) or ts (Theil-Sen)")
ap.add_argument("--vmin", type=float, default=None); ap.add_argument("--vmax", type=float, default=None)  # asymmetric range, white stays at 0
ap.add_argument("--split-rows", action="store_true", help="one colour scale per row (top: panels 1-2, bottom: panels 3-4) instead of one shared scale")
ap.add_argument("--vmin2", type=float, default=None); ap.add_argument("--vmax2", type=float, default=None)  # bottom-row range with --split-rows (default: +-99.5th pct of |difference|, rounded up)
ap.add_argument("--dry-max", type=float, default=None, help="grey out cells where more than this fraction of the base run's DOY thresholds is below the wet-day cut-off")
a = ap.parse_args()


def load(spec):
    store, seas, pool, perc = spec.split(":")
    return 10 * xr.open_zarr(store)[a.trend].sel(seas=seas, pool=int(pool), perc=float(perc)).values.astype(np.float64)


nlat, nlon = 721, 1440
lat = -90 + 0.25 * np.arange(nlat); lon = -180 + 0.25 * np.arange(nlon)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
def base_mask():
    if a.dry_max is None: return np.ones((nlat, nlon), bool)
    store, seas, pool, perc = a.base.split(":")
    return xr.open_zarr(store).dry.sel(seas=seas, pool=int(pool), perc=float(perc)).values <= a.dry_max
wall = w; keep = base_mask(); w = np.where(keep, w, 0)           # same mask in all panels; masked cells are in no statistic
area = lambda mm: float(np.nansum(w * mm) / w.sum())
wpct = lambda x, q: float(np.interp(q / 100, np.cumsum(w[keep][np.argsort(x[keep])]) / w.sum(), np.sort(x[keep])))
coast = [part.xy for geom in cfeature.COASTLINE.with_scale("110m").geometries() for part in getattr(geom, "geoms", [geom])]
base = np.where(keep, load(a.base), np.nan)
print(f"masked area fraction {1 - w.sum() / wall.sum():.4f}")
print(f"trend estimator: {a.trend}"); print(f"base: area mean {area(base):+.3f}, min {np.nanmin(base):.2f}, max {np.nanmax(base):.2f}")

diffs = []
for spec in a.panels:
    name, rest = spec.split("=", 1)
    v = load(rest); d = v - base; diffs.append((name, v, d))
    i_min, i_max = np.unravel_index(np.nanargmin(d), d.shape), np.unravel_index(np.nanargmax(d), d.shape)
    print(f"{name}: area mean {area(d):+.3f}, RMS {np.sqrt(area(d ** 2)):.3f}, "
          f"min {np.nanmin(d):.2f} at ({lat[i_min[0]]:.2f}N, {lon[i_min[1]]:.2f}E), max {np.nanmax(d):.2f} at ({lat[i_max[0]]:.2f}N, {lon[i_max[1]]:.2f}E), "
          f"area-weighted p1/p5/p95/p99 {wpct(d, 1):.2f}/{wpct(d, 5):.2f}/{wpct(d, 95):.2f}/{wpct(d, 99):.2f}, "
          f"max |d| {np.nanmax(np.abs(d)):.2f}, area |d|>5: {area(np.abs(d) > 5):.3f}, area |d|>10: {area(np.abs(d) > 10):.3f}, "
          f"area d<0: {area(d < 0):.3f}, corr with base {float(np.corrcoef(v[keep], base[keep])[0, 1]):.3f}")

def scale(ds, vmin, vmax, lim=None):
    """TwoSlopeNorm (white at 0), extend flag and colour-bar ticks for the panels ds."""
    L = lim if lim else nice(np.nanpercentile(np.abs(np.stack(ds)), 99.5))
    vmin, vmax = (vmin if vmin is not None else -L), (vmax if vmax is not None else L)
    lo, hi = min(np.nanmin(d) for d in ds), max(np.nanmax(d) for d in ds)
    ext = "both" if lo < vmin and hi > vmax else "min" if lo < vmin else "max" if hi > vmax else "neither"
    step = lambda x: float(min(m for m in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50) if m >= x - 1e-12))   # round step up
    sn = step(-vmin / 5); sp = sn if np.isclose(-vmin, vmax) else step(vmax / 2)                # ~5 ticks below 0, ~2 above unless symmetric
    ticks = sorted(set(np.round(np.r_[np.arange(0, vmin - 1e-9, -sn), np.arange(0, vmax + 1e-9, sp)], 6)))
    return TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax), ext, ticks, lo, hi


D = [d for _, _, d in diffs]
if a.split_rows:   # top row (b, c in the paper) and bottom row (d, e) get their own scale, so small differences are not pale
    groups = [(scale(D[:2], a.vmin, a.vmax, a.lim), [0, 1], [0.915, 0.555, 0.014, 0.37]),
              (scale(D[2:], a.vmin2, a.vmax2), [2, 3], [0.915, 0.075, 0.014, 0.37])]
else:
    groups = [(scale(D, a.vmin, a.vmax, a.lim), [0, 1, 2, 3], [0.915, 0.15, 0.014, 0.7])]

fig, axs = plt.subplots(2, 2, figsize=(16, 8.2))
for (norm_c, ext, ticks, lo, hi), idx, cpos in groups:
    for i in idx:
        ax, (name, v, d), letter = axs.ravel()[i], diffs[i], "abcd"[i]
        im = ax.imshow(d, origin="lower", extent=[-180.125, 179.875, -90.125, 90.125], cmap="RdBu_r", norm=norm_c,
                       interpolation="nearest", aspect="equal")
        ax.set_facecolor("0.75")                                  # masked (NaN) cells
        for x, y in coast: ax.plot(x, y, color="k", lw=0.4)
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(range(-120, 181, 120)); ax.set_yticks(range(-60, 61, 60))
        ax.set_xticklabels([f"{abs(t)}°{'E' if t > 0 else 'W' if t < 0 else ''}" for t in range(-120, 181, 120)])
        ax.set_yticklabels([f"{abs(t)}°{'N' if t > 0 else 'S' if t < 0 else ''}" for t in range(-60, 61, 60)])
        ax.tick_params(labelsize=16)
        ax.set_title(f"{letter})", loc="left", fontsize=20, fontweight="bold", pad=6)    # letter above the panel
    cax = fig.add_axes(cpos)
    cb = fig.colorbar(im, cax=cax, extend=ext)
    cb.set_ticks(ticks); cb.ax.tick_params(labelsize=16); cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    cb.set_label("difference in days/yr per decade" if len(groups) == 1 else "difference (days/yr per decade)", fontsize=18 if len(groups) == 1 else 15)
    print(f"panels {[diffs[i][0] for i in idx]}: range {lo:.2f} .. {hi:.2f}; colour range {norm_c.vmin:g} .. {norm_c.vmax:g}")
fig.subplots_adjust(left=0.05, right=0.9, top=0.95, bottom=0.05, wspace=0.12, hspace=0.22)
for e in ("png", "pdf"):
    fig.savefig(f"{a.outbase}.{e}", dpi=200)
