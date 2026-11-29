"""Four-panel map of the difference (variant - baseline) of OLS (default) or Theil-Sen (--trend ts) trends of yearly exceedance counts, for the
one-change-at-a-time variants of plot_panels_mk.py. Baseline: REF 1961-1990, PERC 0.90, POOL 5, no seasonal-cycle
removal, Zhang bootstrap, trend years 1961-2020. Each panel has its own symmetric colour bar fitted to its differences:
RdBu_r, +-L with L = 99.5th percentile of |difference| rounded up to a nice value (arrows mark clipped cells). --lim L gives all panels a common symmetric +-L instead.
Usage: python plot_panels_diff.py OUTBASE BASE_STORE:SEAS:POOL:PERC "TITLE=STORE:SEAS:POOL:PERC" x4 [--lim L]"""
import argparse, numpy as np, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm


def nice(x):
    """Round |x| up to 1, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten."""
    x = abs(x); e = 10 ** np.floor(np.log10(x))
    return float(min(m for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * e >= x - 1e-12) * e)


def panel_limits(d):
    """Symmetric +-L per panel, L = 99.5th percentile of |difference| rounded up to a nice value, so equal colour
    means equal magnitude for increases and decreases within a panel."""
    L = nice(np.percentile(np.abs(d), 99.5))
    return -L, L

ap = argparse.ArgumentParser(); ap.add_argument("outbase"); ap.add_argument("base"); ap.add_argument("panels", nargs=4)
ap.add_argument("--lim", type=float, default=None)
ap.add_argument("--trend", choices=("ols", "ts"), default="ols", help="trend estimator: ols (default) or ts (Theil-Sen)")
a = ap.parse_args()


def load(spec):
    store, seas, pool, perc = spec.split(":")
    return 10 * xr.open_zarr(store)[a.trend].sel(seas=seas, pool=int(pool), perc=float(perc)).values.astype(np.float64)


nlat, nlon = 721, 1440
lat = -90 + 0.25 * np.arange(nlat); lon = -180 + 0.25 * np.arange(nlon)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
area = lambda mm: float((w * mm).sum() / w.sum())
coast = [part.xy for geom in cfeature.COASTLINE.with_scale("110m").geometries() for part in getattr(geom, "geoms", [geom])]
base = load(a.base)

fig, axs = plt.subplots(2, 2, figsize=(16, 8.6))
for ax, spec, letter in zip(axs.ravel(), a.panels, "abcd"):
    title, rest = spec.split("=", 1)
    v = load(rest); d = v - base
    vmin, vmax = (-a.lim, a.lim) if a.lim else panel_limits(d)
    im = ax.imshow(d, origin="lower", extent=[-180.125, 179.875, -90.125, 90.125], cmap="RdBu_r",
                   norm=TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax), interpolation="nearest", aspect="equal")
    ext = "both" if d.min() < vmin and d.max() > vmax else "min" if d.min() < vmin else "max" if d.max() > vmax else "neither"
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01, extend=ext)
    cb.set_ticks([vmin, vmin / 2, 0, vmax / 2, vmax]); cb.ax.tick_params(labelsize=8)
    cb.set_label("days/yr per decade", fontsize=8)
    for x, y in coast: ax.plot(x, y, color="k", lw=0.4)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(range(-120, 181, 120)); ax.set_yticks(range(-60, 61, 60))
    ax.tick_params(labelsize=8)
    corr = float(np.corrcoef(v.ravel(), base.ravel())[0, 1])
    ax.set_title(f"({letter}) {title} − base: mean {area(d):+.1f}, RMS {np.sqrt(area(d ** 2)):.1f}, r = {corr:.2f}", fontsize=10)
    print(f"({letter}) {title}: mean diff {area(d):+.3f}, RMS {np.sqrt(area(d ** 2)):.3f}, min {d.min():.2f}, max {d.max():.2f}, "
          f"p0.5/p99.5 {np.percentile(d, 0.5):.2f}/{np.percentile(d, 99.5):.2f}, corr with base {corr:.4f}, "
          f"area |diff|>5: {area(np.abs(d) > 5):.3f}, area diff<0: {area(d < 0):.3f}, colour {vmin:g}..{vmax:g}")
fig.suptitle(f"How much each setting changes the hot-day trend: variant − base (base: REF 1961–1990 · P90 · POOL 5 d · "
             f"no seasonal removal, global mean {area(base):+.1f} days/yr per decade)", fontsize=12)
fig.text(0.04, 0.015, f"{'OLS' if a.trend == 'ols' else 'Theil–Sen'} trends of yearly exceedance counts, ERA5 daily Tmax, 1961–2020, Zhang in-base bootstrap in all runs. "
         f"Red: the variant trend is larger. r: spatial correlation with the base map. "
         f"{'Common colour range ±%g.' % a.lim if a.lim else 'Each panel has its own symmetric colour scale (±99.5th percentile of |difference|).'}",
         fontsize=8)
fig.subplots_adjust(left=0.03, right=0.98, top=0.92, bottom=0.06, wspace=0.08, hspace=0.16)
for e in ("png", "pdf"):
    fig.savefig(f"{a.outbase}.{e}", dpi=200)
print("done")
