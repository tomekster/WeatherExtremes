"""Four-panel map of OLS (default) or Theil-Sen (--trend ts) trends of yearly exceedance counts, one setting changed at a time from the base
configuration (REF 1961-1990, PERC 0.90, POOL 5, no seasonal-cycle removal, Zhang bootstrap, trend years 1961-2020).
Significance marking as plot_ts_map_mk.py: Mann-Kendall with Hamed-Rao correction (uncorrected variance where the
correction factor is <= 0), Benjamini-Hochberg FDR q per panel, dots on 2-degree boxes that are mostly NOT significant,
circles on boxes that are mostly significant decreases. Stores must be run_global.py outputs written with --mk.
Usage: python plot_panels_mk.py OUTBASE "TITLE=STORE:SEAS:POOL:PERC" x4 [--q 0.10] [--vmin -15] [--vmax 60]"""
import argparse, numpy as np, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import norm
import cartopy.feature as cfeature

ap = argparse.ArgumentParser(); ap.add_argument("outbase"); ap.add_argument("panels", nargs=4)
ap.add_argument("--q", type=float, default=0.10)
ap.add_argument("--trend", choices=("ols", "ts"), default="ols", help="trend estimator to map; significance is always Mann-Kendall")
ap.add_argument("--vmin", type=float, default=-15); ap.add_argument("--vmax", type=float, default=60)  # same scale on every map
a = ap.parse_args()


def nice_ticks(vmin, vmax):
    """Ticks on both sides of 0 (TwoSlopeNorm stretches them differently)."""
    step = 5 if vmax <= 40 else 10
    neg = [t for t in (-1, -2, -5, -10, -20) if t >= vmin][-1:]
    return sorted(set([vmin] + neg + list(np.arange(0, vmax + 1e-9, step))))


def significance(d, q):
    """Theil-Sen field (days/yr per decade) and FDR-significance mask of one (seas, pool, perc) selection."""
    ts = 10 * d[a.trend].values.astype(np.float64)
    p = d.mk_p.values.astype(np.float64)
    n_ns, var_s, S = (d[k].values.astype(np.float64) for k in ("mk_n_ns", "mk_var_s", "mk_s"))
    fb = ~np.isfinite(p) & (n_ns != 0)                          # Hamed-Rao factor <= 0: use the uncorrected variance
    var0 = np.where(fb, var_s / np.where(n_ns != 0, n_ns, 1), np.nan)
    z0 = np.where(S > 0, S - 1, np.where(S < 0, S + 1, 0)) / np.sqrt(np.where(var0 > 0, var0, np.nan))
    p = np.where(fb & (var0 > 0), 2 * norm.sf(np.abs(z0)), p)
    ok = np.isfinite(p); ps = np.sort(p[ok]); m = ps.size
    below = ps <= q * np.arange(1, m + 1) / m
    p_star = float(ps[np.nonzero(below)[0].max()]) if below.any() else 0.0
    return ts, ok & (p <= p_star), fb, p_star


nlat, nlon = 721, 1440
lat = -90 + 0.25 * np.arange(nlat); lon = -180 + 0.25 * np.arange(nlon)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
area = lambda mm: float((w * mm).sum() / w.sum())
k = 8; ny, nx = nlat // k, nlon // k
blk = lambda mm: mm[:ny * k, :nx * k].reshape(ny, k, nx, k).mean((1, 3))
LO, LA = np.meshgrid(lon[:nx * k].reshape(nx, k).mean(1), lat[:ny * k].reshape(ny, k).mean(1))
coast = [part.xy for geom in cfeature.COASTLINE.with_scale("110m").geometries() for part in getattr(geom, "geoms", [geom])]
panels = []
for spec in a.panels:
    title, rest = spec.split("=", 1)
    store, seas, pool, perc = rest.split(":")
    d = xr.open_zarr(store).sel(seas=seas, pool=int(pool), perc=float(perc))
    panels.append((title, *significance(d, a.q)))
lo_all = min(p[1].min() for p in panels); hi_all = max(p[1].max() for p in panels)
vmin, vmax = a.vmin, a.vmax                                             # fixed, common to all panels and maps
norm_c = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

fig, axs = plt.subplots(2, 2, figsize=(16, 8.6))
for ax, (title, ts, sig, fb, p_star), letter in zip(axs.ravel(), panels, "abcd"):
    NS, N = blk((~sig).astype(float)) > 0.5, blk((sig & (ts < 0)).astype(float)) > 0.5
    im = ax.imshow(ts, origin="lower", extent=[-180.125, 179.875, -90.125, 90.125], cmap="RdBu_r", norm=norm_c,
                   interpolation="nearest", aspect="equal")
    for x, y in coast: ax.plot(x, y, color="k", lw=0.4)
    ax.scatter(LO[NS], LA[NS], s=0.6, c="k", marker=".", linewidths=0)
    ax.scatter(LO[N], LA[N], s=6, facecolors="none", edgecolors="k", marker="o", linewidths=0.4)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(range(-120, 181, 120)); ax.set_yticks(range(-60, 61, 60))
    ax.tick_params(labelsize=8)
    ax.set_title(f"({letter}) {title}: mean {area(ts):+.1f}; significant ↑ {100 * area(sig & (ts > 0)):.0f}%, "
                 f"↓ {100 * area(sig & (ts < 0)):.2f}%", fontsize=10)
    print(f"({letter}) {title}: mean {area(ts):+.3f}, min {ts.min():.2f}, max {ts.max():.2f}, sig pos {area(sig & (ts > 0)):.4f}, "
          f"sig neg {area(sig & (ts < 0)):.5f}, BH p* {p_star:.4f}, HR fallback {area(fb):.4f} of area, "
          f"not-sig boxes {int(NS.sum())}, neg boxes {int(N.sum())}")
ext = "both" if lo_all < vmin and hi_all > vmax else "min" if lo_all < vmin else "max" if hi_all > vmax else "neither"
cax = fig.add_axes([0.915, 0.2, 0.012, 0.6])                             # own axis, so it cannot overlap the maps
cb = fig.colorbar(im, cax=cax, extend=ext)
cb.set_ticks(nice_ticks(vmin, vmax)); cb.set_label("days/yr per decade")
fig.suptitle(f"Hot-day trends 1961–2020 ({'OLS' if a.trend == 'ols' else 'Theil–Sen'}, days/yr per decade): one setting changed from the base "
             "REF 1961–1990 · P90 · POOL 5 d · no seasonal removal", fontsize=12)
fig.text(0.04, 0.015, f"ERA5 daily Tmax; Zhang in-base bootstrap in all panels. Significance: Mann–Kendall with Hamed–Rao "
         f"correction, Benjamini–Hochberg FDR q = {a.q:g} per panel. Dots: not significant; circles: significant decrease. "
         f"Panel means are area-weighted. Colour range {vmin:g}…{vmax:g} on all maps.", fontsize=8)
fig.subplots_adjust(left=0.04, right=0.9, top=0.92, bottom=0.06, wspace=0.06, hspace=0.16)
for e in ("png", "pdf"):
    fig.savefig(f"{a.outbase}.{e}", dpi=200)
print(f"overall range {lo_all:.2f} .. {hi_all:.2f}; colour range {vmin:g} .. {vmax:g}")
