"""Global map of the Theil-Sen trend of yearly exceedance counts (one setting) from a run_global.py store.
Usage: python plot_ts_map.py STORE OUTBASE [--seas harm3] [--pool 5] [--perc 0.90] [--vmin -15] [--vmax 60]
Writes OUTBASE.png (dpi 200) and OUTBASE.pdf. Grid convention: lat = -90 + 0.25*row, lon = -180 + 0.25*col.
Colours: RdBu_r centred at 0 (TwoSlopeNorm), so an asymmetric range keeps white at zero."""
import argparse, numpy as np, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import cartopy.feature as cfeature

ap = argparse.ArgumentParser(); ap.add_argument("store"); ap.add_argument("outbase")
ap.add_argument("--seas", default="harm3"); ap.add_argument("--pool", type=int, default=5); ap.add_argument("--perc", type=float, default=0.90)
ap.add_argument("--vmin", type=float, default=-15); ap.add_argument("--vmax", type=float, default=60)  # same scale on every map
a = ap.parse_args()


def nice_ticks(vmin, vmax):
    """Ticks on both sides of 0 (TwoSlopeNorm stretches them differently)."""
    step = 5 if vmax <= 40 else 10
    neg = [t for t in (-1, -2, -5, -10, -20) if t >= vmin][-1:]
    return sorted(set([vmin] + neg + list(np.arange(0, vmax + 1e-9, step))))
SEAS_TEXT = {"harm3": "seasonal cycle removed (3-harmonic fit)", "doymean": "seasonal cycle removed (per-DOY mean)",
             "none": "no seasonal-cycle removal"}
ds = xr.open_zarr(a.store).sel(seas=a.seas, pool=a.pool, perc=a.perc)
ts = 10 * ds.ts.values.astype(np.float64)                       # exceedance days/yr per decade
se = 10 * ds.se.values.astype(np.float64)                       # OLS standard error, same units
nlat, nlon = ts.shape
lat = -90 + 0.25 * np.arange(nlat); lon = -180 + 0.25 * np.arange(nlon)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
vmin, vmax = a.vmin, a.vmax                                             # fixed scale shared by all maps
sig_pos, sig_neg = ts > 2 * se, ts < -2 * se
wmean = float((ts * w).sum() / w.sum())
fpos, fneg = float((w * sig_pos).sum() / w.sum()), float((w * sig_neg).sum() / w.sum())
fneg_any = float((w * (ts < 0)).sum() / w.sum())

# stippling on a 2-degree grid: a box is marked when most of its 8x8 cells fall in the category. Since most of the
# globe passes |TS| > 2 SE, the boxes that do NOT pass are dotted, and significant negative boxes get a circle.
k = 8; ny, nx = nlat // k, nlon // k
blk = lambda m: m[:ny * k, :nx * k].reshape(ny, k, nx, k).mean((1, 3))
clat = lat[:ny * k].reshape(ny, k).mean(1); clon = lon[:nx * k].reshape(nx, k).mean(1)
NS, N = blk((~(sig_pos | sig_neg)).astype(float)) > 0.5, blk(sig_neg.astype(float)) > 0.5
LO, LA = np.meshgrid(clon, clat)

fig, ax = plt.subplots(figsize=(13, 6.3))
norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
im = ax.imshow(ts, origin="lower", extent=[-180.125, 179.875, -90.125, 90.125], cmap="RdBu_r", norm=norm,
               interpolation="nearest", aspect="equal")
for geom in cfeature.COASTLINE.with_scale("110m").geometries():
    for part in getattr(geom, "geoms", [geom]):
        x, y = part.xy; ax.plot(x, y, color="k", lw=0.5)
ax.scatter(LO[NS], LA[NS], s=1.2, c="k", marker=".", linewidths=0)
ax.scatter(LO[N], LA[N], s=8, facecolors="none", edgecolors="k", marker="o", linewidths=0.5)
ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
ax.set_xticklabels([f"{abs(v)}°{'E' if v > 0 else 'W' if v < 0 else ''}" for v in range(-180, 181, 60)])
ax.set_yticklabels([f"{abs(v)}°{'N' if v > 0 else 'S' if v < 0 else ''}" for v in range(-90, 91, 30)])
ext = "both" if ts.min() < vmin and ts.max() > vmax else "min" if ts.min() < vmin else "max" if ts.max() > vmax else "neither"
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.015, extend=ext)
cb.set_ticks(nice_ticks(vmin, vmax)); cb.set_label("days/yr per decade")
ax.set_title(f"Hot days (Tmax > p{100 * a.perc:g}) increased almost everywhere, 1961–2020: "
             f"global mean +{wmean:.1f} days/yr per decade\n"
             f"significant increase on {100 * fpos:.0f}% of the area, decrease on {100 * fneg:.2f}% "
             f"(range {ts.min():+.1f} to {ts.max():+.1f})", fontsize=11)
fig.text(0.05, 0.02, f"Theil–Sen trend of yearly exceedance counts, ERA5. Thresholds: REF 1961–1990, POOL {a.pool} d, "
         f"{SEAS_TEXT[a.seas]}, Zhang bootstrap in-base. Dots: not significant (|TS| ≤ 2·SE of OLS, approx.); "
         f"circle: significant decrease.", fontsize=7.5)
fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.08)
for e in ("png", "pdf"):
    fig.savefig(f"{a.outbase}.{e}", dpi=200)
print(f"mean {wmean:+.3f} /dec; sig pos {fpos:.4f}; sig neg {fneg:.4f}; any neg {fneg_any:.4f}; "
      f"min {ts.min():.2f} max {ts.max():.2f}; stipple boxes not-significant {int(NS.sum())} neg {int(N.sum())}")
