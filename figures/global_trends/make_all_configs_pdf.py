"""One PDF with global OLS and Theil-Sen trend maps for every configuration of full_grid/trends_all.zarr.
Page 1: legend and table of contents; then one page per configuration (ordered ref -> seas -> zhang -> pool -> perc)
with the OLS map (left) and the Theil-Sen map (right), days/yr per decade, fixed -15..+60 colour scale (RdBu_r, white
at 0), shared colour bar, coastlines, area-weighted means, and significance marks:
  Theil-Sen: Mann-Kendall p with the Hamed-Rao correction (mk_p), OLS: two-sided p of t = ols / se_ar1
  (t distribution, 58 dof); each map Benjamini-Hochberg FDR q = 0.10; dots on 2-degree boxes that are mostly
  not significant, circles on boxes that are mostly significant decreases.
Map layers are rasterized (images at --dpi) so the file stays small.
Usage: python make_all_configs_pdf.py STORE OUT.pdf [--dpi 110] [--q 0.10] [--first N]"""
import argparse, textwrap, time, numpy as np, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from scipy import stats
import cartopy.feature as cfeature

ap = argparse.ArgumentParser(); ap.add_argument("store"); ap.add_argument("out")
ap.add_argument("--dpi", type=int, default=110); ap.add_argument("--q", type=float, default=0.10)
ap.add_argument("--first", type=int, default=None, help="only the first N configurations (test)")
a = ap.parse_args()
t_start = time.time()

ds = xr.open_zarr(a.store)
lat, lon = ds.latitude.values, ds.longitude.values
nlat, nlon = lat.size, lon.size
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
area = lambda m: float((w * m).sum() / w.sum())
k = 8; ny, nx = nlat // k, nlon // k
blk = lambda m: m[:ny * k, :nx * k].reshape(ny, k, nx, k).mean((1, 3))
LO, LA = np.meshgrid(lon[:nx * k].reshape(nx, k).mean(1), lat[:ny * k].reshape(ny, k).mean(1))
coast = [part.xy for geom in cfeature.COASTLINE.with_scale("110m").geometries() for part in getattr(geom, "geoms", [geom])]
VMIN, VMAX = -15.0, 60.0
norm = TwoSlopeNorm(vmin=VMIN, vcenter=0, vmax=VMAX)
ext = [lon[0] - 0.125, lon[-1] + 0.125, lat[0] - 0.125, lat[-1] + 0.125]


def bh_mask(p, q):
    ok = np.isfinite(p); ps = np.sort(p[ok]); m = ps.size
    below = ps <= q * np.arange(1, m + 1) / m
    thr = float(ps[np.nonzero(below)[0].max()]) if below.any() else 0.0
    return ok & (p <= thr), thr


fmt = dict(seas=lambda v: "seasonal mean removed" if v == "doymean" else "no seasonal removal",
           zhang=lambda v: "Zhang on" if v else "Zhang off", pool=lambda v: f"POOL {v}", perc=lambda v: f"P{100 * v:g}",
           ref=lambda v: f"REF {v.replace('-', '–')}")
configs = [dict(ref=r, seas=s, zhang=bool(z), pool=int(p), perc=float(q))
           for r in ds.ref.values for s in ds.seas.values for z in ds.zhang.values for p in ds.pool.values for q in ds.perc.values]
if a.first:
    configs = configs[:a.first]
name = lambda c: " · ".join(fmt[d](c[d]) for d in ("ref", "seas", "zhang", "pool", "perc"))
toc = lambda c: (f"REF {c['ref'][:4]}–{c['ref'][-2:]}  {'seas removed' if c['seas'] == 'doymean' else 'no seas.    '}  "
                 f"Zhang {'on ' if c['zhang'] else 'off'}  POOL {c['pool']:2d}  P{100 * c['perc']:g}")

with PdfPages(a.out) as pdf:
    # page 1: legend and table of contents
    fig = plt.figure(figsize=(13, 9.5))
    fig.text(0.04, 0.96, "Trends of yearly hot-day counts, ERA5 1961–2020: OLS and Theil–Sen maps for all "
             f"{len(configs)} configurations", fontsize=14, weight="bold", va="top")
    intro = (
        "Each page: OLS (left) and Theil–Sen (right) trend of the yearly number of days with Tmax ≥ the per-DOY percentile threshold "
        "of the reference period (REF), pooled over a ±POOL//2-day window; fits over all years 1961–2020.\n"
        "Units: exceedance days per year, per decade. Colour scale fixed at −15…+60 on every map (RdBu_r, white at 0); "
        "arrows on the colour bar mark values outside. Titles give the area-weighted global mean of each map.\n"
        "Seasonal mean removed: the REF per-DOY mean is subtracted before thresholds (Brunner & Voigt 2024). "
        "Zhang on: in-base years use the Zhang et al. (2005) bootstrap exceedance rates.\n"
        f"Significance (each map, Benjamini–Hochberg FDR q = {a.q:g}): Theil–Sen — Mann–Kendall with the Hamed & Rao (1998) "
        "autocorrelation correction; OLS — t = OLS / SE, SE inflated for lag-1 autocorrelation (Santer et al. 2000), t distribution with 58 dof.\n"
        "Dots: 2° boxes where most 0.25° cells are NOT significant; circles: boxes where most cells are a significant decrease; "
        f"unmarked: significant increase. Maps are rasterized at {a.dpi} dpi (≈0.4° effective resolution in the PDF).\n"
        "Data: ~/claude_exp/gpu_trends/full_grid/trends_all.zarr on legion (0.25° grid, lat = −90 + 0.25·row, lon = −180 + 0.25·col).")
    wrapped = "\n".join(textwrap.fill(par, 170) for par in intro.split("\n"))
    fig.text(0.04, 0.925, wrapped, fontsize=8.2, va="top", linespacing=1.45)
    fig.text(0.04, 0.70, "Contents (page: configuration; 'seas removed' = REF per-DOY mean subtracted)", fontsize=10, weight="bold", va="top")
    per_col = int(np.ceil(len(configs) / 3))
    for ci in range(3):
        lines = [f"{i + 2:4d}  {toc(c)}" for i, c in enumerate(configs) if i // per_col == ci]
        fig.text(0.04 + 0.32 * ci, 0.675, "\n".join(lines), fontsize=7.2, va="top", family="monospace", linespacing=1.17)
    pdf.savefig(fig); plt.close(fig)

    for i, c in enumerate(configs):
        d = ds.sel(ref=c["ref"], seas=c["seas"], zhang=c["zhang"], pool=c["pool"], perc=c["perc"])
        ols, ts, se1, mkp = (d[v].values.astype(np.float64) for v in ("ols", "ts", "se_ar1", "mk_p"))
        p_ols = 2 * stats.t.sf(np.abs(ols / np.where(se1 > 0, se1, np.nan)), 58)
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.0))
        im = None
        for ax, field, p, lab in ((axs[0], 10 * ols, p_ols, "OLS"), (axs[1], 10 * ts, mkp, "Theil–Sen")):
            sig, thr = bh_mask(p, a.q)
            NS, N = blk((~sig).astype(float)) > 0.5, blk((sig & (field < 0)).astype(float)) > 0.5
            im = ax.imshow(field, origin="lower", extent=ext, cmap="RdBu_r", norm=norm, interpolation="antialiased",
                           aspect="equal", rasterized=True)
            for x, y in coast: ax.plot(x, y, color="k", lw=0.35)
            ax.scatter(LO[NS], LA[NS], s=0.4, c="k", marker=".", linewidths=0, rasterized=True)
            ax.scatter(LO[N], LA[N], s=5, facecolors="none", edgecolors="k", marker="o", linewidths=0.35)
            ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(range(-120, 181, 120)); ax.set_yticks(range(-60, 61, 60))
            ax.tick_params(labelsize=7)
            ax.set_title(f"{lab}: mean {area(field):+.1f} days/yr per decade · significant ↑ {100 * area(sig & (field > 0)):.0f}%, "
                         f"↓ {100 * area(sig & (field < 0)):.2f}%", fontsize=9)
        lo_, hi_ = min(10 * ols.min(), 10 * ts.min()), max(10 * ols.max(), 10 * ts.max())
        e = "both" if lo_ < VMIN and hi_ > VMAX else "min" if lo_ < VMIN else "max" if hi_ > VMAX else "neither"
        cax = fig.add_axes([0.93, 0.15, 0.01, 0.65])
        cb = fig.colorbar(im, cax=cax, extend=e); cb.set_ticks([-15, -10, -5, 0, 10, 20, 30, 40, 50, 60])
        cb.ax.tick_params(labelsize=7); cb.set_label("days/yr per decade", fontsize=8)
        fig.suptitle(f"{name(c)}", fontsize=12, weight="bold")
        fig.text(0.99, 0.01, f"page {i + 2}", fontsize=7, ha="right")
        fig.subplots_adjust(left=0.03, right=0.92, top=0.87, bottom=0.05, wspace=0.07)
        pdf.savefig(fig, dpi=a.dpi); plt.close(fig)
        if (i + 1) % 12 == 0:
            print(f"{i + 1}/{len(configs)} pages, {time.time() - t_start:.0f} s", flush=True)
print(f"done: {len(configs) + 1} pages in {time.time() - t_start:.0f} s")
