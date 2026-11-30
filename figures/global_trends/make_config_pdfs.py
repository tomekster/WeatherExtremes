"""Multi-page PDFs of global trend maps from full_grid/trends_all.zarr, rendered in parallel (one page per worker task,
single-page PDFs merged with pypdf). Maps are rasterized (imshow, --dpi); plain maps, no significance marks.

mode "trends":  page 1 legend + contents, then one page per configuration (144; ordered ref -> seas -> zhang -> pool ->
                perc) with OLS (left) and Theil-Sen (right) trends, days/yr per decade, fixed -15..+60 colour scale
                (RdBu_r, white at 0), shared colour bar, area-weighted means in the titles.
mode "seasdiff": difference (seasonal mean removed = doymean) - (none) for every ref x zhang x pool x perc (72), OLS and
                Theil-Sen side by side, one fixed symmetric colour scale for all pages (+-L, L = 99.5th percentile of
                |difference| over all configurations, rounded up to a nice value); page 1 legend + contents, page 2
                summary table (area-weighted mean, RMS, max |diff| for OLS and Theil-Sen) sorted by the Theil-Sen RMS.
mode "zhangdiff": the same for (Zhang in-base bootstrap on) - (off), for every ref x seas x pool x perc (72).
Usage: python make_config_pdfs.py {trends|seasdiff|zhangdiff} STORE OUT.pdf [--dpi 110] [--workers 10] [--first N]"""
import argparse, os, shutil, tempfile, textwrap, time
import multiprocessing as mp
import numpy as np, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import cartopy.feature as cfeature
from pypdf import PdfWriter

ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["trends", "seasdiff", "zhangdiff"]); ap.add_argument("store"); ap.add_argument("out")
ap.add_argument("--dpi", type=int, default=110); ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--first", type=int, default=None, help="only the first N configurations (test)")
a = ap.parse_args()

COAST = [part.xy for geom in cfeature.COASTLINE.with_scale("110m").geometries() for part in getattr(geom, "geoms", [geom])]
FMT = dict(ref=lambda v: f"REF {v.replace('-', '–')}",
           seas=lambda v: "seasonal mean removed" if v == "doymean" else "no seasonal removal",
           zhang=lambda v: "Zhang on" if v else "Zhang off", pool=lambda v: f"POOL {v}", perc=lambda v: f"P{100 * v:g}")
TREND_TICKS = [-15, -10, -5, 0, 10, 20, 30, 40, 50, 60]
# difference modes: dim compared, value "on", value "off", remaining configuration dims, page-title prefix, short labels
DIFFS = {"seasdiff": dict(dim="seas", on="doymean", off="none", dims=("ref", "zhang", "pool", "perc"),
                          prefix="Seasonal mean removed − not removed", what="removing the seasonal mean",
                          diff="removed − not removed",
                          explain="(REF per-DOY mean subtracted before thresholds, Brunner & Voigt 2024) − (thresholds on raw Tmax)",
                          same="same REF, Zhang setting, POOL and percentile", red="with the seasonal mean removed"),
         "zhangdiff": dict(dim="zhang", on=True, off=False, dims=("ref", "seas", "pool", "perc"),
                           prefix="Zhang correction on − off", what="the Zhang in-base correction", diff="on − off",
                           explain="(in-base years with the Zhang et al. 2005 bootstrap exceedance rates) − (in-base years "
                                   "compared with the full-REF thresholds)",
                           same="same REF, seasonal-removal setting, POOL and percentile", red="with the Zhang correction")}


def nice(x):
    e = 10 ** np.floor(np.log10(x))
    return float(min(m for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * e >= x - 1e-12) * e)


def name(c, dims):
    return " · ".join(FMT[d](c[d]) for d in dims)


def toc(c):
    s = f"REF {c['ref'][:4]}–{c['ref'][-2:]}  "
    if "seas" in c:
        s += f"{'seas removed' if c['seas'] == 'doymean' else 'no seas.    '}  "
    if "zhang" in c:
        s += f"Zhang {'on ' if c['zhang'] else 'off'}  "
    return s + f"POOL {c['pool']:2d}  P{100 * c['perc']:g}"


def fields(ds, c, mode):
    """(OLS, Theil-Sen) maps in days/yr per decade for one configuration (on - off in the difference modes)."""
    if mode == "trends":
        d = ds.sel(**c)
        return 10 * d.ols.values.astype(np.float64), 10 * d.ts.values.astype(np.float64)
    D = DIFFS[mode]
    on, off = ds.sel(**{D["dim"]: D["on"]}, **c), ds.sel(**{D["dim"]: D["off"]}, **c)
    return (10 * (on.ols.values.astype(np.float64) - off.ols.values),
            10 * (on.ts.values.astype(np.float64) - off.ts.values))


def render(job):
    """Draw one map page into its own PDF; returns the file name."""
    i, c, mode, store, lim, tmpdir, dpi = job
    ds = xr.open_zarr(store)
    lat, lon = ds.latitude.values, ds.longitude.values
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, lon.size))
    area = lambda m: float((w * m).sum() / w.sum())
    ext = [lon[0] - 0.125, lon[-1] + 0.125, lat[0] - 0.125, lat[-1] + 0.125]
    ols, ts = fields(ds, c, mode)
    if mode == "trends":
        vmin, vmax = -15.0, 60.0; norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax); ticks = TREND_TICKS
        dims = ("ref", "seas", "zhang", "pool", "perc"); label = "days/yr per decade"
    else:
        vmin, vmax = -lim, lim; norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax); ticks = np.linspace(-lim, lim, 5)
        dims = DIFFS[mode]["dims"]; label = "difference, days/yr per decade"
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.0))
    im = None
    for ax, f, lab in ((axs[0], ols, "OLS"), (axs[1], ts, "Theil–Sen")):
        im = ax.imshow(f, origin="lower", extent=ext, cmap="RdBu_r", norm=norm, interpolation="antialiased",
                       aspect="equal", rasterized=True)
        for x, y in COAST: ax.plot(x, y, color="k", lw=0.35)
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(range(-120, 181, 120)); ax.set_yticks(range(-60, 61, 60))
        ax.tick_params(labelsize=7)
        if mode == "trends":
            ax.set_title(f"{lab}: global mean {area(f):+.1f} days/yr per decade", fontsize=9.5)
        else:
            ax.set_title(f"{lab}: mean {area(f):+.2f}, RMS {np.sqrt(area(f ** 2)):.2f}, max |diff| {np.abs(f).max():.1f}",
                         fontsize=9.5)
    lo_, hi_ = min(ols.min(), ts.min()), max(ols.max(), ts.max())
    e = "both" if lo_ < vmin and hi_ > vmax else "min" if lo_ < vmin else "max" if hi_ > vmax else "neither"
    cax = fig.add_axes([0.93, 0.15, 0.01, 0.65])
    cb = fig.colorbar(im, cax=cax, extend=e); cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=7); cb.set_label(label, fontsize=8)
    title = name(c, dims) if mode == "trends" else f"{DIFFS[mode]['prefix']} · {name(c, dims)}"
    fig.suptitle(title, fontsize=12, weight="bold")
    fig.text(0.99, 0.01, f"page {i}", fontsize=7, ha="right")
    fig.subplots_adjust(left=0.03, right=0.92, top=0.87, bottom=0.05, wspace=0.07)
    fn = os.path.join(tmpdir, f"p{i:04d}.pdf")
    fig.savefig(fn, dpi=dpi); plt.close(fig)
    return fn


def text_page(fn, title, intro, blocks, height=9.5, fontsize=7.2):
    """blocks: list of (header, [column strings]) placed one after another below the intro."""
    fig = plt.figure(figsize=(13, height))
    fig.text(0.04, 0.965, title, fontsize=14, weight="bold", va="top")
    wrapped = "\n".join(textwrap.fill(par, 170) for par in intro.split("\n"))
    fig.text(0.04, 0.93, wrapped, fontsize=8.2, va="top", linespacing=1.45)
    y = 0.93 - 0.024 * (wrapped.count("\n") + 1) * 9.5 / height - 0.03
    for header, cols in blocks:
        fig.text(0.04, y, header, fontsize=10, weight="bold", va="top")
        for ci, col in enumerate(cols):
            fig.text(0.04 + (0.94 / len(cols)) * ci, y - 0.025 * 9.5 / height, col, fontsize=fontsize, va="top",
                     family="monospace", linespacing=1.17)
    fig.savefig(fn); plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    ds = xr.open_zarr(a.store)
    grid = dict(ref=list(ds.ref.values), seas=list(ds.seas.values), zhang=[bool(z) for z in ds.zhang.values],
                pool=[int(p) for p in ds.pool.values], perc=[float(q) for q in ds.perc.values])
    dims = ("ref", "seas", "zhang", "pool", "perc") if a.mode == "trends" else DIFFS[a.mode]["dims"]
    configs = [dict()]
    for d in dims:
        configs = [dict(c, **{d: v}) for c in configs for v in grid[d]]
    if a.first:
        configs = configs[:a.first]
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    lim = None
    first_map_page = 2
    if a.mode in DIFFS:
        # common colour limit and summary table need all differences first
        lat = ds.latitude.values; w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, ds.sizes["longitude"]))
        area = lambda m: float((w * m).sum() / w.sum())
        rows, samp = [], []
        rng = np.random.default_rng(0)
        for i, c in enumerate(configs):
            o, t = fields(ds, c, a.mode)
            rows.append((i, c, area(o), np.sqrt(area(o ** 2)), np.abs(o).max(), area(t), np.sqrt(area(t ** 2)), np.abs(t).max()))
            # 99.5th percentile of |diff| over all configurations, from a fixed random sample of each map pair
            samp.append(rng.choice(np.abs(np.r_[o.ravel(), t.ravel()]), 200000, replace=False))
        p995 = float(np.percentile(np.concatenate(samp), 99.5))
        lim = nice(max(p995, 0.1))                                     # POOL 1 differences are exactly 0
        first_map_page = 3
    jobs = [(first_map_page + i, c, a.mode, a.store, lim, tmp, a.dpi) for i, c in enumerate(configs)]
    with mp.get_context("spawn").Pool(a.workers) as pool:      # spawn: zarr/dask threads must not be forked
        pages = pool.map(render, jobs, chunksize=1)
    t_maps = time.time() - t0

    per_col = int(np.ceil(len(configs) / 3))
    cols = ["\n".join(f"{first_map_page + i:4d}  {toc(c)}" for i, c in enumerate(configs) if i // per_col == ci)
            for ci in range(3)]
    front = []
    if a.mode == "trends":
        intro = ("Each page: OLS (left) and Theil–Sen (right) trend of the yearly number of days with Tmax ≥ the per-DOY "
                 "percentile threshold of the reference period (REF), pooled over a ±POOL//2-day window; fits over all years 1961–2020.\n"
                 "Units: exceedance days per year, per decade. Colour scale fixed at −15…+60 on every map (RdBu_r, white at 0); "
                 "arrows on the colour bar mark values outside. Titles give the area-weighted global mean of each map.\n"
                 "Seasonal mean removed: the REF per-DOY mean is subtracted before thresholds (Brunner & Voigt 2024). "
                 "Zhang on: in-base years use the Zhang et al. (2005) bootstrap exceedance rates.\n"
                 f"Maps are rasterized at {a.dpi} dpi (about 0.4° effective resolution in the PDF); no significance marking.\n"
                 "Data: ~/claude_exp/gpu_trends/full_grid/trends_all.zarr on legion (0.25° grid).")
        fn = os.path.join(tmp, "p0001.pdf")
        text_page(fn, f"Trends of yearly hot-day counts, ERA5 1961–2020: OLS and Theil–Sen maps for all {len(configs)} configurations",
                  intro, [("Contents (page: configuration; 'seas removed' = REF per-DOY mean subtracted)", cols)])
        front = [fn]
    else:
        D = DIFFS[a.mode]
        intro = (f"Each page: difference of the trend of yearly hot-day counts with and without {D['what']}, "
                 f"{D['explain']}, for OLS (left) and Theil–Sen (right); {D['same']}; fits over 1961–2020; ERA5.\n"
                 f"Units: exceedance days per year, per decade. One colour scale for all pages: ±{lim:g} (RdBu_r, white at 0; "
                 f"{lim:g} = 99.5th percentile of |difference| over all {len(configs)} configurations, {p995:.2f}, rounded up). "
                 f"Red: the trend is larger {D['red']}. Arrows mark values outside the scale.\n"
                 "Page titles give the area-weighted mean, the area-weighted RMS and the maximum |difference| of each map; "
                 "page 2 lists them for all configurations, sorted by the Theil–Sen RMS.\n"
                 f"Maps are rasterized at {a.dpi} dpi (about 0.4° effective resolution). "
                 "Data: ~/claude_exp/gpu_trends/full_grid/trends_all.zarr on legion.")
        fn1 = os.path.join(tmp, "p0001.pdf")
        text_page(fn1, f"Effect of {D['what']} on hot-day trends, ERA5 1961–2020 ({len(configs)} configurations)",
                  intro, [("Contents (page: configuration)", cols)])
        rows.sort(key=lambda r: -r[6])
        hdr = "page  configuration                              |  OLS: mean    RMS   max|d|  |  TS: mean    RMS   max|d|"
        lines = [hdr, "-" * len(hdr)] + [
            f"{first_map_page + r[0]:4d}  {toc(r[1]):40s}  |  {r[2]:+8.3f} {r[3]:6.3f} {r[4]:7.2f}  |  {r[5]:+8.3f} {r[6]:6.3f} {r[7]:7.2f}"
            for r in rows]
        fn2 = os.path.join(tmp, "p0002.pdf")
        text_page(fn2, f"Summary: effect of {D['what']} per configuration (days/yr per decade), sorted by Theil–Sen RMS",
                  f"Area-weighted mean and RMS of the difference ({D['diff']}) and its maximum absolute value, for each "
                  "configuration; page numbers refer to the map pages.",
                  [("", ["\n".join(lines)])], height=12.5, fontsize=7.4)
        front = [fn1, fn2]
    writer = PdfWriter()
    for f in front + pages:
        writer.append(f)
    with open(a.out, "wb") as fh:
        writer.write(fh)
    shutil.rmtree(tmp)
    print(f"done: {len(front) + len(pages)} pages, maps {t_maps:.0f} s, total {time.time() - t0:.0f} s, "
          f"{os.path.getsize(a.out) / 1e6:.1f} MB" + (f", colour limit ±{lim:g} (p99.5 {p995:.3f})" if lim else ""))
