"""Regional view of the hot-day trend sensitivities by IPCC AR6 reference regions (paper Sec. 3.2).

Regions: the 46 AR6 land regions (land grid points only) and 15 AR6 ocean regions (ocean grid points only), regionmask
v0.13 (Iturbide et al. 2020); land/ocean from Natural Earth 50m land polygons at the 0.25 deg grid.
ERA5 (OLS, days/yr per decade, Zhang bootstrap, 1961-2020): baseline beta (REF 1961-1990, PERC 90, POOL 5, no seasonal
removal) and dbeta for REF 1991-2020, PERC 99, POOL 31 d, seasonal mean removed. Regional statistics are area-weighted
medians (relative changes: median of dbeta/beta over points with beta > 1).
Theory per grid point (App. B, Gaussian, linear warming, finite-sample p~, M = 30 POOL) from a = alpha/sigma in
tmax_stats.zarr; the theory curves in panel d use Eq. (beta_approx) with p~.
Writes figs_ts/regional_sensitivity_ar6.{png,pdf}, regional_sensitivity_ar6.csv. Run from ~/claude_exp/gpu_trends."""
import numpy as np, pandas as pd, xarray as xr, matplotlib, shapely, regionmask
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.lines import Line2D
import cartopy.feature as cfeature
from scipy.special import ndtr, ndtri

V = "variants/"
load = lambda s, seas, pool, perc: 10 * xr.open_zarr(V + s + ".zarr").ols.sel(seas=seas, pool=pool, perc=perc).values.astype(np.float64)
base = load("r6190_boot_noseas_p5q90_mk", "none", 5, 0.90)
NAMES = ["REF 1991–2020", "PERC 99", "POOL 31 d", "seasonal mean removed"]
var = dict(zip(NAMES, [load("p_ref9120", "none", 5, 0.90) - base, load("p_perc99", "none", 5, 0.99) - base,
                       load("p_pool31", "none", 31, 0.90) - base, load("p_doymean", "doymean", 5, 0.90) - base]))
st = xr.open_zarr("tmax_stats.zarr")[["alpha", "sigma", "rho", "skew"]].load()
alpha = st.alpha.values / 10; sigma = st.sigma.values; rho = st.rho.values; skw = st.skew.values
nlat, nlon = base.shape
lat = -90 + 0.25 * np.arange(nlat); lon = -180 + 0.25 * np.arange(nlon)
LA, LO = np.meshgrid(lat, lon, indexing="ij"); W = np.cos(np.deg2rad(LA))
land = shapely.contains_xy(shapely.union_all(list(cfeature.LAND.with_scale("50m").geometries())), LO.ravel(), LA.ravel()).reshape(LA.shape)
ml = regionmask.defined_regions.ar6.land.mask(lon, lat).values      # region number or NaN
mo = regionmask.defined_regions.ar6.ocean.mask(lon, lat).values

YEARS = np.arange(1961, 2021); yc = YEARS - YEARS.mean()
p_t = lambda p, pool: 1 - ((1 - p) + (2 * p - 1) / (30 * pool + 1))
def theory(perc, pool, yref):
    a = (alpha / sigma)[..., None]
    EN = 365 * ndtr(-(ndtri(p_t(perc, pool)) - a * (YEARS - yref)))
    return 10 * (EN * yc).sum(-1) / (yc ** 2).sum()
tb = theory(0.90, 5, 1975.5)
tvar = dict(zip(NAMES, [theory(0.90, 5, 2005.5) - tb, theory(0.99, 5, 1975.5) - tb, theory(0.90, 31, 1975.5) - tb, np.zeros_like(tb)]))

def wq(x, w, q=0.5):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]
    return float(np.interp(q, c, x[o]))

rows, masks = [], []
for kind, regs, mm, surf in (("land", regionmask.defined_regions.ar6.land, ml, land), ("ocean", regionmask.defined_regions.ar6.ocean, mo, ~land)):
    for num, abbr, name in zip(regs.numbers, regs.abbrevs, regs.names):
        m = (mm == num) & surf & np.isfinite(base) & np.isfinite(alpha)
        if m.sum() < 20: continue
        w = W[m]; pos = base[m] > 1
        r = dict(kind=kind, abbrev=abbr, name=name, area_frac=float(w.sum() / W.sum()), n=int(m.sum()),
                 beta=wq(base[m], w), beta_p25=wq(base[m], w, .25), beta_p75=wq(base[m], w, .75), beta_theory=wq(tb[m], w),
                 alpha_dec=wq(10 * alpha[m], w), sigma=wq(sigma[m], w), snr_dec=wq(10 * alpha[m] / sigma[m], w),
                 rho=wq(rho[m], w), skew=wq(skw[m], w), lat=float((LA[m] * w).sum() / w.sum()))
        for k, d in var.items():
            r[k] = wq(d[m], w); r[k + " theory"] = wq(tvar[k][m], w)
            r[k + " rel"] = wq(d[m][pos] / base[m][pos], w[pos]); r[k + " theory rel"] = wq(tvar[k][m][pos] / tb[m][pos], w[pos])
        rows.append(r); masks.append(m)
df = pd.DataFrame(rows); df.to_csv("regional_sensitivity_ar6.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 100)
cols = ["kind", "abbrev", "area_frac", "beta", "beta_theory", "alpha_dec", "sigma", "snr_dec", "rho", "skew",
        "REF 1991–2020", "REF 1991–2020 rel", "REF 1991–2020 theory rel", "PERC 99", "PERC 99 rel", "PERC 99 theory rel", "POOL 31 d", "seasonal mean removed"]
print(df.sort_values("REF 1991–2020 rel")[cols].round(3).to_string())
for k in ["beta"] + NAMES[:3]:
    a, b = (df.beta_theory, df.beta) if k == "beta" else (df[k + " theory"], df[k])
    print(f"{k}: corr regional medians ERA5 vs theory {np.corrcoef(a, b)[0, 1]:.2f}, mean ERA5 - theory {np.mean(b - a):+.2f}")
for k in NAMES[:2]:
    print(f"{k} rel: corr with snr {np.corrcoef(df[k + ' rel'], df.snr_dec)[0, 1]:+.2f}; range {df[k + ' rel'].min():.2f}..{df[k + ' rel'].max():.2f}")

# figure
FS, FL, FT = 16, 18, 20
coast = [part.xy for g in cfeature.COASTLINE.with_scale("110m").geometries() for part in getattr(g, "geoms", [g])]
def regmap(ax, values, cmap, norm, label):
    img = np.full(base.shape, np.nan)
    for m, v in zip(masks, values): img[m] = v
    im = ax.imshow(img, origin="lower", extent=[-180.125, 179.875, -90.125, 90.125], cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
    for x, y in coast: ax.plot(x, y, color="k", lw=0.35)
    for regs in (regionmask.defined_regions.ar6.land, regionmask.defined_regions.ar6.ocean):
        for poly in regs.polygons:
            for p in getattr(poly, "geoms", [poly]):
                x, y = p.exterior.xy; ax.plot(x, y, color="0.35", lw=0.4)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(range(-120, 181, 120)); ax.set_yticks(range(-60, 61, 60))
    ax.set_xticklabels([f"{abs(t)}°{'E' if t > 0 else 'W' if t < 0 else ''}" for t in range(-120, 181, 120)])
    ax.set_yticklabels([f"{abs(t)}°{'N' if t > 0 else 'S' if t < 0 else ''}" for t in range(-60, 61, 60)])
    ax.tick_params(labelsize=FS)
    cb = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02); cb.ax.tick_params(labelsize=FS); cb.set_label(label, fontsize=FL - 1)
    return cb

fig, axs = plt.subplots(2, 2, figsize=(17, 11))
cb = regmap(axs[0, 0], df.beta, "RdBu_r", TwoSlopeNorm(vmin=-15, vcenter=0, vmax=60), "median β (days/yr/decade)")
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
cb = regmap(axs[0, 1], 100 * df["REF 1991–2020 rel"], "Blues_r", Normalize(-60, 0), "Δβ/β, REF 1991–2020 (%)")
col = {"land": "#a6611a", "ocean": "#2c7bb6"}
ax = axs[1, 0]
for k, mk in (("REF 1991–2020", "o"), ("PERC 99", "s"), ("POOL 31 d", "^")):
    for kind in ("land", "ocean"):
        g = df[df.kind == kind]; ax.scatter(g[k + " theory"], g[k], marker=mk, s=60, c=col[kind], edgecolors="k", linewidths=0.5, alpha=0.85)
lim = [min(df[[f"{k}" for k in NAMES[:3]]].min().min(), df[[f"{k} theory" for k in NAMES[:3]]].min().min()) - 1, 1]
ax.plot(lim, lim, "k--", lw=0.7); ax.set_xlim(lim); ax.set_ylim(lim); ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)
ax.set_xlabel("Δβ theory, regional median (days/yr per decade)", fontsize=FL); ax.set_ylabel("Δβ ERA5, regional median", fontsize=FL); ax.tick_params(labelsize=FS)
ax.legend(handles=[Line2D([], [], marker=m, ls="none", mfc="0.6", mec="k", ms=10, label=k) for k, m in (("REF 1991–2020", "o"), ("PERC 99", "s"), ("POOL 31 d", "^"))]
          + [Line2D([], [], marker="o", ls="none", mfc=col[k], mec="k", ms=10, label=k) for k in ("land", "ocean")], fontsize=FS - 2, frameon=False, loc="upper left")
ax = axs[1, 1]
s = np.linspace(0, df.snr_dec.max() * 1.05, 200); a = s / 10
phi = lambda z: np.exp(-z ** 2 / 2)
z90, z99 = ndtri(p_t(0.90, 5)), ndtri(p_t(0.99, 5))
ax.plot(s, 100 * (phi(z90 + 15 * a) / phi(z90 - 15 * a) - 1), color="k", lw=1.5, label="theory, REF 1991–2020")
ax.plot(s, 100 * (phi(z99 - 15 * a) / phi(z90 - 15 * a) - 1), color="k", lw=1.5, ls="--", label="theory, PERC 99")
for kind in ("land", "ocean"):
    g = df[df.kind == kind]
    ax.scatter(g.snr_dec, 100 * g["REF 1991–2020 rel"], marker="o", s=60, c=col[kind], edgecolors="k", linewidths=0.5)
    ax.scatter(g.snr_dec, 100 * g["PERC 99 rel"], marker="s", s=60, c=col[kind], edgecolors="k", linewidths=0.5)
ax.set_xlabel("α/σ, regional median (per decade)", fontsize=FL); ax.set_ylabel("relative change of β (%)", fontsize=FL); ax.tick_params(labelsize=FS)
ax.set_ylim(-100, 5); ax.axhline(0, color="k", lw=0.4); ax.legend(fontsize=FS - 2, frameon=False, loc="lower left")
for ax, l in zip(axs.ravel(), "abcd"):
    ax.set_title(f"{l})", loc="left", fontsize=FT, fontweight="bold")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"figs_ts/regional_sensitivity_ar6.{e}", dpi=200)
print("done")

# ---- second figure: AR6 regions grouped into 11 macro-regions ----
GROUPS = [  # (label, short, kind, AR6 abbrevs)
    ("North America", "NAm", "land", ["NWN", "NEN", "WNA", "CNA", "ENA", "NCA"]),
    ("Central & South America", "CSAm", "land", ["SCA", "CAR", "NWS", "NSA", "NES", "SAM", "SWS", "SES", "SSA"]),
    ("Europe & Mediterranean", "Eur", "land", ["NEU", "WCE", "EEU", "MED"]),
    ("Africa & Arabia", "Afr", "land", ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG", "ARP"]),
    ("Northern & Central Asia", "NCAs", "land", ["RAR", "WSB", "ESB", "RFE", "WCA", "ECA", "TIB", "EAS"]),
    ("South & Southeast Asia", "SAs", "land", ["SAS", "SEA"]),
    ("Australasia", "Aus", "land", ["NAU", "CAU", "EAU", "SAU", "NZ"]),
    ("Polar land", "PolL", "land", ["GIC", "EAN", "WAN"]),
    ("Tropical oceans", "TrO", "ocean", ["EPO", "EAO", "EIO", "ARS", "BOB", "SEA", "CAR"]),
    ("Extratropical oceans", "ExO", "ocean", ["NPO", "NAO", "SPO", "SAO", "SIO", "MED"]),
    ("Polar oceans", "PolO", "ocean", ["ARO", "SOO"]),
]
grows, gmasks = [], []
for label, short, kind, abbrs in GROUPS:
    m = np.zeros_like(base, bool)
    for (_, r), mm in zip(df.iterrows(), masks):
        if r.kind == kind and r.abbrev in abbrs: m |= mm
    w = W[m]; pos = base[m] > 1
    g = dict(label=label, short=short, kind=kind, area_frac=float(w.sum() / W.sum()), beta=wq(base[m], w), beta_theory=wq(tb[m], w),
             alpha_dec=wq(10 * alpha[m], w), sigma=wq(sigma[m], w), snr_dec=wq(10 * alpha[m] / sigma[m], w))
    for k, d in var.items():
        g[k] = wq(d[m], w); g[k + " theory"] = wq(tvar[k][m], w)
        g[k + " p25"] = wq(d[m], w, .25); g[k + " p75"] = wq(d[m], w, .75)
        g[k + " rel"] = wq(d[m][pos] / base[m][pos], w[pos])
    grows.append(g); gmasks.append(m)
gdf = pd.DataFrame(grows); gdf.to_csv("regional_sensitivity_macro.csv", index=False)
print(gdf[["label", "area_frac", "beta", "beta_theory", "alpha_dec", "sigma", "snr_dec", "REF 1991–2020", "REF 1991–2020 rel",
           "PERC 99", "PERC 99 rel", "POOL 31 d", "seasonal mean removed"]].round(3).to_string())

fig, axs = plt.subplots(2, 2, figsize=(17, 11))
for ax, vals, cmap, norm, lab in ((axs[0, 0], gdf.beta, "RdBu_r", TwoSlopeNorm(vmin=-15, vcenter=0, vmax=60), "median β (days/yr/decade)"),
                                  (axs[0, 1], 100 * gdf["REF 1991–2020 rel"], "Blues_r", Normalize(-60, 0), "Δβ/β, REF 1991–2020 (%)")):
    img = np.full(base.shape, np.nan)
    for m, v in zip(gmasks, vals): img[m] = v
    im = ax.imshow(img, origin="lower", extent=[-180.125, 179.875, -90.125, 90.125], cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
    for x, y in coast: ax.plot(x, y, color="k", lw=0.35)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(range(-120, 181, 120)); ax.set_yticks(range(-60, 61, 60))
    ax.set_xticklabels([f"{abs(t)}°{'E' if t > 0 else 'W' if t < 0 else ''}" for t in range(-120, 181, 120)])
    ax.set_yticklabels([f"{abs(t)}°{'N' if t > 0 else 'S' if t < 0 else ''}" for t in range(-60, 61, 60)])
    ax.tick_params(labelsize=FS)
    cb = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02); cb.ax.tick_params(labelsize=FS); cb.set_label(lab, fontsize=FL - 1)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
# (c) Delta beta per macro-region: ERA5 median with IQR bars, theory as diamonds, for REF / PERC / POOL
ax = axs[1, 0]
order = gdf.sort_values("beta", ascending=False).index
x = np.arange(len(order)); offs = {"REF 1991–2020": -0.25, "PERC 99": 0.0, "POOL 31 d": 0.25}
pcol = {"REF 1991–2020": "#1f78b4", "PERC 99": "#e66101", "POOL 31 d": "#4daf4a"}
for k, o in offs.items():
    g = gdf.loc[order]
    ax.bar(x + o, g[k], width=0.24, color=pcol[k], alpha=0.8, label=k)
    ax.errorbar(x + o, g[k], yerr=[g[k] - g[k + " p25"], g[k + " p75"] - g[k]], fmt="none", ecolor="k", lw=1, capsize=2)
    ax.plot(x + o, g[k + " theory"], "D", mfc="white", mec="k", ms=7, ls="none")
ax.set_xticks(x); ax.set_xticklabels(gdf.loc[order, "short"], fontsize=FS - 1, rotation=45, ha="right")
ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("Δβ (days/yr per decade)", fontsize=FL); ax.tick_params(labelsize=FS)
ax.legend(handles=[Line2D([], [], color=pcol[k], lw=8, alpha=0.8, label=k) for k in offs] +
          [Line2D([], [], marker="D", mfc="white", mec="k", ls="none", ms=8, label="theory")], fontsize=FS - 2, frameon=False, loc="lower right")
# (d) relative change vs alpha/sigma with labels and theory curves
SQ = {"PolL": (0.008, -84), "NAm": (0.026, -92), "PolO": (0.048, -84), "Aus": (0.066, -92), "NCAs": (0.074, -84), "Eur": (0.092, -92),
      "CSAm": (0.100, -84), "Afr": (0.118, -92), "SAs": (0.128, -84), "ExO": (0.150, -92)}
LOFF = {"NAm": (-15, 42), "PolL": (-12, 16), "NCAs": (25, 22), "Aus": (-60, -22), "PolO": (20, -30), "CSAm": (-70, 12), "Afr": (38, -6), "SAs": (15, -32)}  # avoid overlapping labels
ax = axs[1, 1]
ax.plot(s, 100 * (phi(z90 + 15 * a) / phi(z90 - 15 * a) - 1), color="k", lw=1.5, label="theory, REF 1991–2020")
ax.plot(s, 100 * (phi(z99 - 15 * a) / phi(z90 - 15 * a) - 1), color="k", lw=1.5, ls="--", label="theory, PERC 99")
for _, r in gdf.iterrows():
    for k, mk in (("REF 1991–2020", "o"), ("PERC 99", "s")):
        ax.scatter(r.snr_dec, 100 * r[k + " rel"], marker=mk, s=90, c=col[r.kind], edgecolors="k", linewidths=0.6, zorder=3)
    ax.annotate(r.short, (r.snr_dec, 100 * r["REF 1991–2020 rel"]), xytext=LOFF.get(r.short, (7, 4)), textcoords="offset points",
                fontsize=FS - 3, arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3") if r.short in LOFF else None)
    sx, sy = SQ.get(r.short, (r.snr_dec + 0.006, 100 * r["PERC 99 rel"] + 3))        # PERC 99 squares: labels in the free band below
    ax.annotate(r.short, (r.snr_dec, 100 * r["PERC 99 rel"]), xytext=(sx, sy), textcoords="data", fontsize=FS - 3,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3") if r.short in SQ else None)
ax.set_xlim(0, s.max()); ax.set_ylim(-100, 5)   # no zero line: it ran through the legend
ax.set_xlabel("α/σ, median (per decade)", fontsize=FL); ax.set_ylabel("relative change of β (%)", fontsize=FL); ax.tick_params(labelsize=FS)
ax.legend(handles=[Line2D([], [], color="k", lw=1.5, label="theory, REF 1991–2020"), Line2D([], [], color="k", lw=1.5, ls="--", label="theory, PERC 99"),
                   Line2D([], [], marker="o", ls="none", mfc="0.6", mec="k", ms=9, label="REF 1991–2020"), Line2D([], [], marker="s", ls="none", mfc="0.6", mec="k", ms=9, label="PERC 99"),
                   Line2D([], [], marker="o", ls="none", mfc=col["land"], mec="k", ms=9, label="land"), Line2D([], [], marker="o", ls="none", mfc=col["ocean"], mec="k", ms=9, label="ocean")],
          fontsize=FS - 3, frameon=False, loc="upper right", ncol=2)
for ax, l in zip(axs.ravel(), "abcd"):
    ax.set_title(f"{l})", loc="left", fontsize=FT, fontweight="bold")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"figs_ts/regional_sensitivity_macro.{e}", dpi=200)
print("done macro")
