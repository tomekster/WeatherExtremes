"""Regional view of the hot-day trend sensitivities (paper Sec. 3, regional subsection).

Regions: four latitude bands (tropics |lat| < 23.5, subtropics 23.5-35, mid-latitudes 35-60, polar > 60, both
hemispheres together) x land/ocean (Natural Earth 50m land polygons, rasterised at the 0.25 deg grid).
ERA5 (OLS, days/yr per decade, Zhang bootstrap, 1961-2020): baseline beta (REF 1961-1990, PERC 90, POOL 5, no
seasonal removal) and the change dbeta for REF 1991-2020, PERC 99, POOL 31 d, seasonal mean removed.
Theory per grid point (App. B, Gaussian, linear warming, finite-sample p~ with M = 30 POOL): E[N_y] =
365 Phi_bar(z_p~ - a (y - y_REF)), a = alpha / sigma from tmax_stats.zarr, OLS slope over 1961-2020. The theory has no
POOL effect apart from p~ and no seasonal-mean effect.
Writes figs_ts/regional_sensitivity.{png,pdf}, regional_sensitivity.csv and prints a table.
Run from ~/claude_exp/gpu_trends with its venv."""
import numpy as np, pandas as pd, xarray as xr, matplotlib, shapely
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import cartopy.feature as cfeature
from scipy.special import ndtr, ndtri

V = "variants/"
load = lambda s, seas, pool, perc: 10 * xr.open_zarr(V + s + ".zarr").ols.sel(seas=seas, pool=pool, perc=perc).values.astype(np.float64)
base = load("r6190_boot_noseas_p5q90_mk", "none", 5, 0.90)
var = {"REF 1991–2020": load("p_ref9120", "none", 5, 0.90) - base,
       "PERC 99": load("p_perc99", "none", 5, 0.99) - base,
       "POOL 31 d": load("p_pool31", "none", 31, 0.90) - base,
       "seasonal mean removed": load("p_doymean", "doymean", 5, 0.90) - base}
st = xr.open_zarr("tmax_stats.zarr")[["alpha", "sigma", "rho", "skew"]].load()
alpha = st.alpha.values / 10; sigma = st.sigma.values; rho = st.rho.values; skw = st.skew.values
nlat, nlon = base.shape
lat = -90 + 0.25 * np.arange(nlat); lon = -180 + 0.25 * np.arange(nlon)
assert np.allclose(lat, st.latitude.values) and np.allclose(lon, st.longitude.values)
LA, LO = np.meshgrid(lat, lon, indexing="ij")
W = np.cos(np.deg2rad(LA))

land_geom = shapely.union_all(list(cfeature.LAND.with_scale("50m").geometries()))
land = shapely.contains_xy(land_geom, LO.ravel(), LA.ravel()).reshape(LA.shape)
alat = np.abs(LA)
bands = [("Tropics", alat < 23.5), ("Subtropics", (alat >= 23.5) & (alat < 35)),
         ("Mid-latitudes", (alat >= 35) & (alat < 60)), ("Polar", alat >= 60)]

# theory
YEARS = np.arange(1961, 2021); yc = YEARS - YEARS.mean()
def p_t(p, pool): return 1 - ((1 - p) + (2 * p - 1) / (30 * pool + 1))
def theory(perc, pool, yref):
    a = (alpha / sigma)[..., None]
    z = ndtri(p_t(perc, pool))
    EN = 365 * ndtr(-(z - a * (YEARS - yref)))                        # (lat, lon, 60)
    return 10 * (EN * yc).sum(-1) / (yc ** 2).sum()
tb = theory(0.90, 5, 1975.5)
tvar = {"REF 1991–2020": theory(0.90, 5, 2005.5) - tb, "PERC 99": theory(0.99, 5, 1975.5) - tb,
        "POOL 31 d": theory(0.90, 31, 1975.5) - tb, "seasonal mean removed": np.zeros_like(tb)}


def wq(x, w, qs):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]
    return [float(np.interp(q, c, x[o])) for q in qs]


rows = []
for bname, bm in bands:
    for surf, sm in (("land", land), ("ocean", ~land)):
        m = bm & sm & np.isfinite(base) & np.isfinite(alpha)
        w = W[m]; r = dict(region=bname, surface=surf, area_frac=float(w.sum() / W.sum()))
        r.update({f"beta_{k}": v for k, v in zip(("p5", "p25", "p50", "p75", "p95"), wq(base[m], w, (.05, .25, .5, .75, .95)))})
        r["beta_theory_p50"] = wq(tb[m], w, (.5,))[0]
        for name, d in var.items():
            q = wq(d[m], w, (.05, .25, .5, .75, .95))
            r.update({f"{name}|{k}": v for k, v in zip(("p5", "p25", "p50", "p75", "p95"), q)})
            r[f"{name}|theory_p50"] = wq(tvar[name][m], w, (.5,))[0]
            pos = base[m] > 1                                              # relative change where the baseline trend > 1
            r[f"{name}|rel_p50"] = wq(d[m][pos] / base[m][pos], w[pos], (.5,))[0]
        for nm, x in (("alpha_dec", 10 * alpha), ("sigma", sigma), ("snr", 10 * alpha / sigma), ("rho", rho), ("skew", skw)):
            r[nm] = wq(x[m], w, (.5,))[0]
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv("regional_sensitivity.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
print(df[["region", "surface", "area_frac", "beta_p50", "beta_theory_p50", "alpha_dec", "sigma", "snr", "rho", "skew"]].round(3).to_string())
for name in var:
    print(f"\n{name}:")
    print(df[["region", "surface", f"{name}|p5", f"{name}|p25", f"{name}|p50", f"{name}|p75", f"{name}|p95", f"{name}|theory_p50", f"{name}|rel_p50"]].round(2).to_string())
# global
for name, d in var.items():
    ok = np.isfinite(d)
    print(f"global {name}: median {wq(d[ok], W[ok], (.5,))[0]:+.2f}, theory median {wq(tvar[name][ok], W[ok], (.5,))[0]:+.2f}, "
          f"corr(ERA5, theory) {np.corrcoef(d[ok], tvar[name][ok])[0, 1]:.2f}")
ok = np.isfinite(base); print(f"global baseline: corr(ERA5, theory) {np.corrcoef(base[ok], tb[ok])[0, 1]:.2f}")

# figure: 2 x 3 -- (a) baseline beta, (b-e) dbeta per parameter, (f) ERA5 vs theory regional medians
FS, FL, FT = 12, 13, 15
panels = [("baseline β", None)] + [(n, n) for n in var]
fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
xpos = np.arange(len(bands)); off = {"land": -0.18, "ocean": 0.18}; col = {"land": "#a6611a", "ocean": "#2c7bb6"}
for ax, (title, name), letter in zip(axs.ravel()[:5], panels, "abcde"):
    for _, r in df.iterrows():
        x = xpos[[b for b, _ in bands].index(r.region)] + off[r.surface]
        k = (lambda s: f"beta_{s}") if name is None else (lambda s, n=name: f"{n}|{s}")
        ax.plot([x, x], [r[k("p5")], r[k("p95")]], color=col[r.surface], lw=1.2)
        ax.add_patch(plt.Rectangle((x - 0.13, r[k("p25")]), 0.26, r[k("p75")] - r[k("p25")], fc=col[r.surface], alpha=0.35, ec=col[r.surface]))
        ax.plot([x - 0.13, x + 0.13], [r[k("p50")]] * 2, color=col[r.surface], lw=2.2)
        th = r["beta_theory_p50"] if name is None else r[f"{name}|theory_p50"]
        ax.plot(x, th, marker="D", ms=6, mfc="white", mec="k", mew=1.0, ls="none")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(xpos); ax.set_xticklabels([b for b, _ in bands], fontsize=FS - 1)
    ax.tick_params(labelsize=FS); ax.set_title(f"{letter})", loc="left", fontsize=FT, fontweight="bold")
    ax.set_ylabel(("β" if name is None else f"Δβ, {title}") + " (days/yr per decade)", fontsize=FL - 1)
ax = axs[1, 2]
mk = {"REF 1991–2020": "o", "PERC 99": "s", "POOL 31 d": "^", "seasonal mean removed": "v"}
for name in var:
    for _, r in df.iterrows():
        ax.plot(r[f"{name}|theory_p50"], r[f"{name}|p50"], marker=mk[name], ls="none", ms=8,
                mfc=col[r.surface], mec="k", alpha=0.9)
lim = [min(df[[f"{n}|p50" for n in var]].min().min(), df[[f"{n}|theory_p50" for n in var]].min().min()) - 1, 2]
ax.plot(lim, lim, color="k", lw=0.6, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Δβ theory, regional median", fontsize=FL); ax.set_ylabel("Δβ ERA5, regional median", fontsize=FL)
ax.tick_params(labelsize=FS); ax.set_title("f)", loc="left", fontsize=FT, fontweight="bold")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=col["land"], lw=6, alpha=0.5, label="land"), Line2D([], [], color=col["ocean"], lw=6, alpha=0.5, label="ocean"),
     Line2D([], [], marker="D", mfc="white", mec="k", ls="none", label="theory (median)")]
axs[0, 0].legend(handles=h, fontsize=FS - 1, frameon=False, loc="upper right")
h = [Line2D([], [], marker=mk[n], ls="none", mfc="grey", mec="k", ms=8, label=n) for n in var]
ax.legend(handles=h, fontsize=FS - 2, frameon=False, loc="upper left")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"figs_ts/regional_sensitivity.{e}", dpi=200)
print("done")
