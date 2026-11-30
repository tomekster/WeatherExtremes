"""Maps and (area-weighted) distributions of the per-grid-point noise parameters of ERA5 daily Tmax:
rho (lag-1 autocorrelation) and sigma (std, degC) of detrended, deseasonalised daily anomalies 1961-2020,
read from tmax_stats.zarr (written by tmax_stats.py).
Usage: python plot_rho_sigma.py [--stats ZARR] [--lsm ZARR] [--out DIR]"""
import argparse, os, numpy as np, xarray as xr, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--stats", default=os.path.join(HERE, "..", "tmax_stats.zarr"))
ap.add_argument("--lsm", default=os.path.expanduser("~/claude_exp/global_minmax/lsm.zarr"))
ap.add_argument("--out", default=HERE)
a = ap.parse_args()
VIENNA = (48.21, 16.37)

ds = xr.open_zarr(a.stats, consolidated=False)[["rho", "sigma"]].load()
lat, lon = ds.latitude.values, ds.longitude.values
rho, sig = ds.rho.values.astype(float), ds.sigma.values.astype(float)
W = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], rho.shape)
iv, jv = int(np.abs(lat - VIENNA[0]).argmin()), int(np.abs(lon - VIENNA[1]).argmin())
vien = dict(lat=lat[iv], lon=lon[jv], rho=rho[iv, jv], sigma=sig[iv, jv])

land = None
if os.path.exists(a.lsm):
    m = xr.open_zarr(a.lsm, consolidated=False).land_sea_mask.load()
    m = m.assign_coords(longitude=((m.longitude + 180) % 360) - 180).sortby(["latitude", "longitude"])
    m = m.reindex(latitude=lat, longitude=lon, method="nearest", tolerance=0.01)
    assert not np.isnan(m.values).any()
    land = m.values > 0.5

def wq(x, w, qs):
    ok = np.isfinite(x); x, w = x[ok], w[ok]; o = np.argsort(x); x, c = x[o], np.cumsum(w[o])
    return [float(np.interp(q * c[-1], c, x)) for q in qs]

def stats(mask, name):
    out = {}
    for n, x in (("rho", rho), ("sigma", sig)):
        p5, p50, p95 = wq(x[mask], W[mask], [0.05, 0.5, 0.95]); out[n] = (p5, p50, p95)
        print(f"{name:6s} {n:5s}: median {p50:.3f}  p5 {p5:.3f}  p95 {p95:.3f}  (area-weighted)")
    return out

def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(os.path.join(a.out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote", name)

# ---------- maps ----------
try:
    import cartopy.crs as ccrs
    def gmap(z, title, cmap, vmin, vmax, label, name):
        fig = plt.figure(figsize=(10, 5.2)); ax = fig.add_subplot(projection=ccrs.Robinson())
        im = ax.pcolormesh(lon, lat, z, transform=ccrs.PlateCarree(), cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True, shading="nearest")
        try: ax.coastlines(lw=0.4)
        except Exception as e: print("coastlines failed:", e)
        ax.set_global(); ax.plot(VIENNA[1], VIENNA[0], "k+", ms=7, mew=1.2, transform=ccrs.PlateCarree())
        fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04, label=label, extend="both")
        ax.set_title(title); save(fig, name)
except ImportError:
    def gmap(z, title, cmap, vmin, vmax, label, name):
        fig, ax = plt.subplots(figsize=(10, 5.2))
        im = ax.imshow(z, origin="lower", extent=[-180, 180, -90, 90], cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.plot(VIENNA[1], VIENNA[0], "k+")
        fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, label=label, extend="both"); ax.set_title(title); save(fig, name)

g = stats(np.ones_like(rho, bool), "globe")
gl = stats(land, "land") if land is not None else None
print(f"Vienna grid point ({vien['lat']:.2f}N, {vien['lon']:.2f}E): sigma {vien['sigma']:.3f} degC, rho {vien['rho']:.3f}")

r_lo, r_hi = wq(rho, W, [0.005, 0.995]); s_lo, s_hi = 0.0, wq(sig, W, [0.995])[0]
gmap(rho, "Day-to-day persistence of Tmax anomalies (lag-1 autocorrelation ρ)", "viridis",
     round(r_lo, 1), 1.0, "ρ (lag-1 autocorrelation)", "map_rho")
gmap(sig, "Tmax anomaly variability σ is largest over mid/high-latitude land", "magma_r",
     s_lo, np.ceil(s_hi), "σ (°C)", "map_sigma")

# ---------- joint + marginal histograms ----------
RB = np.linspace(min(0.0, np.floor(np.nanmin(rho) * 20) / 20), 1.0, 121)
SB = np.linspace(0.0, np.ceil(np.nanmax(sig)), 121)

def joint(mask, tag, title):
    r, s, w = rho[mask], sig[mask], W[mask]; w = w / w.sum()
    fig = plt.figure(figsize=(7.5, 7.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[4, 1, 0.15], height_ratios=[1, 4], wspace=0.05, hspace=0.05)
    ax = fig.add_subplot(gs[1, 0]); axt = fig.add_subplot(gs[0, 0], sharex=ax); axr = fig.add_subplot(gs[1, 1], sharey=ax)
    cax = fig.add_subplot(gs[1, 2])
    H, _, _ = np.histogram2d(r, s, [RB, SB], weights=w)
    H = np.where(H > 0, H, np.nan)
    im = ax.pcolormesh(RB, SB, H.T, norm=LogNorm(vmin=np.nanmax(H) * 1e-5, vmax=np.nanmax(H)), cmap="viridis", rasterized=True)
    fig.colorbar(im, cax=cax, label="area fraction per bin")
    ax.plot(vien["rho"], vien["sigma"], marker="*", color="red", ms=13, mec="k", ls="")
    ax.annotate("Vienna", (vien["rho"], vien["sigma"]), xytext=(-45, 8), textcoords="offset points", color="red", fontweight="bold")
    ax.set_xlabel("ρ (lag-1 autocorrelation)"); ax.set_ylabel("σ (°C)")
    axt.hist(r, RB, weights=w, color="C0"); axr.hist(s, SB, weights=w, color="C1", orientation="horizontal")
    axt.axvline(vien["rho"], color="red", lw=0.8); axr.axhline(vien["sigma"], color="red", lw=0.8)
    axt.tick_params(labelbottom=False); axr.tick_params(labelleft=False)
    axt.set_ylabel("area frac."); axr.set_xlabel("area frac.")
    ax.set_xlim(RB[0], RB[-1]); ax.set_ylim(SB[0], SB[-1])
    axt.set_title(title); save(fig, f"joint_rho_sigma_{tag}")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for axx, x, b, c, lab, n in ((axs[0], r, RB, "C0", "ρ (lag-1 autocorrelation)", "rho"), (axs[1], s, SB, "C1", "σ (°C)", "sigma")):
        axx.hist(x, b, weights=w, color=c); axx.axvline(vien[n], color="red", lw=1, label="Vienna")
        p5, p50, p95 = wq(x, w, [0.05, 0.5, 0.95])
        for v, ls in ((p5, ":"), (p50, "--"), (p95, ":")): axx.axvline(v, color="k", lw=0.8, ls=ls)
        axx.set_xlabel(lab); axx.set_ylabel("area fraction")
    axs[0].legend(frameon=False)
    fig.suptitle(title + " — marginals (dashed median, dotted 5/95 %)"); fig.tight_layout(); save(fig, f"marginals_rho_sigma_{tag}")

joint(np.isfinite(rho) & np.isfinite(sig), "globe", "Global, area-weighted: ρ and σ of daily Tmax anomalies")
if land is not None:
    joint(land & np.isfinite(rho) & np.isfinite(sig), "land", "Land (lsm > 0.5), area-weighted: ρ and σ of daily Tmax anomalies")
else:
    print("no land-sea mask found -> land plots skipped")
