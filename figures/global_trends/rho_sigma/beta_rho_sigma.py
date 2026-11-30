"""How the baseline count trend beta relates to sigma, rho, alpha and alpha/sigma over all ERA5 points (cos-lat weighted).
beta  = OLS slope of yearly P90 exceedance counts, variable `ols` of variants/r6190_boot_noseas_p5q90_mk.zarr
        (REF 1961-1990, PERC 0.90, POOL 5, AGG 1, Zhang bootstrap, no seasonal-mean removal, 1961-2020), x10 -> extremes/yr per decade.
alpha (degC/decade), sigma (degC), rho from tmax_stats.zarr. Theory: beta = 365 * phi(z_0.9) * alpha/sigma  (alpha per decade).
Usage: python beta_rho_sigma.py"""
import os, numpy as np, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import norm as N
import cartopy.crs as ccrs
H = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(H, "..")
T = xr.open_zarr(os.path.join(G, "tmax_stats.zarr"), consolidated=False)[["rho", "sigma", "alpha"]].load()
C = xr.open_zarr(os.path.join(G, "variants/r6190_boot_noseas_p5q90_mk.zarr"), consolidated=False).isel(seas=0, pool=0, perc=0)
assert C.ols.shape == T.rho.shape and (C.latitude.values == np.arange(721)).all() and (C.longitude.values == np.arange(1440)).all()
assert np.allclose(T.latitude.values, -90 + 0.25 * np.arange(721)) and np.allclose(T.longitude.values, -180 + 0.25 * np.arange(1440))
lat, lon = T.latitude.values, T.longitude.values            # both stores index the same source rows/cols
beta = C.ols.values.astype(float) * 10
rho, sig, alpha = (T[v].values.astype(float) for v in ("rho", "sigma", "alpha"))
snr = alpha / sig
W = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
m = xr.open_zarr(os.path.expanduser("~/claude_exp/global_minmax/lsm.zarr"), consolidated=False).land_sea_mask.load()
m = m.assign_coords(longitude=((m.longitude + 180) % 360) - 180).sortby(["latitude", "longitude"]).reindex(latitude=lat, longitude=lon, method="nearest", tolerance=0.01)
LAND = m.values > 0.5
iv, jv = int(np.abs(lat - 48.21).argmin()), int(np.abs(lon - 16.37).argmin())
K = 365 * N.pdf(N.ppf(0.90))
VNORM = TwoSlopeNorm(vcenter=0, vmin=-15, vmax=60)          # fixed trend-map scale
print(f"Vienna: beta {beta[iv, jv]:.2f} /decade, alpha {alpha[iv, jv]:.3f} C/decade, sigma {sig[iv, jv]:.3f}, rho {rho[iv, jv]:.3f}, theory {K * snr[iv, jv]:.2f}")

def wcorr(a, b, w):
    am, bm = np.average(a, weights=w), np.average(b, weights=w)
    return np.average((a - am) * (b - bm), weights=w) / np.sqrt(np.average((a - am) ** 2, weights=w) * np.average((b - bm) ** 2, weights=w))
def wrank(a, w):
    o = np.argsort(a, kind="stable"); c = np.cumsum(w[o]); r = np.empty_like(c); r[o] = c - w[o] / 2; return r
def resid(y, X, w):
    X = np.column_stack([np.ones(len(y))] + X); sw = np.sqrt(w)
    return y - X @ np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
def wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, c[-1] / 2)]

masks = {"globe": np.ones_like(LAND), "land": LAND}
print(f"\n{'':10s}{'Pearson':>10s}{'Spearman':>10s}   (area-weighted; beta = OLS, extremes/yr per decade)")
for name, mk in masks.items():
    ok = mk & np.isfinite(beta) & np.isfinite(snr) & np.isfinite(rho)
    b, w = beta[ok], W[ok]; br = wrank(b, w)
    print(f"[{name}] n = {ok.sum()}, median beta {wmedian(b, w):.2f}, area with beta<0 {np.average(b < 0, weights=w):.3f}")
    for lab, x in (("sigma", sig[ok]), ("rho", rho[ok]), ("alpha", alpha[ok]), ("alpha/sig", snr[ok])):
        print(f"  beta~{lab:10s}{wcorr(b, x, w):+10.3f}{wcorr(br, wrank(x, w), w):+10.3f}")
    s, r = snr[ok], rho[ok]; sr, rr = wrank(s, w), wrank(r, w)
    print(f"  beta~rho | alpha/sig   {wcorr(resid(b, [s], w), r, w):+.3f} (Pearson, linear fit on alpha/sig)   "
          f"{wcorr(resid(br, [sr], w), resid(rr, [sr], w), w):+.3f} (Spearman)")
    print(f"  beta~sigma | alpha/sig {wcorr(resid(b, [s], w), sig[ok], w):+.3f} (Pearson)   "
          f"{wcorr(resid(br, [sr], w), resid(wrank(sig[ok], w), [sr], w), w):+.3f} (Spearman)")
    lin = np.average(b * s, weights=w) / np.average(s * s, weights=w)
    print(f"  fitted beta/(alpha/sig) through origin {lin:.1f} vs theory 365*phi(z0.9) = {K:.1f};  "
          f"R2 of theory curve {1 - np.average((b - K * s) ** 2, weights=w) / np.average((b - np.average(b, weights=w)) ** 2, weights=w):.3f}")

def save(fig, n):
    for e in ("png", "pdf"): fig.savefig(os.path.join(H, f"{n}.{e}"), dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote", n)

# a. median beta on the (rho, sigma) plane
RB, SB = np.linspace(0, 1, 61), np.linspace(0, 9, 61)
for name, mk in masks.items():
    ok = mk & np.isfinite(beta); r, s, b, w = rho[ok], sig[ok], beta[ok], W[ok]
    ir = np.clip(np.digitize(r, RB) - 1, 0, 59); js = np.clip(np.digitize(s, SB) - 1, 0, 59); bid = ir * 60 + js
    o = np.lexsort((b, bid)); bid_s, b_s, w_s = bid[o], b[o], w[o]
    cw = np.cumsum(w_s); start = np.r_[0, np.flatnonzero(np.diff(bid_s)) + 1]; ids = bid_s[start]
    tot = np.add.reduceat(w_s, start); base = cw[start] - w_s[start]
    med = b_s[np.minimum(np.searchsorted(cw, base + tot / 2), len(b_s) - 1)]
    M = np.full(3600, np.nan); A = np.zeros(3600); M[ids] = med; A[ids] = tot
    A = A.reshape(60, 60) / w.sum(); M = M.reshape(60, 60); M[A < 1e-5] = np.nan
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.pcolormesh(RB, SB, M.T, cmap="RdBu_r", norm=VNORM, rasterized=True)
    rc, sc = (RB[:-1] + RB[1:]) / 2, (SB[:-1] + SB[1:]) / 2
    cs = ax.contour(rc, sc, np.log10(np.maximum(A.T, 1e-12)), levels=[-4, -3, -2.5, -2], colors="k", linewidths=0.6)
    ax.clabel(cs, fmt=lambda v: f"10^{v:g}" if v == int(v) else f"10^{v:g}", fontsize=7)
    ax.plot(rho[iv, jv], sig[iv, jv], "*", color="gold", mec="k", ms=15)
    ax.annotate("Vienna", (rho[iv, jv], sig[iv, jv]), xytext=(8, 6), textcoords="offset points", fontweight="bold")
    fig.colorbar(im, ax=ax, extend="both", label="median β (extremes/yr per decade, OLS, P90)")
    ax.set_xlabel("ρ (lag-1 autocorrelation)"); ax.set_ylabel("σ (°C)"); ax.set_xlim(0.1, 1)
    ax.set_title(f"{'Globe' if name == 'globe' else 'Land'}: β is largest where σ is small (contours: area share per bin)", fontsize=10)
    save(fig, f"beta_on_rho_sigma_{name}")

# b. beta vs alpha/sigma, hexbins coloured by area-weighted mean rho
for name, mk in masks.items():
    ok = mk & np.isfinite(beta) & np.isfinite(snr); x, y, r, w = snr[ok], beta[ok], rho[ok], W[ok]
    xl = np.quantile(x, [0.0005, 0.9995]); yl = np.quantile(y, [0.0005, 0.9995])
    kw = dict(gridsize=110, extent=(*xl, *yl), mincnt=1, reduce_C_function=np.sum)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    hw = ax.hexbin(x, y, C=w, **kw); aw = hw.get_array().copy(); hw.remove()
    hb = ax.hexbin(x, y, C=w * r, cmap="viridis", vmin=0.4, vmax=0.95, linewidths=0, **kw); hb.set_array(hb.get_array() / aw)
    xx = np.linspace(*xl, 50); ax.plot(xx, K * xx, "r-", lw=1.5, label=f"theory 365·φ(z₀.₉)·α/σ = {K:.0f}·α/σ")
    ax.plot(snr[iv, jv], beta[iv, jv], "*", color="gold", mec="k", ms=15, label="Vienna")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.legend(frameon=False, loc="upper left")
    fig.colorbar(hb, ax=ax, extend="both", label="area-weighted mean ρ in hexbin")
    ax.set_xlabel("α/σ (per decade)"); ax.set_ylabel("β (extremes/yr per decade)")
    ax.set_title(f"{'Globe' if name == 'globe' else 'Land'}: β rises with α/σ; at equal α/σ, high-ρ points have smaller β", fontsize=10)
    save(fig, f"beta_vs_snr_{name}")

# c. map of beta
fig = plt.figure(figsize=(10, 5.2)); ax = fig.add_subplot(projection=ccrs.Robinson())
im = ax.pcolormesh(lon, lat, beta, transform=ccrs.PlateCarree(), cmap="RdBu_r", norm=VNORM, rasterized=True, shading="nearest")
ax.coastlines(lw=0.4); ax.set_global(); ax.plot(16.37, 48.21, "k+", ms=7, mew=1.2, transform=ccrs.PlateCarree())
fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04, extend="both", label="β (extremes/yr per decade), OLS, P90")
ax.set_title("Hot-day count trends β are largest over the tropical oceans"); save(fig, "map_beta")
