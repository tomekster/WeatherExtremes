"""Why is the ERA5 trend beta larger than the Gaussian theory of App. B? Test three candidate explanations on many points.

Points: 200 most Vienna-like grid points in (alpha, sigma, rho) (scaled by global std, >= 250 km apart, >= 500 km from
Vienna) and 200 area-weighted random grid points. Settings as Fig. 7 baseline: PERC 95, POOL 5, AGG 1, REF 1961-1990,
in-base bootstrap, seasonal cycle removed, OLS over 1961-2020, extremes per decade.
For each point:
  beta_era5  the real series through ExceedancesCalculator (same code as the synthetic sweeps)
  theory variants of E[N_y] (all with the finite-sample threshold p~ of App. B, thresholds from the REF years):
    G      Gaussian noise, constant sigma, linear warming                  (= App. B theory)
    S      + seasonally varying sigma_d (31-day smoothed per-DOY std)
    Q      + non-linear warming: quadratic fit to the annual-mean anomalies instead of the linear trend
    E      + empirical (non-Gaussian) distribution of the standardised residuals instead of Gaussian
    SQE    all three together
Covariates: skewness of the residuals, seasonal range of sigma (max/min of sigma_d), warming acceleration
(change of the quadratic fit's slope between 1961-1990 and 1991-2020, C/decade).
Writes ~/claude_exp/explain_era5_excess.csv and prints a summary. Run from ~/phd/WeatherExtremes2, PYTHONPATH=~/claude_exp.
"""
import sys, numpy as np, pandas as pd, xarray as xr
from scipy.special import ndtr, ndtri
from scipy.stats import skew as sp_skew
from common import ols_slope, simulate_counts
from scripts.load_vienna_data import open_t2max_celsius, select_point_subset
from src.synthetic_vienna.exceedances import ExceedancesCalculator

N_SIM, N_RAND = 200, 200
PERC, POOL, REF = 0.95, 5, "1961-1990"
DEC = 10; YEARS = np.arange(1961, 2021); REFR = slice(0, 30)
rng = np.random.default_rng(0)
ds = open_t2max_celsius(); ec = ExceedancesCalculator()
st = xr.open_zarr("/home/tsternal/claude_exp/gpu_trends/tmax_stats.zarr")[["alpha", "sigma", "rho"]].load()
A = st.alpha.values / 10; S = st.sigma.values; R = st.rho.values
lat, lon = st.latitude.values, st.longitude.values
LA, LO = np.meshgrid(lat, lon, indexing="ij")
ok = np.isfinite(A) & np.isfinite(S) & np.isfinite(R) & (np.abs(LA) < 89.9)
sd = [np.nanstd(x[ok]) for x in (A, S, R)]
A0, S0, R0 = 0.0357, 4.513, 0.763


def gc_km(la1, lo1, la2, lo2):
    p1, p2, dl = np.deg2rad(la1), np.deg2rad(la2), np.deg2rad(lo2 - lo1)
    return 6371 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))


d = np.sqrt(((A - A0) / sd[0]) ** 2 + ((S - S0) / sd[1]) ** 2 + ((R - R0) / sd[2]) ** 2)
d = np.where(ok & (gc_km(LA, LO, 48.25, 16.5) >= 500), d, np.inf)
picks = []
for f in np.argsort(d, axis=None):
    i, j = np.unravel_index(f, d.shape)
    if all(gc_km(lat[i], lon[j], lat[a], lon[b]) >= 250 for a, b, _ in picks):
        picks.append((i, j, "vienna_like"))
    if len(picks) == N_SIM: break
w = (np.cos(np.deg2rad(LA)) * ok).ravel(); w = w / w.sum()
for f in rng.choice(w.size, N_RAND, replace=False, p=w):
    i, j = np.unravel_index(f, d.shape); picks.append((i, j, "random"))

p_t = 1 - ((1 - PERC) + (2 * PERC - 1) / (30 * POOL + 1))


def harm3_clim(ref):                                   # (30, 365) -> (365,)
    t = np.arange(365) * 2 * np.pi / 365
    H = np.stack([np.ones(365)] + [f(k * t) for k in (1, 2, 3) for f in (np.sin, np.cos)], 1)
    return H @ np.linalg.lstsq(H, ref.mean(0), rcond=None)[0]


def smooth_circ(x, w=31):
    k = np.ones(w) / w; xx = np.concatenate([x[-w:], x, x[:w]])
    return np.convolve(xx, k, "same")[w:-w]


def expected_beta(shift, sig_d, cdf):
    """shift (60,) mean anomaly per year; sig_d (365,); cdf(z) of standardised residual. Thresholds per DOY from
    the REF years at p~ (bisection in standardised units), E[N_y] summed over DOY, OLS slope per decade."""
    s_ref = shift[REFR]
    z = shift[None, :] / sig_d[:, None]                # (365, 60)
    lo, hi = np.full(365, -10.0), np.full(365, 10.0)
    for _ in range(50):
        u = (lo + hi) / 2
        f = (1 - cdf(u[:, None] - s_ref[None, :] / sig_d[:, None])).mean(1) - (1 - p_t)
        lo, hi = np.where(f > 0, u, lo), np.where(f > 0, hi, u)
    u = (lo + hi) / 2
    EN = (1 - cdf(u[:, None] - z)).sum(0)
    return DEC * ols_slope(EN)


rows = []
for n, (i, j, kind) in enumerate(picks):
    v = select_point_subset(ds, float(lat[i]), float(lon[j])).load()
    y = v["daily_max_2m_temperature"].values
    if not np.all(np.isfinite(y)): continue
    Y = y.reshape(60, 365)
    b_era5 = DEC * ols_slope(simulate_counts(v, None, ec, y, PERC, POOL, 1, REF, True, True))
    x = Y - harm3_clim(Y[REFR])                         # anomalies (60, 365)
    t = (YEARS[:, None] + np.arange(365)[None, :] / 365).ravel()
    alpha, a0 = np.polyfit(t, x.ravel(), 1)
    ann = x.mean(1); qc = np.polyfit(YEARS - 1990.5, ann, 2)
    lin_shift = alpha * (YEARS - 1975.5)                # relative to the REF centre
    quad = np.polyval(qc, YEARS - 1990.5); quad_shift = quad - quad[REFR].mean()
    accel = 10 * 2 * qc[0] * 30                     # warming-rate change 1975.5 -> 2005.5, C/decade

    e_lin = x - (a0 + alpha * t.reshape(60, 365))
    e_quad = x - quad[:, None]
    sig_c = np.full(365, e_lin.std())
    sig_d = np.sqrt(smooth_circ((e_lin ** 2).mean(0)))
    zs = np.sort((e_quad / np.sqrt(smooth_circ((e_quad ** 2).mean(0)))[None, :]).ravel())
    z1 = np.sort((e_lin / sig_c[None, :]).ravel())
    emp_s = lambda q: np.searchsorted(zs, q, side="right") / zs.size
    emp_1 = lambda q: np.searchsorted(z1, q, side="right") / z1.size
    G = expected_beta(lin_shift, sig_c, ndtr)
    Sv = expected_beta(lin_shift, sig_d, ndtr)
    Qv = expected_beta(quad_shift, sig_c, ndtr)
    Ev = expected_beta(lin_shift, sig_c, emp_1)
    ALL = expected_beta(quad_shift, np.sqrt(smooth_circ((e_quad ** 2).mean(0))), emp_s)
    rho = np.corrcoef(e_lin.ravel()[:-1], e_lin.ravel()[1:])[0, 1]
    rows.append(dict(kind=kind, lat=float(lat[i]), lon=float(lon[j]), alpha_dec=10 * alpha, sigma=sig_c[0], rho=rho,
                     skew=float(sp_skew(e_lin.ravel())), sig_range=float(sig_d.max() / sig_d.min()), accel_dec=accel,
                     beta_era5=b_era5, G=G, S=Sv, Q=Qv, E=Ev, SQE=ALL))
    if n % 20 == 0:
        print(n, rows[-1], flush=True)

df = pd.DataFrame(rows); df.to_csv("/home/tsternal/claude_exp/explain_era5_excess.csv", index=False)
for kind, g in [("vienna_like", df[df.kind == "vienna_like"]), ("random", df[df.kind == "random"]), ("all", df)]:
    print(f"\n=== {kind}: n={len(g)}; ERA5 beta mean {g.beta_era5.mean():.2f}")
    for m in ("G", "S", "Q", "E", "SQE"):
        r = g.beta_era5 - g[m]
        print(f"  {m:4s} mean pred {g[m].mean():6.2f}  bias (ERA5-model) {r.mean():+.2f}  RMS {np.sqrt((r ** 2).mean()):.2f}  "
              f"corr(ERA5, model) {np.corrcoef(g.beta_era5, g[m])[0, 1]:.3f}")
    r = g.beta_era5 - g.G
    for c in ("skew", "sig_range", "accel_dec", "alpha_dec", "sigma", "rho"):
        print(f"  corr(ERA5 - G, {c}) = {np.corrcoef(r, g[c])[0, 1]:+.2f}")
    X = np.column_stack([np.ones(len(g)), g["skew"], g.sig_range, g.accel_dec])
    coef, *_ = np.linalg.lstsq(X, r, rcond=None); res = r - X @ coef
    print(f"  OLS (ERA5 - G) ~ skew + sig_range + accel: coef {np.round(coef, 2)}, R2 {1 - res.var() / r.var():.2f}")
