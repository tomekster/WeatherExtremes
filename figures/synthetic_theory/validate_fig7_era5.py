"""Check Fig. 7 (synthetic Vienna sweeps) against real ERA5 grid points with similar fitted parameters.

Parameters per grid point come from tmax_stats.zarr (alpha: OLS trend of daily anomalies, sigma: std and rho: lag-1
autocorrelation of the detrended anomalies, 3-harmonic REF seasonal cycle), which reproduces the Vienna model fit
(alpha 0.357 C/decade, sigma 4.50 C, rho 0.767 vs 0.357 / 4.51 / 0.763).
Similarity: Euclidean distance of (alpha, sigma, rho) after dividing each by its global std. Candidates must be
>= 1000 km from Vienna (task 1 only) and >= 500 km from each other, so that the list is not one cluster of neighbours.
ERA5 beta: the actual Tmax series of each point run through the same ExceedancesCalculator as the synthetic sweeps
(in-base bootstrap + seasonal-cycle removal, as in Fig. 7), OLS slope of yearly counts, extremes per decade.
Model prediction: (i) theory at the Fig. 7 panel point (finite-sample, App. B), (ii) theory with the point's own
fitted model (TemperatureModel fit, 3 harmonics + trend + AR(1)), plus the counts-only sd of a single realisation.
Run from ~/phd/WeatherExtremes2 with PYTHONPATH=~/claude_exp.
"""
import numpy as np, xarray as xr
from scipy.special import ndtr, ndtri
from scipy.integrate import quad
from common import stationary_std, expected_counts, ols_slope, simulate_counts
from scripts.load_vienna_data import open_t2max_celsius, select_point_subset, VIENNA
from src.synthetic_vienna.temperature_model import TemperatureModel
from src.synthetic_vienna.exceedances import ExceedancesCalculator

DEC = 10; S_YY = 60 * (60 ** 2 - 1) / 12
ds = open_t2max_celsius(); ec = ExceedancesCalculator()
st = xr.open_zarr("/home/tsternal/claude_exp/gpu_trends/tmax_stats.zarr")[["alpha", "sigma", "rho", "skew"]].load()
A = st.alpha.values / 10; S = st.sigma.values; R = st.rho.values; SK = st.skew.values   # alpha in C/yr
lat, lon = st.latitude.values, st.longitude.values
LA, LO = np.meshgrid(lat, lon, indexing="ij")
ok = np.isfinite(A) & np.isfinite(S) & np.isfinite(R)
sd = [np.nanstd(x[ok]) for x in (A, S, R)]
print(f"global std: alpha {sd[0]*10:.3f} C/dec, sigma {sd[1]:.3f} C, rho {sd[2]:.3f}")


def gc_km(la1, lo1, la2, lo2):
    p1, p2, dl = np.deg2rad(la1), np.deg2rad(la2), np.deg2rad(lo2 - lo1)
    return 6371 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))


def nearest(alpha, sigma, rho, k, exclude_km_from=None, sep_km=500):
    d = np.sqrt(((A - alpha) / sd[0]) ** 2 + ((S - sigma) / sd[1]) ** 2 + ((R - rho) / sd[2]) ** 2)
    d = np.where(ok, d, np.inf)
    if exclude_km_from is not None:
        d = np.where(gc_km(LA, LO, *exclude_km_from) < 1000, np.inf, d)
    order = np.argsort(d, axis=None); picks = []
    for f in order:
        i, j = np.unravel_index(f, d.shape)
        if not np.isfinite(d[i, j]): break
        if all(gc_km(lat[i], lon[j], lat[a], lon[b]) >= sep_km for a, b, _ in picks):
            picks.append((i, j, d[i, j]))
        if len(picks) == k: break
    return picks


def p_tilde(p, pool):
    return 1 - ((1 - p) + (2 * p - 1) / (30 * pool + 1))


def agg_acf(rho, agg, kmax=364):
    i = np.arange(agg); lag = np.arange(1, kmax + 1)[:, None, None] + i[None, :, None] - i[None, None, :]
    return (rho ** np.abs(lag)).sum((1, 2)) / (rho ** np.abs(i[:, None] - i[None, :])).sum()


def sd_counts(rho, perc, pool, agg):
    u = ndtri(p_tilde(perc, pool)); pi = ndtr(-u); r = agg_acf(rho, agg); k = np.arange(1, 365)
    C = np.array([quad(lambda s: np.exp(-u ** 2 / (1 + s)) / (2 * np.pi * np.sqrt(1 - s ** 2)), 0, rk)[0] for rk in r])
    D = 1 + 2 / (pi * (1 - pi)) * np.sum((1 - k / 365) * C)
    return DEC * np.sqrt(365 * pi * (1 - pi) * D / S_YY)


def point_eval(i, j, cfg):
    v = select_point_subset(ds, float(lat[i]), float(lon[j])).load()
    y = v["daily_max_2m_temperature"].values
    m = TemperatureModel(); m.fit(y, with_autocorrelation=True)
    a, s, r = m.model_params.trend, stationary_std(m), m.model_params.ar_coeffs[0]
    b_era5 = DEC * ols_slope(simulate_counts(v, m, ec, y, cfg["perc"], cfg["pool"], cfg["agg"], cfg["ref"], True, True))
    b_own = DEC * ols_slope(expected_counts(m, a, s, r, p_tilde(cfg["perc"], cfg["pool"]), cfg["pool"], cfg["agg"], cfg["ref"], True))
    return dict(lat=float(lat[i]), lon=float(lon[j]), alpha=a * 10, sigma=s, rho=r, skew=float(SK[i, j]),
                beta_era5=b_era5, beta_theory_own=b_own, sd=sd_counts(r, cfg["perc"], cfg["pool"], cfg["agg"]))


# Vienna's own model for the panel-point theory
vv = select_point_subset(ds, VIENNA.lat, VIENNA.lon).load(); vm = TemperatureModel(); vm.fit(vv["daily_max_2m_temperature"].values, with_autocorrelation=True)
A0, S0, R0 = vm.model_params.trend, stationary_std(vm), vm.model_params.ar_coeffs[0]


def panel_theory(alpha, sigma, rho, cfg):
    return DEC * ols_slope(expected_counts(vm, alpha, sigma, rho, p_tilde(cfg["perc"], cfg["pool"]), cfg["pool"], cfg["agg"], cfg["ref"], True))


def show(title, picks, cfg, target):
    print(f"\n=== {title}\n    settings: {cfg}; target alpha={target[0]*10:.3f} C/dec, sigma={target[1]:.2f} C, rho={target[2]:.3f}; "
          f"theory at panel point {panel_theory(*target, cfg):.2f}/dec, counts-only sd {sd_counts(target[2], cfg['perc'], cfg['pool'], cfg['agg']):.2f}")
    print(f"    {'lat':>7} {'lon':>8} {'dist':>5} {'alpha/dec':>9} {'sigma':>6} {'rho':>6} {'skew':>6} {'beta_ERA5':>9} {'theory_own':>10} {'sd':>5}")
    rows = []
    for i, j, d in picks:
        e = point_eval(i, j, cfg); rows.append(e)
        print(f"    {e['lat']:7.2f} {e['lon']:8.2f} {d:5.2f} {e['alpha']:9.3f} {e['sigma']:6.2f} {e['rho']:6.3f} {e['skew']:6.2f} "
              f"{e['beta_era5']:9.2f} {e['beta_theory_own']:10.2f} {e['sd']:5.2f}")
    b = np.array([r["beta_era5"] for r in rows]); t = np.array([r["beta_theory_own"] for r in rows])
    print(f"    ERA5 beta mean {b.mean():.2f} (sd across points {b.std(ddof=1) if len(b) > 1 else 0:.2f}); mean ERA5 - own theory {np.mean(b - t):+.2f}, "
          f"RMS {np.sqrt(np.mean((b - t) ** 2)):.2f}")
    return rows


R61, R91 = "1961-1990", "1991-2020"
BASE = dict(perc=0.95, pool=5, agg=1, ref=R61)
# Task 1: Vienna itself, then the 10 most similar points >= 1000 km away
v = point_eval(*[(int(np.abs(lat - 48.25).argmin()), int(np.abs(lon - 16.5).argmin()), 0.0)][0][:2], BASE)
print(f"\nVienna (48.25N 16.50E): alpha {v['alpha']:.3f}/dec sigma {v['sigma']:.2f} rho {v['rho']:.3f}; ERA5 beta {v['beta_era5']:.2f}, theory {v['beta_theory_own']:.2f}, sd {v['sd']:.2f}")
show("Task 1: 10 points most similar to Vienna (Fig. 7 baseline settings)", nearest(A0, S0, R0, 10, exclude_km_from=(48.25, 16.5)), BASE, (A0, S0, R0))
# Task 2: one point per panel
show("(a) sigma = 3.0 C, alpha = 0.030 C/yr, PERC 95, POOL 5, AGG 1, REF 1961-90",
     nearest(0.03, 3.0, R0, 3), BASE, (0.03, 3.0, R0))
cb = dict(perc=0.95, pool=5, agg=15, ref=R61)
show("(b) rho = 0.70, alpha = 0.025 C/yr, AGG 15 d, PERC 95, POOL 5, REF 1961-90",
     nearest(0.025, S0, 0.70, 3), cb, (0.025, S0, 0.70))
cc = dict(perc=0.99, pool=5, agg=1, ref=R61)
show("(c) PERC 99, AGG 1 d, POOL 5, REF 1961-90, Vienna parameters",
     nearest(A0, S0, R0, 3, exclude_km_from=(48.25, 16.5)), cc, (A0, S0, R0))
cd = dict(perc=0.90, pool=31, agg=1, ref=R61)
show("(d) POOL 31 d, PERC 90, AGG 1 d, REF 1961-90, Vienna parameters",
     nearest(A0, S0, R0, 3, exclude_km_from=(48.25, 16.5)), cd, (A0, S0, R0))
