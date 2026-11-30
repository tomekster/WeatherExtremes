"""Check gpu_trends.mann_kendall (via compute_point_batch(mk=True), float64) against pymannkendall's
hamed_rao_modification_test applied to yearly counts from the original ExceedancesCalculator, and Sen's CI against a
plain numpy implementation (Gilbert 1987). No seasonal-cycle removal, in-base bootstrap on, REF 1961-1990.
Usage: python verify_mk.py ZARR WE2_REPO"""
import sys, math, numpy as np, torch, xarray as xr, pymannkendall as pmk
from scipy.stats import norm
sys.path.insert(0, sys.argv[2])
from src.synthetic_vienna.exceedances import ExceedancesCalculator
import gpu_trends as G
POOLS, PERCS = [5], [0.90, 0.99]
src = xr.open_zarr(sys.argv[1])["daily_max_2m_temperature"]
cells = [(48.25, 16.25), (48.25, -100.0), (0.0, 80.0), (0.0, -30.0), (31.0, 72.25), (-29.5, -71.25), (-1.75, 136.25),
         (70.0, 60.0), (-60.0, -120.0), (25.75, 34.5)]                      # (lat, lon); lat = -90 + 0.25 row
x = []
for la, lo in cells:
    i, j = int(round((la + 90) * 4)), int(round((lo + 180) * 4))
    da = src.isel(latitude=i, longitude=j).sel(time=slice("1961-01-01", "2020-12-31")).convert_calendar("noleap").load()
    x.append((da.values - 273.15).reshape(60, 365))
x = np.stack(x).astype(np.float64)
years = np.arange(1961, 2021); calc = ExceedancesCalculator()
r = G.compute_point_batch(torch.tensor(x, device="cuda"), torch.tensor(years, dtype=torch.float64, device="cuda"), 30,
                          POOLS, PERCS, 0, ref_start=0, bootstrap=True, mk=True)
worst = dict(s=0.0, var_s=0.0, p=0.0, slope=0.0, ci=0.0)
for n in range(len(x)):
    for qi, q in enumerate(PERCS):
        ex = (x[n] >= calc.compute_thresholds(x[n, :30], 5, q)).astype(float)
        ex[:30] = calc.compute_in_base_exceedance_rates(x[n, :30], x[n, :30], np.arange(30), 5, q)
        c = np.round(ex.sum(1), 3)                                         # same tie rounding as gpu_trends
        res = pmk.hamed_rao_modification_test(c)
        # Sen CI (Gilbert 1987) with the corrected variance, linear interpolation at fractional ranks
        ii, jj = np.triu_indices(60, 1); sl = np.sort((c[jj] - c[ii]) / (years[jj] - years[ii])); N = len(sl)
        C = norm.ppf(0.975) * math.sqrt(res.var_s)
        lo_r, hi_r = (N - C) / 2, (N + C) / 2 + 1
        interp = lambda rk: np.interp(min(max(rk - 1, 0), N - 1), np.arange(N), sl)
        got = {k: r[k][n, 0, qi].item() for k in ("mk_s", "mk_var_s", "mk_p", "ts", "ts_lo", "ts_hi")}
        worst["s"] = max(worst["s"], abs(got["mk_s"] - res.s))
        worst["var_s"] = max(worst["var_s"], abs(got["mk_var_s"] - res.var_s) / res.var_s)
        worst["p"] = max(worst["p"], abs(got["mk_p"] - res.p))
        worst["slope"] = max(worst["slope"], abs(got["ts"] - res.slope))
        worst["ci"] = max(worst["ci"], abs(got["ts_lo"] - interp(lo_r)), abs(got["ts_hi"] - interp(hi_r)))
        print(f"({cells[n][0]:6.2f},{cells[n][1]:7.2f}) P{q:.2f}: S {res.s:6.0f}, n/n* {r['mk_n_ns'][n, 0, qi].item():5.2f}, "
              f"p {res.p:.2e} (gpu {got['mk_p']:.2e}), TS {10 * res.slope:+6.2f} [{10 * got['ts_lo']:+6.2f}, {10 * got['ts_hi']:+6.2f}] /dec")
print("max |diff| vs pymannkendall: S %.1e, var_s (rel) %.1e, p %.1e, slope %.1e; Sen CI vs numpy %.1e" %
      (worst["s"], worst["var_s"], worst["p"], worst["slope"], worst["ci"]))
