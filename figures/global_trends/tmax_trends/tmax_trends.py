"""Global trends of ERA5 daily-max 2m temperature (annual and seasonal means), OLS and Theil-Sen, plus a check
against the station-based HadGHCND grid. Grid convention: lat = -90 + 0.25*row, lon = -180 + 0.25*col.
Usage: python tmax_trends.py ERA5_ZARR HADGHCND_ZARR OUTDIR
Writes OUTDIR/{era5_tmax_means.zarr (yearly means), tmax_trends.nc, hadghcnd_vs_era5.nc}."""
import os, sys, time, numpy as np, torch, xarray as xr
from scipy import stats

src_path, had_path, out = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
Y0, Y1 = 1961, 2020
YEARS = np.arange(Y0, Y1 + 1)
# day-of-year slices in the noleap calendar; DJF uses Jan, Feb and Dec of the same calendar year
DOY = dict(annual=np.arange(365), DJF=np.r_[0:59, 334:365], MAM=np.arange(59, 151), JJA=np.arange(151, 243), SON=np.arange(243, 334))
PERIODS = {"1961-2020": (1961, 2020), "1979-2020": (1979, 2020), "1961-2014": (1961, 2014)}
dev = torch.device("cuda")

# ---- 1) yearly / seasonal means of ERA5 Tmax, band by band ----
means_path = os.path.join(out, "era5_tmax_means.zarr")
src = xr.open_zarr(src_path)["daily_max_2m_temperature"]
nlat, nlon = src.sizes["latitude"], src.sizes["longitude"]
LAT = -90 + 0.25 * np.arange(nlat); LON = -180 + 0.25 * np.arange(nlon)
if not os.path.exists(means_path):
    M = np.empty((len(DOY), len(YEARS), nlat, nlon), np.float32)
    t0 = time.perf_counter(); rows = 8
    for i in range(0, nlat, rows):
        j = min(i + rows, nlat)
        da = src.isel(latitude=slice(i, j)).sel(time=slice(f"{Y0}-01-01", f"{Y1}-12-31")).convert_calendar("noleap").load()
        a = (da.values - 273.15).reshape(len(YEARS), 365, j - i, nlon)
        assert not np.isnan(a).any(), f"NaN in band {i}"
        for k, d in enumerate(DOY.values()):
            M[k, :, i:j] = a[:, d].mean(1)
        if i % 80 == 0: print(f"means: rows {i}-{j} done, {time.perf_counter()-t0:.0f} s", flush=True)
    xr.Dataset({"tmax": (("season", "year", "latitude", "longitude"), M)},
               coords={"season": list(DOY), "year": YEARS, "latitude": LAT, "longitude": LON}
               ).to_zarr(means_path, mode="w")
    del M
means = xr.open_zarr(means_path)["tmax"]

# ---- 2) trends on the GPU ----
def trend_stats(y, yrs):
    """y (B, n) float64 tensor, yrs (n,). OLS slope, AR(1)-adjusted two-sided p (Santer et al. 2000), Theil-Sen slope,
    and Mann-Kendall-based 95% CI of the Theil-Sen slope (Sen 1968, no tie/serial-correlation correction)."""
    n = yrs.numel(); t = yrs - yrs.mean(); stt = (t * t).sum()
    b = (y * t).sum(-1) / stt
    res = y - y.mean(-1, keepdim=True) - b[:, None] * t
    r1 = (res[:, 1:] * res[:, :-1]).sum(-1) / (res * res).sum(-1)
    neff = (n * (1 - r1) / (1 + r1)).clamp(min=3, max=n)
    se = torch.sqrt((res ** 2).sum(-1) / (neff - 2) / stt)
    tstat = (b / se).cpu().numpy(); p = 2 * stats.t.sf(np.abs(tstat), (neff - 2).cpu().numpy())
    i, j = torch.triu_indices(n, n, 1, device=y.device)
    s = torch.sort((y[:, j] - y[:, i]) / (yrs[j] - yrs[i]), dim=-1).values; m = s.shape[-1]
    ts = s[:, m // 2] if m % 2 else 0.5 * (s[:, m // 2 - 1] + s[:, m // 2])
    C = 1.96 * np.sqrt(n * (n - 1) * (2 * n + 5) / 18)
    lo_i, hi_i = int(np.floor((m - C) / 2)), int(np.ceil((m + C) / 2))
    return b.cpu().numpy(), p, ts.cpu().numpy(), s[:, max(lo_i, 0)].cpu().numpy(), s[:, min(hi_i, m - 1)].cpu().numpy(), r1.cpu().numpy()

VARS = ("ols", "p_ols", "ts", "ts_lo", "ts_hi", "r1")
T = {v: np.empty((len(PERIODS), len(DOY), nlat, nlon), np.float32) for v in VARS}
t0 = time.perf_counter()
for si, s in enumerate(DOY):
    A = means.sel(season=s).values                                   # (ny, nlat, nlon)
    for pi, (a0, a1) in enumerate(PERIODS.values()):
        sel = (YEARS >= a0) & (YEARS <= a1); yrs = torch.tensor(YEARS[sel], dtype=torch.float64, device=dev)
        Y = A[sel].reshape(sel.sum(), -1).T                          # (P, n)
        for k in range(0, Y.shape[0], 65536):
            r = trend_stats(torch.from_numpy(Y[k:k + 65536]).to(dev, torch.float64), yrs)
            for v, x in zip(VARS, r): T[v][pi, si].reshape(-1)[k:k + 65536] = x
    print(f"trends: {s} done, {time.perf_counter()-t0:.0f} s", flush=True)
tr = xr.Dataset({v: (("period", "season", "latitude", "longitude"), T[v] * (10 if v in ("ols", "ts", "ts_lo", "ts_hi") else 1))
                 for v in VARS}, coords={"period": list(PERIODS), "season": list(DOY), "latitude": LAT, "longitude": LON})
for v in ("ols", "ts", "ts_lo", "ts_hi"): tr[v].attrs["units"] = "degC per decade"
tr["p_ols"].attrs["long_name"] = "two-sided p of OLS slope, AR(1)-adjusted effective sample size"
tr.attrs["note"] = "ERA5 daily-max 2m temperature, noleap calendar; DJF = Jan+Feb+Dec of the same year"
tr.to_netcdf(os.path.join(out, "tmax_trends.nc"))

# ---- 3) HadGHCND (stations, gridded 2.5 x 3.75 deg) vs ERA5 box means, 1961-2014 ----
had = xr.open_zarr(had_path)["temperature_2m_max"].sel(time=slice("1961-01-01", "2014-12-31"))
had = had.assign_coords(longitude=((had.longitude + 180) % 360) - 180).sortby("longitude").sortby("latitude")
hy = had.groupby("time.year")
valid_days = hy.count("time").compute()                              # days with data per year
hmean = hy.mean("time").compute()
# season means for HadGHCND (same DJF convention)
mon = had["time.month"]
SEAS_M = dict(annual=list(range(1, 13)), DJF=[12, 1, 2], MAM=[3, 4, 5], JJA=[6, 7, 8], SON=[9, 10, 11])
hy_s = {}
for s, ms in SEAS_M.items():
    h = had.where(mon.isin(ms))
    g = h.groupby("time.year"); cnt = g.count("time").compute(); tot = h["time"].where(mon.isin(ms)).groupby("time.year").count()
    mm = g.mean("time").compute()
    hy_s[s] = mm.where(cnt >= 0.8 * tot)                             # year valid if >= 80% of its days present
yrs_h = np.arange(1961, 2015); hla, hlo = hmean.latitude.values, hmean.longitude.values
out_h = {k: np.full((len(DOY), len(hla), len(hlo)), np.nan, np.float32) for k in ("had_ols", "had_ts", "had_p", "era_ols", "era_ts", "era_p", "n_years")}
E = means.sel(year=slice(1961, 2014))
for si, s in enumerate(DOY):
    H = hy_s[s].values                                               # (ny, la, lo)
    Es = E.sel(season=s).load()
    for a, la in enumerate(hla):
        for b_, lo in enumerate(hlo):
            yv = H[:, a, b_]; ok = np.isfinite(yv)
            if ok.sum() < 0.9 * len(yrs_h): continue                 # need >= 90% of the years
            box = Es.sel(latitude=slice(la - 1.25, la + 1.25 - 1e-6), longitude=slice(lo - 1.875, lo + 1.875 - 1e-6))
            if box.sizes["latitude"] == 0 or box.sizes["longitude"] == 0: continue
            w = np.cos(np.deg2rad(box.latitude.values))[:, None]
            ev = (box.values * w).sum((1, 2)) / (w.sum() * box.sizes["longitude"])
            yy = torch.tensor(yrs_h[ok], dtype=torch.float64, device=dev)
            rh = trend_stats(torch.tensor(yv[ok][None], dtype=torch.float64, device=dev), yy)
            re = trend_stats(torch.tensor(ev[ok][None], dtype=torch.float64, device=dev), yy)
            out_h["had_ols"][si, a, b_], out_h["had_p"][si, a, b_], out_h["had_ts"][si, a, b_] = 10 * rh[0][0], rh[1][0], 10 * rh[2][0]
            out_h["era_ols"][si, a, b_], out_h["era_p"][si, a, b_], out_h["era_ts"][si, a, b_] = 10 * re[0][0], re[1][0], 10 * re[2][0]
            out_h["n_years"][si, a, b_] = ok.sum()
    print(f"hadghcnd: {s} done", flush=True)
xr.Dataset({k: (("season", "latitude", "longitude"), v) for k, v in out_h.items()},
           coords={"season": list(DOY), "latitude": hla, "longitude": hlo}).to_netcdf(os.path.join(out, "hadghcnd_vs_era5.nc"))
print("finished")
