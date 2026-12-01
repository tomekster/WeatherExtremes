"""Global OLS vs Theil-Sen trends of yearly exceedance counts, band by band on the GPU.
Writes OUT (zarr) with variables ols, ts, se (extremes/yr) and mean (extremes/yr count), dims
(seas, latitude, longitude, pool, perc); seas = 'doymean' (per-DOY REF mean) or 'harm3' (3-harmonic fit).
Resumable: finished bands are listed in OUT/../<name>.done.
ols_oob / ts_oob: the same fits on the years outside REF only. Options: --ref, --seas, --no-bootstrap.
Other variables than Tmax: --var, --scale, --offset (value = raw * scale + offset) and --min-value (wet-day cut-off).
Usage: python run_global.py ZARR OUT [--rows 4] [--batch 256] [--lat-start 0] [--lat-stop 721]"""
import argparse, os, time, numpy as np, torch, xarray as xr, dask.array as dsa
import gpu_trends as G
ap = argparse.ArgumentParser(); ap.add_argument("zarr"); ap.add_argument("out")
ap.add_argument("--rows", type=int, default=4); ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lat-start", type=int, default=0); ap.add_argument("--lat-stop", type=int, default=None)
ap.add_argument("--an", default="1961,2020"); ap.add_argument("--ref", default="1961,1990")
ap.add_argument("--seas", default="doymean,harm3", help="comma list of doymean, harm3, none (no seasonal cycle removed)")
ap.add_argument("--no-bootstrap", action="store_true", help="conventional procedure: no in-base bootstrap")
ap.add_argument("--pools", default="1,5,15,31", help="comma list of POOL (boosting) windows")
ap.add_argument("--mk", action="store_true", help="also store the Mann-Kendall / Hamed-Rao test and Sen's 95%% CI")
ap.add_argument("--percs", default="0.90,0.92,0.95,0.97,0.99", help="comma list of percentiles")
ap.add_argument("--var", default="daily_max_2m_temperature")
ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--offset", type=float, default=-273.15)  # default: K -> deg C
ap.add_argument("--min-value", type=float, default=None, help="count a day only if its (scaled) value is >= this; also stores 'dry'")
args = ap.parse_args()
POOLS, PERCS = [int(p) for p in args.pools.split(",")], [float(q) for q in args.percs.split(",")]
SEAS = {k: {"doymean": None, "harm3": 3, "none": 0}[k] for k in args.seas.split(",")}
an0, an1 = map(int, args.an.split(",")); r0, r1 = map(int, args.ref.split(","))
assert an0 <= r0 and r1 <= an1, "REF must lie inside the analysis period"
years = np.arange(an0, an1 + 1); ref_rows = slice(r0 - an0, r1 - an0 + 1)
n_ref = r1 - r0 + 1; ref_start = ref_rows.start
dev = torch.device("cuda")
src = xr.open_zarr(args.zarr)[args.var]
lat, lon = src.latitude.values, src.longitude.values
stop = args.lat_stop or len(lat)
done_file = args.out.rstrip("/") + ".done"
VARS = ("ols", "ts", "se", "mean", "ols_oob", "ts_oob") + (G.MK_KEYS if args.mk else ()) + (() if args.min_value is None else ("dry",))
if not os.path.exists(args.out):
    shape = (len(SEAS), len(lat), len(lon), len(POOLS), len(PERCS))
    chunks = (len(SEAS), args.rows, len(lon), len(POOLS), len(PERCS))
    tmpl = xr.Dataset({v: (("seas", "latitude", "longitude", "pool", "perc"),
                           dsa.full(shape, np.nan, dtype=np.float32, chunks=chunks)) for v in VARS},
                      coords={"seas": list(SEAS), "latitude": lat, "longitude": lon, "pool": POOLS, "perc": PERCS})
    tmpl.attrs.update(dict(analysis=args.an, reference=args.ref, agg=1, in_base_bootstrap="none" if args.no_bootstrap else "Zhang et al. 2005",
                           units="extremes per year (slopes) / extremes per year (mean)", source=args.zarr, variable=args.var, scale=args.scale, offset=args.offset,
                           min_value="none" if args.min_value is None else args.min_value))
    tmpl.to_zarr(args.out, compute=False, mode="w")
done = set(open(done_file).read().split()) if os.path.exists(done_file) else set()
yt = torch.tensor(years, dtype=torch.float32, device=dev)
assert args.lat_start % args.rows == 0, "--lat-start must be a multiple of --rows (chunk alignment)"
for i in range(args.lat_start, stop, args.rows):
    if str(i) in done: continue
    t0 = time.perf_counter()
    j = min(i + args.rows, len(lat))
    da = src.isel(latitude=slice(i, j)).sel(time=slice(f"{an0}-01-01", f"{an1}-12-31")).convert_calendar("noleap").load()
    arr = (da.values * args.scale + args.offset).astype(np.float32)                        # (ndays, rows, nlon)
    assert arr.shape[0] == 365 * len(years), arr.shape
    assert not np.isnan(arr).any(), f"NaN in band {i}"
    x = arr.reshape(len(years), 365, -1).transpose(2, 0, 1).copy()            # (P, ny, 365)
    t1 = time.perf_counter()
    res = {v: np.empty((len(SEAS), x.shape[0], len(POOLS), len(PERCS)), np.float32) for v in VARS}
    for si, nh in enumerate(SEAS.values()):
        for s in range(0, x.shape[0], args.batch):
            out = G.compute_point_batch(torch.from_numpy(x[s:s + args.batch]).to(dev), yt, n_ref, POOLS, PERCS, nh,
                                        ref_start=ref_start, bootstrap=not args.no_bootstrap, mk=args.mk,
                                        min_value=args.min_value)
            for v in VARS: res[v][si, s:s + args.batch] = out[v].cpu().numpy()
    band = xr.Dataset({v: (("seas", "latitude", "longitude", "pool", "perc"),
                           res[v].reshape(len(SEAS), j - i, len(lon), len(POOLS), len(PERCS))) for v in VARS})
    band.to_zarr(args.out, region={"seas": slice(None), "latitude": slice(i, j), "longitude": slice(None),
                                   "pool": slice(None), "perc": slice(None)})
    with open(done_file, "a") as f: f.write(f"{i}\n")
    print(f"band {i}-{j} lat {lat[i]:.2f}: read {t1-t0:.1f} s, compute+write {time.perf_counter()-t1:.1f} s", flush=True)
print("finished")
