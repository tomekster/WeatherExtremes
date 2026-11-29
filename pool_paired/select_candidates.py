"""Pick land grid cells where the global runs (1961-2020) give trends of both signs across settings within one percentile.
Usage: python select_candidates.py sign_screen.npz [n_per_perc]"""
import sys, numpy as np, xarray as xr
S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
d = np.load(sys.argv[1]); k = int(sys.argv[2]) if len(sys.argv) > 2 else 15
mn, mx = d["mn"], d["mx"]                                     # (3, 721, 1440) per decade, perc 90/95/99
lsm = xr.open_zarr(f"{S}/lsm.zarr")["land_sea_mask"].values  # lat 90 -> -90, lon 0 -> 359.75
rows, cols = np.arange(721), np.arange(1440)
land = lsm[720 - rows][:, (cols - 720) % 1440] > 0.5         # on the run grid: lat = -90 + 0.25 r, lon = -180 + 0.25 c
land[np.abs(-90 + 0.25 * rows) > 70] = False                   # keep out the polar caps
picked = {}
for p, tag in enumerate(("p90", "p95", "p99")):
    cross = land & (mn[p] < 0) & (mx[p] > 0)
    score = np.where(cross, np.minimum(mx[p], -mn[p]), -np.inf)
    print(f"{tag}: {cross.sum()} land cells cross zero ({cross.sum() / land.sum():.2%} of land)")
    seen = set()
    for f in np.argsort(-score, axis=None):
        r, c = np.unravel_index(f, score.shape)
        if not np.isfinite(score[r, c]) or len([1 for v in picked.values() if tag in v]) >= k: break
        box = (r // 8, c // 8)
        if box in seen: continue
        seen.add(box); picked.setdefault((int(r), int(c)), []).append(tag)
for (r, c), tags in picked.items():
    print(f"row {r:3d} col {c:4d}  lat {-90 + 0.25 * r:7.2f} lon {-180 + 0.25 * c:8.2f}  " + " ".join(
        f"{t}:[{mn[i, r, c]:+.2f},{mx[i, r, c]:+.2f}]" for i, t in enumerate(("p90", "p95", "p99"))) + f"  ({','.join(tags)})")
np.save(f"{S}/candidates/picked.npy", np.array(list(picked)))
