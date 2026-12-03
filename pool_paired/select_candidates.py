"""Pick land cells (|lat| <= 70) whose global-run trends (1961-2020) change sign across settings within one percentile."""
import sys, numpy as np, xarray as xr
d = np.load(sys.argv[1]); mn, mx = d["mn"], d["mx"]          # (3, 721, 1440), perc 0.90 / 0.95 / 0.99, per decade
lsm = xr.open_zarr(sys.argv[2], consolidated=False)["land_sea_mask"].values  # lat 90 -> -90, lon 0 -> 359.75
rows, cols = np.arange(721), np.arange(1440)
land = lsm[720 - rows][:, (cols - 720) % 1440] > 0.5        # run grid: lat = -90 + 0.25 r, lon = -180 + 0.25 c
assert land[553, 785] and not land[360, 120] and land[474, 1029] and land[225, 1324]  # Vienna land, mid-Pacific sea, Delhi, Sydney
land[np.abs(-90 + 0.25 * rows) > 70] = False
K, picked = 15, {}
for p, tag in enumerate(("p90", "p95", "p99")):
    cross = land & (mn[p] < 0) & (mx[p] > 0)
    score = np.where(cross, np.minimum(mx[p], -mn[p]), -np.inf)
    print(f"{tag}: {cross.sum()} land cells cross zero ({cross.sum() / land.sum():.2%} of land)")
    seen, n = set(), 0
    for f in np.argsort(-score, axis=None):
        r, c = np.unravel_index(f, score.shape)
        if not np.isfinite(score[r, c]) or n >= K: break
        if (r // 8, c // 8) in seen: continue
        seen.add((r // 8, c // 8)); picked.setdefault((int(r), int(c)), []).append(tag); n += 1
with open("candidates_cells.txt", "w") as f:
    for (r, c), tags in picked.items():
        f.write(f"{r} {c}\n")
        print(f"row {r:3d} col {c:4d}  lat {-90 + 0.25 * r:7.2f} lon {-180 + 0.25 * c:8.2f}  " + " ".join(
            f"{t}:[{mn[i, r, c]:+.2f},{mx[i, r, c]:+.2f}]" for i, t in enumerate(("p90", "p95", "p99"))) + f"  ({','.join(tags)})")
print(len(picked), "cells")
