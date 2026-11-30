"""Paired POOL trend differences at every point of the 2-degree European subset (P90, AGG 1, 1940-2022)."""
import sys, time, numpy as np
from multiprocessing import Pool
S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
sys.path.insert(0, S)
from pool_paired import yearly_counts, paired_table, POOLS, VARIANTS  # noqa: E402
from fast_in_base_bootstrap import nb_in_base_rates  # noqa: E402

PERC = 0.90
REFS_EU = [(1961, 1990), (1991, 2020)]
FAST = lambda ra, ib, rows, w, p: nb_in_base_rates(ra, ib, rows, w, [p])[p]
KEYS = ["beta", "beta_half", "beta_bs_lo", "beta_bs_hi", "dbeta", "dbeta_half", "dbeta_bs_lo", "dbeta_bs_hi",
        "corr_with_base", "mean_count", "dbeta_half_iid", "r1_diff"]
d = np.load(f"{S}/../europe_tmax_2deg.npz") if False else np.load("/mnt/user-data/uploads/WeatherExtremes/pool_paired/europe_tmax_2deg.npz")
TMAX, YEARS, LAT, LON = d["tmax"], d["years"], d["lat"], d["lon"]


def one_point(ij):
    i, j = ij
    t = np.ascontiguousarray(TMAX[:, :, i, j])
    out = np.full((len(REFS_EU), len(VARIANTS), len(POOLS), len(KEYS)), np.nan)
    for a, ref in enumerate(REFS_EU):
        for b, v in enumerate(VARIANTS):
            C = {p: yearly_counts(t, YEARS, ref, p, PERC, *v, in_base_rates=FAST) for p in POOLS}
            rows = paired_table(C, YEARS, block=5, n_boot=2000, seed=i * 1000 + j)
            for c, r in enumerate(rows):
                out[a, b, c] = [r[k] for k in KEYS]
    return out


if __name__ == "__main__":
    t0 = time.time()
    pts = [(i, j) for i in range(len(LAT)) for j in range(len(LON))]
    with Pool(4) as pool:
        res = pool.map(one_point, pts, chunksize=4)
    R = np.array(res).reshape(len(LAT), len(LON), len(REFS_EU), len(VARIANTS), len(POOLS), len(KEYS))
    np.savez(f"{S}/europe_paired_p90.npz", res=R, keys=np.array(KEYS), lat=LAT, lon=LON, pools=np.array(POOLS),
             refs=np.array(REFS_EU), variants=np.array(VARIANTS))
    print(f"done {len(pts)} points in {time.time() - t0:.0f}s")
