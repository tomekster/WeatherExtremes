"""Absolute 1940-2022 trends of all 64 configurations per percentile for each candidate cell (no paired bootstrap).
Usage: python cand_screen.py candidates_tmax.npz"""
import sys, csv, numpy as np
from multiprocessing import Pool
S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
sys.path.insert(0, S)
from pool_paired import yearly_counts, ols, REFS, POOLS, VARIANTS  # noqa: E402
SRC = sys.argv[1]


def task(args):
    k, perc = args
    d = np.load(SRC); t = d["tmax"][k].astype(np.float32); years = d["years"]; x = years.astype(float)
    C, B = {}, {}
    for ref in REFS:
        for v in VARIANTS:
            for pool in POOLS:
                y = yearly_counts(t, years, ref, pool, perc, *v)
                C[(ref, pool, v)] = y; B[(ref, pool, v)] = ols(y, x)[:2]
    return k, perc, C, B


if __name__ == "__main__":
    d = np.load(SRC); n = d["tmax"].shape[0]
    jobs = [(k, p) for k in range(n) for p in (0.90, 0.95, 0.99)]
    out = {}
    with Pool(4) as pool:
        for k, perc, C, B in pool.imap_unordered(task, jobs):
            out[(k, perc)] = (C, B); print("done", k, perc, flush=True)
    np.save(f"{S}/candidates/cand_counts.npy", out, allow_pickle=True)
    rows = []
    for k in range(n):
        r, c = int(d["lat_idx"][k]), int(d["lon_idx"][k])
        for perc in (0.90, 0.95, 0.99):
            b = np.array([v[0] for v in out[(k, perc)][1].values()]); h = np.array([v[1] for v in out[(k, perc)][1].values()])
            base = out[(k, perc)][1][((1961, 1990), 5, (False, True))][0]
            rows.append(dict(k=k, lat=-90 + 0.25 * r, lon=-180 + 0.25 * c, perc=perc, base=base, bmin=b.min(), bmax=b.max(),
                             n_pos=(b > 0).sum(), n_neg=(b < 0).sum(), n_sig_pos=(b - h > 0).sum(), n_sig_neg=(b + h < 0).sum()))
    with open(f"{S}/candidates/cand_screen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["n_pos"] and r["n_neg"]:
            print(f"k {r['k']:2d} ({r['lat']:.2f},{r['lon']:.2f}) P{int(r['perc']*100)} base {r['base']:+.2f} "
                  f"range [{r['bmin']:+.2f},{r['bmax']:+.2f}] pos {r['n_pos']} neg {r['n_neg']} sig+ {r['n_sig_pos']} sig- {r['n_sig_neg']}")
