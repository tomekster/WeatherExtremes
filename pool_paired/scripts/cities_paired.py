"""Five more cities (ERA5 nearest land cell, 1940-2022): paired POOL trend differences, computed exactly as for Vienna.
Writes cities/<slug>_pool_paired_<p90|p99>.csv and cities/<slug>_counts_<tag>.npy (key "1961-1990|11" -> {pool: counts})."""
import sys, csv, os, numpy as np
from multiprocessing import Pool
S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
sys.path.insert(0, S)
from pool_paired import yearly_counts, paired_table, REFS, POOLS, VARIANTS  # noqa: E402

SRC = "/mnt/user-data/uploads/WeatherExtremes/pool_paired/cities_tmax.npz"
OUT = f"{S}/cities"
CITIES = {"New York": "new_york", "Sao Paulo": "sao_paulo", "Lagos": "lagos", "Delhi": "delhi", "Sydney": "sydney"}


def run_series(tmax, years, perc, slug, out=OUT):
    rows, counts = [], {}
    for ref in REFS:
        for v in VARIANTS:
            C = {p: yearly_counts(tmax, years, ref, p, perc, *v) for p in POOLS}
            counts[f"{ref[0]}-{ref[1]}|{int(v[0])}{int(v[1])}"] = C
            for r in paired_table(C, years, block=5, n_boot=4000):
                rows.append(dict(ref=f"{ref[0]}-{ref[1]}", deseason=v[0], bootstrap=v[1], **r))
    tag = f"p{int(round(perc * 100))}"
    with open(f"{out}/{slug}_pool_paired_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.save(f"{out}/{slug}_counts_{tag}.npy", counts, allow_pickle=True)
    return slug, tag


def task(args):
    k, perc = args
    d = np.load(SRC)
    name = str(d["names"][k]); slug = CITIES[name]
    return run_series(d["tmax"][k].astype(np.float32), d["years"], perc, slug)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    d = np.load(SRC)
    assert [str(n) for n in d["names"]] == list(CITIES), d["names"]
    jobs = [(k, p) for k in range(len(CITIES)) for p in (0.90, 0.99)]
    jobs.sort(key=lambda j: -j[1])  # P99 first: same cost, just a fixed order
    with Pool(4) as pool:
        for slug, tag in pool.imap_unordered(task, jobs):
            print("done", slug, tag, flush=True)
