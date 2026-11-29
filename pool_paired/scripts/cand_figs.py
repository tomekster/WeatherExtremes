"""Per-percentile baseline figures (as baseline_per_percentile.py) for chosen candidate cells.
Usage: python cand_figs.py k:name:slug [k:name:slug ...]   (k = row of candidates_tmax.npz)"""
import sys, os, numpy as np
S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
sys.path.insert(0, S)
import baseline_per_percentile as B  # noqa: E402
OUT = f"{S}/candidates/"
B.OUT_FIG, B.OUT_TAB = f"{S}/figs/sign_change/", OUT
B.counts_path = lambda slug, tag: f"{OUT}{slug}_counts_{tag}.npy"
d = np.load("/mnt/user-data/uploads/WeatherExtremes/pool_paired/candidates_tmax.npz")
cc = np.load(f"{OUT}cand_counts.npy", allow_pickle=True).item()


def cell_label(k):
    lat, lon = (int(d["lat_idx"][k]) - 360) / 4, (int(d["lon_idx"][k]) - 720) / 4
    return f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'} {abs(lon):.2f}°{'E' if lon >= 0 else 'W'}"


if __name__ == "__main__":
    os.makedirs(B.OUT_FIG, exist_ok=True)
    for arg in sys.argv[1:]:
        k, name, slug = arg.split(":"); k = int(k)
        for tag, p, _ in B.PERCS:
            C = cc[(k, p)][0]
            out = {}
            for (ref, pool, v), y in C.items():
                out.setdefault(f"{ref[0]}-{ref[1]}|{int(v[0])}{int(v[1])}", {})[pool] = y
            np.save(B.counts_path(slug, tag), out, allow_pickle=True)
        rows = B.table(slug)
        B.figure(name, slug, cell_label(k), rows)
        print("fig", slug)
