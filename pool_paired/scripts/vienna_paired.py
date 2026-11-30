"""Vienna (ERA5 48.25N 16.25E, 1940-2022): individual vs paired trend intervals across POOL. Writes a CSV per PERC."""
import sys, csv, numpy as np
S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
sys.path.insert(0, S)
from pool_paired import yearly_counts, paired_table, ols, REFS, POOLS, POOL_BASE, VARIANTS  # noqa: E402

d = np.load("/mnt/user-data/uploads/WeatherExtremes/pool_paired/vienna_tmax.npz")
TMAX, YEARS = d["tmax"], d["years"]

def run(perc):
    out, counts = [], {}
    for ref in REFS:
        for v in VARIANTS:
            C = {p: yearly_counts(TMAX, YEARS, ref, p, perc, *v) for p in POOLS}
            counts[(ref, v)] = C
            for r in paired_table(C, YEARS, block=5, n_boot=4000):
                out.append(dict(ref=f"{ref[0]}-{ref[1]}", deseason=v[0], bootstrap=v[1], **r))
    tag = f"p{int(round(perc * 100))}"
    with open(f"{S}/vienna_pool_paired_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    np.save(f"{S}/vienna_counts_{tag}.npy", {f"{k[0][0]}-{k[0][1]}|{int(k[1][0])}{int(k[1][1])}": {p: c for p, c in C.items()}
                                              for k, C in counts.items()}, allow_pickle=True)
    return out, counts

if __name__ == "__main__":
    for perc in (0.90, 0.99):
        out, counts = run(perc)
        print(f"\n=== P{int(perc*100)} ===")
        print(f"{'ref':10s} {'variant':6s} pool  beta±half   [bs lo, hi]    | dbeta±half  [bs lo, hi]    corr")
        for r in out:
            v = f"{int(r['deseason'])}{int(r['bootstrap'])}"
            print(f"{r['ref']:10s} {v:6s} {r['pool']:4d} {r['beta']:5.2f}±{r['beta_half']:.2f} [{r['beta_bs_lo']:5.2f},{r['beta_bs_hi']:5.2f}] | "
                  f"{r['dbeta']:+5.2f}±{r['dbeta_half']:.2f} [{r['dbeta_bs_lo']:+5.2f},{r['dbeta_bs_hi']:+5.2f}] {r['corr_with_base']:.3f}")
        nb = [r for r in out if r['pool'] != POOL_BASE]
        ratio = np.array([r['dbeta_half'] / r['beta_half'] for r in nb])
        bsr = np.array([(r['dbeta_bs_hi'] - r['dbeta_bs_lo']) / 2 / r['dbeta_half'] for r in nb])
        sig = np.array([abs(r['dbeta']) > r['dbeta_half'] for r in nb])
        sig_bs = np.array([(r['dbeta_bs_lo'] > 0) or (r['dbeta_bs_hi'] < 0) for r in nb])
        print(f"paired/individual half-width: median {np.median(ratio):.2f} range {ratio.min():.2f}-{ratio.max():.2f}")
        print(f"bootstrap/t half-width for dbeta: median {np.median(bsr):.2f} range {bsr.min():.2f}-{bsr.max():.2f}")
        print(f"dbeta CI excludes 0: t {sig.sum()}/{len(sig)}, bootstrap {sig_bs.sum()}/{len(sig)}")
