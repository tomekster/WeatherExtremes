import sys, numpy as np
sys.path.insert(0, "."); from pool_paired import yearly_counts
d = np.load(sys.argv[1] if len(sys.argv) > 1 else "vienna_tmax.npz"); T, Y = d["tmax"], d["years"]
print(T.shape, Y[0], Y[-1])
for perc, tag in ((0.90, "p90"), (0.99, "p99")):
    C = {p: yearly_counts(T, Y, (1981, 2010), p, perc, True, True) for p in (1, 5, 15, 31)}
    np.save(f"vienna_counts_{tag}.npy", {"1981-2010|11": C}, allow_pickle=True)
