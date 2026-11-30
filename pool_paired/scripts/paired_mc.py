"""Monte Carlo: individual vs paired (same-data) uncertainty of the exceedance-count trend across POOL.
Vienna-like Tmax: 3-harmonic-free simple seasonal cycle + linear warming + AR(1) daily noise (+ optional year effect)."""
import sys, numpy as np
sys.path.insert(0, "/home/claude/WeatherExtremes")
from src.synthetic_vienna.exceedances import pooled_window

rng = np.random.default_rng(0)
YEARS = np.arange(1940, 2023); NY = len(YEARS)
REF = (YEARS >= 1961) & (YEARS <= 1990)
POOLS = [1, 5, 15, 31]; PERC = 90
RHO, SIG, ALPHA = 0.76, 4.5, 0.036
doy = np.arange(365)
season = 15 + 11.5 * np.cos(2 * np.pi * (doy - 200) / 365)
x = YEARS - YEARS.mean(); sxx = (x ** 2).sum(); T = 1.9897  # t_{0.975, 81}

def ar1(n):
    e = rng.normal(0, SIG * np.sqrt(1 - RHO ** 2), n); out = np.empty(n); out[0] = rng.normal(0, SIG)
    for i in range(1, n): out[i] = RHO * out[i - 1] + e[i]
    return out

def ols(y):  # slope and 95% half-width, per decade
    b = (x * (y - y.mean())).sum() / sxx
    r = y - y.mean() - b * x
    se = np.sqrt((r ** 2).sum() / (NY - 2) / sxx)
    return 10 * b, 10 * T * se

def run(year_sd, deseason, M=400):
    B, H, DB, DH, CORR, RES = [], [], [], [], [], []
    for _ in range(M):
        tx = season[None, :] + ALPHA * (YEARS - 1940)[:, None] + ar1(NY * 365).reshape(NY, 365) \
             + rng.normal(0, year_sd, NY)[:, None]
        ref = tx[REF]
        if deseason:
            sc = ref.mean(0); ref = ref - sc; an = tx - sc
        else:
            an = tx
        counts = []
        for p in POOLS:
            vals = pooled_window(ref, p).transpose(1, 0, 2).reshape(365, -1)
            thr = np.percentile(vals, PERC, axis=1)
            counts.append((an >= thr).sum(1).astype(float))
        counts = np.array(counts)
        bh = [ols(c) for c in counts]
        B.append([b for b, _ in bh]); H.append([h for _, h in bh])
        d = [ols(counts[i] - counts[0]) for i in range(1, len(POOLS))]
        DB.append([b for b, _ in d]); DH.append([h for _, h in d])
        CORR.append(np.corrcoef(counts)[0, 1:])
        RES.append(np.std(counts[1] - np.polyval(np.polyfit(x, counts[1], 1), x), ddof=2))
    B, H, DB, DH = map(np.array, (B, H, DB, DH))
    print(f"\nyear_sd={year_sd} deseason={deseason}  (M={M})")
    print(f"  residual SD of yearly counts (POOL 5): {np.mean(RES):.1f} days")
    print(f"  mean beta per POOL {POOLS}: {np.round(B.mean(0), 2)} /decade")
    print(f"  individual 95% half-width (mean): {np.round(H.mean(0), 2)}; sd of beta over runs x1.96: {np.round(1.96 * B.std(0), 2)}")
    print(f"  corr of yearly counts with POOL 1: {np.round(np.mean(CORR, 0), 3)}")
    for i, p in enumerate(POOLS[1:]):
        dtrue = DB[:, i].mean(); cover = np.mean(np.abs(DB[:, i] - dtrue) <= DH[:, i])
        print(f"  dBeta(POOL {p} - 1): mean {dtrue:+.2f}, paired 95% half-width {DH[:, i].mean():.2f} "
              f"(1.96*sd over runs {1.96 * DB[:, i].std():.2f}, coverage {cover:.2f}); "
              f"P(paired CI excludes 0) = {np.mean(np.abs(DB[:, i]) > DH[:, i]):.2f}")

for ysd in (0.0, 1.0):
    for ds in (False, True):
        run(ysd, ds)
