"""Paired (same-years) trend differences between pooling windows (POOL), ERA5 daily Tmax.

For one series, every configuration (REF x POOL x variant) is computed from the same 83 years, so year-to-year
weather noise is shared between configurations. The trend of the difference series N_y(POOL) - N_y(POOL_BASE)
cancels that shared noise, which gives a much tighter interval for the POOL effect than comparing the
individual 95% intervals of each beta. All t-intervals are widened for lag-1 autocorrelation of the residuals: without
the in-base bootstrap the difference series has a step at the reference period (the Zhang et al. 2005 jump), which a
straight line does not capture.

Counts are computed exactly as in vienna_trends.py (ExceedancesCalculator, AGG = 1, analysis 1940-2022).
"""
import sys
import numpy as np
from scipy import stats

sys.path.insert(0, "/home/claude/WeatherExtremes")
from src.synthetic_vienna.exceedances import ExceedancesCalculator  # noqa: E402

REFS = [(1961, 1990), (1971, 2000), (1981, 2010), (1991, 2020)]
POOLS = [1, 5, 15, 31]
POOL_BASE = 1
VARIANTS = [(False, False), (True, False), (False, True), (True, True)]  # (seasonal-mean removal, in-base bootstrap)
VAR_LABEL = {(False, False): "raw thresholds", (True, False): "seasonal mean removed",
             (False, True): "in-base bootstrap", (True, True): "seasonal mean removed + bootstrap"}
EC = ExceedancesCalculator()


def yearly_counts(tmax, years, ref, pool, perc, deseason, bootstrap, in_base_rates=None):
    """Yearly exceedance counts (summed rates for in-base years with the bootstrap), as compute_exceedances does.
    in_base_rates: optional drop-in for EC.compute_in_base_exceedance_rates (e.g. the exact numba version)."""
    in_ref = (years >= ref[0]) & (years <= ref[1])
    ref_agg, an = tmax[in_ref], tmax
    if deseason:
        sc = ref_agg.mean(axis=0)
        ref_agg, an = ref_agg - sc, an - sc
    thr = EC.compute_thresholds(ref_agg, pool, perc)
    ex = (an >= thr).astype(float)
    if bootstrap:
        rows = np.searchsorted(years[in_ref], years[in_ref])
        f = in_base_rates or EC.compute_in_base_exceedance_rates
        ex[in_ref] = f(ref_agg, an[in_ref], rows, pool, perc)
    return ex.sum(axis=1)


def ols(y, x, ar1=True):
    """Slope and 95% t half-width (per decade) of y on x, and the lag-1 autocorrelation r1 of the residuals.
    With ar1=True the standard error and the degrees of freedom use the effective sample size
    n_eff = n (1 - r1) / (1 + r1) (Santer et al. 2000, JGR 105, 7337; r1 < 0 is treated as 0)."""
    n = len(y); xc = x - x.mean()
    b = (xc * y).sum() / (xc ** 2).sum()
    r = y - y.mean() - b * xc
    se = np.sqrt((r ** 2).sum() / (n - 2) / (xc ** 2).sum())
    ss = (r ** 2).sum()
    r1 = (r[1:] * r[:-1]).sum() / ss if ss > 0 else 0.0
    dof = n - 2
    if ar1:
        n_eff = n * (1 - max(r1, 0.0)) / (1 + max(r1, 0.0))
        dof = max(n_eff - 2, 1.0)
        se *= np.sqrt((n - 2) / dof)
    return 10 * b, 10 * stats.t.ppf(0.975, dof) * se, r1


def block_bootstrap_slopes(Y, x, block=5, n_boot=4000, seed=0):
    """Joint moving-block residual bootstrap of linear trends.
    Y: (n_series, n_years), all series from the same years. The same year blocks are drawn for every series,
    so their correlation is kept. Returns (n_boot, n_series) slopes per decade."""
    rng = np.random.default_rng(seed)
    n = Y.shape[1]
    xc = x - x.mean(); sxx = (xc ** 2).sum()
    b = (Y * xc).sum(1) / sxx
    fitted = Y.mean(1, keepdims=True) + b[:, None] * xc
    resid = Y - fitted
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]  # (n_boot, n)
    Ystar = fitted[None] + resid[:, idx].transpose(1, 0, 2)                 # (n_boot, n_series, n)
    return 10 * ((Ystar - Ystar.mean(2, keepdims=True)) * xc).sum(2) / sxx


def paired_table(C, years, block=5, n_boot=4000, seed=0):
    """C: dict pool -> yearly counts (same REF and variant). Returns rows with individual and paired statistics."""
    x = years.astype(float)
    Y = np.array([C[p] for p in POOLS])
    boot = block_bootstrap_slopes(Y, x, block, n_boot, seed)
    ib = POOLS.index(POOL_BASE)
    rows = []
    for i, p in enumerate(POOLS):
        b, h, _ = ols(C[p], x)
        d, dh, r1 = ols(C[p] - C[POOL_BASE], x)
        dh_iid = ols(C[p] - C[POOL_BASE], x, ar1=False)[1]
        d_bs = boot[:, i] - boot[:, ib]
        b_lo, b_hi = np.percentile(boot[:, i], [2.5, 97.5])
        d_lo, d_hi = np.percentile(d_bs, [2.5, 97.5])
        rows.append(dict(pool=p, beta=b, beta_half=h, beta_bs_lo=b_lo, beta_bs_hi=b_hi,
                         dbeta=d, dbeta_half=dh, dbeta_bs_lo=d_lo, dbeta_bs_hi=d_hi,
                         corr_with_base=np.corrcoef(C[p], C[POOL_BASE])[0, 1], mean_count=C[p].mean(),
                         dbeta_half_iid=dh_iid, r1_diff=r1))
    return rows
