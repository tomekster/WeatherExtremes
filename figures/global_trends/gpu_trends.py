"""PyTorch port of rankboot.py: per-point thresholds, in-base bootstrap (rank form), OLS and Theil-Sen,
batched over grid points. x: (P, n_years, 365) tensor; the first n_ref years are REF."""
import math
import torch

MK_KEYS = ("mk_s", "mk_var_s", "mk_n_ns", "mk_p", "ts_lo", "ts_hi")

def pooled(arr, w):                                   # (..., ny, 365) -> (..., ny, 365, w)
    h = w // 2
    idx = (torch.arange(365, device=arr.device)[:, None] + torch.arange(-h, h + 1, device=arr.device)) % 365
    return arr[..., idx]

def _qparams(p, N):
    h = p * (N - 1); a = math.floor(h)
    return a, h - a

def thresholds(ref, w, percs):                        # (P, ny, 365) -> (nq, P, 365), numpy 'linear'
    v = pooled(ref, w).permute(0, 2, 1, 3).reshape(ref.shape[0], 365, -1)
    v = torch.sort(v, dim=-1).values; N = v.shape[-1]
    out = []
    for p in percs:
        a, f = _qparams(p, N)
        hi = v[..., min(a + 1, N - 1)]
        out.append(v[..., a] + f * (hi - v[..., a]))
    return torch.stack(out)

def in_base_rates(ref, xin, w, percs):
    """ref (P, ny, 365); xin (P, ny, 365) in-base analysis values of the same years (row j <-> ref year j).
    Returns (nq, P, ny, 365) Zhang et al. (2005) bootstrap exceedance rates."""
    P, ny, _ = ref.shape; N = ny * w
    S = torch.sort(pooled(ref, w), dim=-1).values.permute(0, 2, 1, 3).contiguous()   # (P, 365, ny, w)
    q = xin.permute(0, 2, 1)                                                          # (P, 365, nj)
    qe = q[:, :, None, :].expand(P, 365, ny, ny).contiguous()                         # (P, 365, y, j)
    le = torch.searchsorted(S, qe, right=True)                                        # values <= x_j in year y
    n_gt = w - le
    jm = torch.eye(ny, dtype=torch.bool, device=ref.device)                           # (y, j): y == j
    C0 = n_gt.masked_fill(jm, 0).sum(2)                                               # (P, 365, j)
    inf = torch.tensor(float("inf"), dtype=ref.dtype, device=ref.device)
    up = torch.gather(S, -1, le.clamp(max=w - 1))
    up = torch.where((le < w) & ~jm, up, inf).amin(2)                                 # smallest value > x, years != j
    lo = torch.gather(S, -1, (le - 1).clamp(min=0))
    lo = torch.where((le > 0) & ~jm, lo, -inf).amax(2)                                # largest value <= x, years != j
    C = C0[:, :, None, :] + n_gt                                                      # (P, 365, k, j)
    out = []
    for p in percs:
        a, f = _qparams(p, N)
        tA, tB = N - 2 - a, N - 1 - a
        mid = torch.nan_to_num(lo + f * (up - lo), nan=float("inf"))
        ex = (C <= tA) | ((C == tB) & (q >= mid)[:, :, None, :])
        ex = ex.masked_fill(jm, False)
        out.append((ex.sum(2).to(ref.dtype) / (ny - 1)).permute(0, 2, 1))           # (P, j, 365)
    return torch.stack(out)

def ols_theilsen(years, counts):                      # counts (B, n) -> ols, se, ts (B,)
    n = years.numel(); t = years - years.mean(); stt = (t * t).sum()
    b = (counts * t).sum(-1) / stt
    res = counts - counts.mean(-1, keepdim=True) - b[:, None] * t
    se = torch.sqrt((res ** 2).sum(-1) / (n - 2) / stt)
    i, j = torch.triu_indices(n, n, 1, device=counts.device)
    s = torch.sort((counts[:, j] - counts[:, i]) / (years[j] - years[i]), dim=-1).values
    m = s.shape[-1]
    ts = s[:, m // 2] if m % 2 else 0.5 * (s[:, m // 2 - 1] + s[:, m // 2])
    return b, se, ts

def mann_kendall(years, counts, ts, alpha=0.05):
    """Mann-Kendall test with the Hamed & Rao (1998) autocorrelation correction, as pymannkendall's
    hamed_rao_modification_test (all lags, lags kept where |acf| exceeds the alpha band), plus Sen's (1968) CI
    for the Theil-Sen slope from the corrected Var(S) (Gilbert 1987, ranks interpolated linearly).
    years (n,), counts (B, n); ts is unused (the Sen slope is recomputed from the rounded counts). Returns s, var_s (corrected), n_ns (correction factor),
    p (two-sided), ci_lo, ci_hi (per year); computed in float64. Counts are rounded to 1e-3 days first so that
    float round-off cannot split ties (in-base bootstrap rates are multiples of 1/(n_ref - 1) days, far coarser)."""
    c = torch.round(counts.double() * 1000) / 1000; y = years.double()
    B, n = c.shape
    i, j = torch.triu_indices(n, n, 1, device=c.device)
    d = c[:, j] - c[:, i]
    s = torch.sign(d).sum(-1)
    sl = torch.sort(d / (y[j] - y[i]), dim=-1).values; N = sl.shape[-1]
    t = sl[:, N // 2] if N % 2 else 0.5 * (sl[:, N // 2 - 1] + sl[:, N // 2])     # Sen slope of the rounded counts
    # tie correction: sum over tie groups of t(t-1)(2t+5) = sum over values of (t_k - 1)(2 t_k + 5)
    tk = (c[:, :, None] == c[:, None, :]).sum(-1).double()
    var0 = (n * (n - 1) * (2 * n + 5) - ((tk - 1) * (2 * tk + 5)).sum(-1)) / 18
    # Hamed & Rao: ranks of the Sen-detrended series (average ranks for ties), acf at all lags 1..n-1
    xd = c - torch.arange(1, n + 1, dtype=c.dtype, device=c.device)[None, :] * t[:, None]   # as pymannkendall (index 1..n)
    rank = (xd[:, None, :] < xd[:, :, None]).sum(-1).double() + ((xd[:, None, :] == xd[:, :, None]).sum(-1).double() + 1) / 2
    r = rank - rank.mean(-1, keepdim=True)
    acov0 = (r * r).sum(-1) / n
    lags = torch.arange(1, n, device=c.device)
    acf = torch.stack([(r[:, :n - k] * r[:, k:]).sum(-1) / n for k in range(1, n)], 1) / acov0[:, None]   # (B, n-1)
    zq = math.sqrt(2) * torch.special.erfinv(torch.tensor(1 - alpha, dtype=torch.float64)).item()      # z_{1-alpha/2}
    band = zq / math.sqrt(n)
    w = ((n - lags) * (n - lags - 1) * (n - lags - 2)).double()
    sni = (w * acf * ((acf > band) | (acf < -band))).sum(-1)
    n_ns = 1 + 2 / (n * (n - 1) * (n - 2)) * sni
    var_s = var0 * n_ns
    # var_s <= 0 (all values tied, or a negative Hamed-Rao factor): no valid test, p and CI are NaN (p = 1 if S = 0)
    valid = var_s > 0
    sd = torch.sqrt(torch.where(valid, var_s, torch.ones_like(var_s)))
    z = torch.where(s > 0, (s - 1) / sd, torch.where(s < 0, (s + 1) / sd, torch.zeros_like(s)))
    p = torch.where(valid | (s == 0), torch.special.erfc(z.abs() / math.sqrt(2)), torch.full_like(z, float("nan")))
    # Sen's CI: ordered pairwise slopes at 1-based ranks (N - C)/2 and (N + C)/2 + 1, C = z_{1-alpha/2} sqrt(Var S)
    C = zq * sd
    nan = torch.full_like(C, float("nan"))
    def at(rank1):                                     # linear interpolation at a 1-based (possibly fractional) rank
        q = (rank1 - 1).clamp(0, N - 1); lo = q.floor().long(); hi = (lo + 1).clamp(max=N - 1); f = q - lo
        v = torch.gather(sl, 1, lo[:, None])[:, 0] * (1 - f) + torch.gather(sl, 1, hi[:, None])[:, 0] * f
        return torch.where(valid, v, nan)
    return dict(s=s, var_s=var_s, n_ns=n_ns, p=p, ci_lo=at((N - C) / 2), ci_hi=at((N + C) / 2 + 1))

def seasonal_cycle(ref, n_harmonics=None):
    """ref (P, ny, 365) -> (P, 1, 365). n_harmonics=None: per-DOY mean over the reference years (Brunner & Voigt 2024);
    n_harmonics=0: zeros, i.e. no seasonal cycle is removed (thresholds on the raw values);
    otherwise the least-squares fit of a constant plus n_harmonics annual harmonics to that mean, which equals the fit
    to all reference days because every DOY has the same number of years."""
    m = ref.mean(1)
    if n_harmonics is None:
        return m[:, None, :]
    if n_harmonics == 0:
        return torch.zeros_like(m)[:, None, :]
    d = torch.arange(365, dtype=ref.dtype, device=ref.device) * (2 * math.pi / 365)
    H = torch.stack([torch.ones_like(d)] + [f(k * d) for k in range(1, n_harmonics + 1) for f in (torch.sin, torch.cos)], 1)
    coef = torch.linalg.pinv(H) @ m.T                                                # (2K+1, P), least squares
    return (H @ coef).T[:, None, :]

def compute_point_batch(x, years, n_ref, pools, percs, n_harmonics=None, ref_start=0, bootstrap=True, mk=False,
                        min_value=None):
    """x (P, n_years, 365); REF is years ref_start .. ref_start + n_ref - 1 of the analysis period.
    Returns dict of (P, len(pools), len(percs)) tensors: ols, se, ts (per year), mean yearly count 'mean', and
    ols_oob, ts_oob: the same fits using only the years outside REF (no in-base years, so no in-base step).
    n_harmonics selects the seasonal cycle (see seasonal_cycle); bootstrap=False compares in-base years with the
    full-reference thresholds (conventional procedure). mk=True adds the Mann-Kendall / Hamed-Rao results of
    mann_kendall (keys mk_s, mk_var_s, mk_n_ns, mk_p, ts_lo, ts_hi; Sen 95% CI of the slope).
    min_value (e.g. 1 mm/day for precipitation): a day only counts as an exceedance if its raw value is also
    >= min_value, in and outside REF; adds key 'dry', the fraction of the 365 DOYs whose full-REF threshold
    (seasonal cycle added back) is below min_value."""
    rs = slice(ref_start, ref_start + n_ref)
    ref = x[:, rs]; sc = seasonal_cycle(ref, n_harmonics)
    ref_a = ref - sc; an_a = x - sc
    P = x.shape[0]
    oob = torch.ones(x.shape[1], dtype=torch.bool, device=x.device); oob[rs] = False
    keys = ("ols", "se", "ts", "mean", "ols_oob", "ts_oob") + (MK_KEYS if mk else ()) + (() if min_value is None else ("dry",))
    res = {k: torch.empty(P, len(pools), len(percs), dtype=x.dtype, device=x.device) for k in keys}
    for pi, w in enumerate(pools):
        thr = thresholds(ref_a, w, percs)
        rates = in_base_rates(ref_a, an_a[:, rs], w, percs) if bootstrap else None
        for qi in range(len(percs)):
            ex = (an_a >= thr[qi][:, None, :]).to(x.dtype)
            if bootstrap:
                ex[:, rs] = rates[qi]
            if min_value is not None:
                ex = ex * (x >= min_value)
                res["dry"][:, pi, qi] = (thr[qi] + sc[:, 0] < min_value).to(x.dtype).mean(-1)
            counts = ex.sum(-1)
            b, se, ts = ols_theilsen(years, counts)
            res["ols"][:, pi, qi], res["se"][:, pi, qi], res["ts"][:, pi, qi] = b, se, ts
            res["mean"][:, pi, qi] = counts.mean(-1)
            if mk:
                m = mann_kendall(years, counts, ts)
                for k, v in zip(MK_KEYS, (m["s"], m["var_s"], m["n_ns"], m["p"], m["ci_lo"], m["ci_hi"])):
                    res[k][:, pi, qi] = v.to(x.dtype)
            if oob.sum() >= 3:
                b, _, ts = ols_theilsen(years[oob], counts[:, oob])
            else:
                b = ts = torch.full_like(b, float("nan"))
            res["ols_oob"][:, pi, qi], res["ts_oob"][:, pi, qi] = b, ts
    return res
