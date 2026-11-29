import numpy as np, numba
from src.synthetic_vienna.exceedances import pooled_window

@numba.njit(cache=True)
def _kernel(L, lab, x, js, ny, tgt_hi, tgt_lo, frac):
    # L, lab: (365, N) descending; x: (nj, 365); tgt_*: (nq,) descending indices; returns (nq, nj, 365) rates
    nd, N = L.shape; nq = tgt_hi.shape[0]; nj = js.shape[0]
    tmax = max(tgt_hi.max(), tgt_lo.max())
    out = np.zeros((nq, nj, nd))
    for d in range(nd):
        for jj in range(nj):
            j = js[jj]; xv = x[jj, d]
            for k in range(ny):
                if k == j: continue
                cw = 0
                vhi = np.empty(nq); vlo = np.empty(nq)
                for i in range(N):
                    y = lab[d, i]
                    prev = cw
                    cw += 0 if y == j else (2 if y == k else 1)
                    if cw == prev: continue
                    for qi in range(nq):
                        if prev < tgt_hi[qi] + 1 <= cw: vhi[qi] = L[d, i]
                        if prev < tgt_lo[qi] + 1 <= cw: vlo[qi] = L[d, i]
                    if cw > tmax: break
                for qi in range(nq):
                    thr = vhi[qi] + frac[qi] * (vlo[qi] - vhi[qi])
                    if xv >= thr: out[qi, jj, d] += 1.0
    return out / (ny - 1)

def nb_in_base_rates(reference_agg, in_base_agg, ref_rows, w, percentiles):
    ny = reference_agg.shape[0]
    vals = pooled_window(reference_agg, w).transpose(1, 0, 2).reshape(365, ny * w)
    order = np.argsort(-vals, axis=1)
    L = np.take_along_axis(vals, order, axis=1); lab = np.repeat(np.arange(ny), w)[order]
    N = ny * w; hs = np.array(percentiles) * (N - 1); a = np.floor(hs).astype(np.int64)
    frac = hs - a; t_hi = N - 1 - a; t_lo = np.where(frac > 0, N - 2 - a, t_hi)
    r = _kernel(L, lab, np.ascontiguousarray(in_base_agg), np.asarray(ref_rows, np.int64), ny, t_hi, t_lo, frac)
    return {q: r[i] for i, q in enumerate(percentiles)}
