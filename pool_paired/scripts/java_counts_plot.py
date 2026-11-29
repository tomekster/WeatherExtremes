"""Yearly exceedance counts at East Java (7.25°S 112.00°E), 1940-2022, one line per reference period
(POOL 5, in-base bootstrap, no seasonal-mean removal), with OLS fits. Also writes every configuration's counts to CSV."""
import sys, csv, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
sys.path.insert(0, S)
from plot_pool_paired import INK, INK2, GRID  # noqa: E402  (also sets rcParams)
from pool_paired import REFS, ols  # noqa: E402
K, POOL, V = 0, 5, (False, True)
cc = np.load(f"{S}/candidates/cand_counts.npy", allow_pickle=True).item()
years = np.arange(1940, 2023); x = years.astype(float)
REF_COL = {(1961, 1990): "#e8590c", (1971, 2000): "#d4a017", (1981, 2010): "#3d8fd1", (1991, 2020): "#1a3f8f"}
PERCS = ((0.90, "90th"), (0.95, "95th"), (0.99, "99th"))
fig, axs = plt.subplots(3, 1, figsize=(10.5, 10.2), sharex=True, gridspec_kw=dict(hspace=0.28))
for ax, (p, plab), letter in zip(axs, PERCS, "abc"):
    labels = []
    for ref in REFS:
        y = cc[(K, p)][0][(ref, POOL, V)]; c = REF_COL[ref]
        b, h, _ = ols(y, x)
        ax.plot(years, y, color=c, lw=1.1, alpha=0.9)
        fit = y.mean() + b / 10 * (x - x.mean())
        ax.plot(years, fit, color=c, lw=1.8, ls=(0, (5, 2.5)))
        labels.append([fit[-1], f"REF {ref[0]}–{ref[1]}: {b:+.1f} ± {h:.1f}", c])
    ax.axhline(365 * (1 - p), color=INK2, lw=0.7, ls=":")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(bottom=0)
    gap = 0.075 * ax.get_ylim()[1]                       # keep the end labels apart
    labels.sort(key=lambda t: t[0])
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + gap)
    for yl, txt, c in labels:
        ax.text(2023.3, yl, txt, color=c, va="center", fontsize=8)
    ax.set_ylabel("exceedance days per year")
    ax.set_title(f"{letter}   Days above the {plab} percentile (dashed: OLS fit, trend ± 95% CI in days per decade; dotted: nominal 365·(1−p))",
                 loc="left", fontsize=9.5, color=INK)
axs[-1].set_xlabel("year"); axs[-1].set_xlim(1939, 2022.5)
fig.subplots_adjust(right=0.8)
fig.suptitle("East Java (ERA5 7.25°S 112.00°E): yearly exceedance counts, POOL 5, in-base bootstrap, "
             "one line per reference period", fontsize=10, color=INK, y=0.95)
for ext in ("png", "pdf"):
    fig.savefig(f"{S}/figs/sign_change/fig_east_java_yearly_counts.{ext}", dpi=200, bbox_inches="tight")
with open(f"{S}/candidates/east_java_yearly_counts.csv", "w", newline="") as f:
    w = csv.writer(f); keys = [(p, ref, pool, v) for p, _ in PERCS for (ref, pool, v) in cc[(K, p)][0]]
    w.writerow(["year"] + [f"P{int(p*100)}_REF{r[0]}-{r[1]}_POOL{pool}_{'deseason' if v[0] else 'raw'}{'_bootstrap' if v[1] else ''}"
                           for p, r, pool, v in keys])
    for i, yr in enumerate(years):
        w.writerow([yr] + [f"{cc[(K, p)][0][(r, pool, v)][i]:.3f}".rstrip("0").rstrip(".") for p, r, pool, v in keys])
