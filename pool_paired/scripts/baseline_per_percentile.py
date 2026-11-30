"""One baseline per percentile: within each percentile, every configuration is compared with the ETCCDI-style
configuration at that percentile (REF 1961-1990, POOL 5, in-base bootstrap, no seasonal-mean removal) at the same
location. Counts stay in exceedance days; nothing is compared across percentiles.
Uses the yearly counts saved by vienna_paired.py / cities_paired.py."""
import csv, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
sys.path.insert(0, S)
from pool_paired import REFS, POOLS, VARIANTS, VAR_LABEL, ols  # noqa: E402
from plot_pool_paired import layout, VAR_COL, INK, INK2, GRID  # noqa: E402
from plot_cities import CITIES  # noqa: E402

PERCS = (("p90", 0.90, "90th"), ("p95", 0.95, "95th"), ("p99", 0.99, "99th"))
BASE_REF, BASE_POOL, BASE_V = (1961, 1990), 5, (False, True)  # REF, POOL, (seasonal-mean removal, in-base bootstrap)
OUT_FIG, OUT_TAB = f"{S}/figs/baseline_per_percentile/", f"{S}/baseline_per_percentile/"
YEARS = np.arange(1940, 2023)


def counts_path(slug, tag):
    return f"{S}/vienna_counts_{tag}.npy" if slug == "vienna" else f"{S}/cities/{slug}_counts_{tag}.npy"


def rates(slug):
    """{(tag, ref, pool, variant): yearly exceedance count (days)}"""
    R = {}
    for tag, p, _ in PERCS:
        C = np.load(counts_path(slug, tag), allow_pickle=True).item()
        for ref in REFS:
            for v in VARIANTS:
                for pool in POOLS:
                    R[(tag, ref, pool, v)] = C[f"{ref[0]}-{ref[1]}|{int(v[0])}{int(v[1])}"][pool]
    return R


def table(slug):
    R = rates(slug); x = YEARS.astype(float)
    rows = []
    for (tag, ref, pool, v), y in R.items():
        key_b = (tag, BASE_REF, BASE_POOL, BASE_V); B = R[key_b]
        b, h, _ = ols(y, x); d, dh, r1 = ols(y - B, x)
        rows.append(dict(perc=tag, ref=f"{ref[0]}-{ref[1]}", deseason=v[0], bootstrap=v[1], pool=pool,
                         beta=b, beta_half=h, dbeta=d, dbeta_half=dh, r1_diff=r1,
                         corr_with_base=np.corrcoef(y, B)[0, 1] if (tag, ref, pool, v) != key_b else 1.0,
                         mean_count=y.mean(), is_baseline=(tag, ref, pool, v) == key_b))
    with open(f"{OUT_TAB}{slug}_baseline_per_percentile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def figure(name, slug, cell, rows):
    pos, xt, xtl, centres, seps, xmax = layout()
    lo = min(0.0, min(r["dbeta"] - r["dbeta_half"] for r in rows)); hi = max(0.0, max(r["dbeta"] + r["dbeta_half"] for r in rows))
    pad = 0.06 * (hi - lo); step = 1 if hi - lo < 8 else 2
    ylim = (np.floor((lo - pad) / step) * step, np.ceil((hi + pad) / step) * step)
    n = len(PERCS)
    fig, axs = plt.subplots(n, 1, figsize=(12.2, 3.5 * n), sharex=True, gridspec_kw=dict(hspace=0.22))
    fig.subplots_adjust(top=1 - 1.45 / (3.5 * n))
    for ax, (tag, _, plab), letter in zip(axs, PERCS, "abc"):
        base = next(r for r in rows if r["perc"] == tag and r["is_baseline"])
        for r in (q for q in rows if q["perc"] == tag):
            ref = tuple(int(y) for y in r["ref"].split("-")); v = (r["deseason"], r["bootstrap"])
            x = pos[(ref, r["pool"], v)]; c = VAR_COL[v]
            if r is base:
                ax.plot(x, 0, marker="*", ms=13, mfc=c, mec=INK, mew=0.7, zorder=4)
                continue
            sig = abs(r["dbeta"]) > r["dbeta_half"]
            ax.errorbar(x, r["dbeta"], yerr=r["dbeta_half"], fmt="o", ms=4.5, color=c, mfc=c if sig else "white",
                        mec=c, mew=1.0, elinewidth=1.0, capsize=0, zorder=3)
        ax.set_ylim(*ylim); ax.set_xlim(-0.6, xmax + 0.6)
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sx in seps:
            ax.axvline(sx, color=GRID, lw=0.8)
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_ylabel("Δβ = β − β(baseline)\n(exceedance days per decade)")
        bb = base["beta"]
        ax2 = ax.secondary_yaxis("right", functions=(lambda d, bb=bb: d + bb, lambda y, bb=bb: y - bb))
        ax2.set_ylabel("absolute trend β\n(exceedance days per decade)", color=INK2)
        ax2.tick_params(colors=INK2)
        if ylim[0] < -bb < ylim[1]:  # level where the absolute trend would be zero
            ax.axhline(-bb, color=INK2, lw=0.7, ls=(0, (2, 3)))
            ax.text(xmax + 0.5, -bb, "β = 0", ha="right", va="bottom", fontsize=7.5, color=INK2)
        ax.set_title(f"{letter}   Days above the {plab} percentile.  Baseline (star): {base['mean_count']:.1f} days per year "
                     f"on average, trend β = {base['beta']:.2f} ± {base['beta_half']:.2f} days per decade",
                     loc="left", fontsize=9.5, color=INK,
                     pad=22 if letter == "a" else 6)
        ax.set_xticks(xt); ax.set_xticklabels(xtl); ax.tick_params(labelbottom=True)
    for xc, ref in centres:
        axs[0].text(xc, 1.02, f"Reference period {ref[0]}–{ref[1]}", transform=axs[0].get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9, color=INK)
    axs[-1].set_xlabel("Pooling window POOL (days)")
    h = [Line2D([], [], color=VAR_COL[v], marker="o", ls="none", ms=6, label=VAR_LABEL[v]) for v in VARIANTS]
    fig.legend(handles=h, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.62 / fig.get_figheight()),
               frameon=False, handletextpad=0.2, columnspacing=1.6)
    h2 = [Line2D([], [], color=INK2, marker="o", ls="none", ms=5, label="paired 95% CI excludes 0"),
          Line2D([], [], color=INK2, marker="o", mfc="white", ls="none", ms=5, label="paired 95% CI includes 0"),
          Line2D([], [], color=VAR_COL[BASE_V], marker="*", mec=INK, mew=0.7, ls="none", ms=11,
                 label="baseline of each percentile: REF 1961–1990, POOL 5, in-base bootstrap (ETCCDI-style)")]
    axs[-1].legend(handles=h2, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False,
                   handletextpad=0.3, columnspacing=1.2)
    fig.suptitle(f"{name} (ERA5 {cell}, 1940–2022): trend difference from the ETCCDI-style configuration of the same "
                 "percentile,\nwith the paired 95% CI (trend of the yearly difference series)", fontsize=10, y=1.0, color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_FIG}fig_{slug}_baseline_per_percentile_p90_p95_p99.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_FIG, exist_ok=True); os.makedirs(OUT_TAB, exist_ok=True)
    for name, slug, cell in CITIES:
        rows = table(slug)
        figure(name, slug, cell, rows)
        nb = [r for r in rows if not r["is_baseline"]]
        sig = sum(abs(r["dbeta"]) > r["dbeta_half"] for r in nb)
        cor = {t: np.median([r["corr_with_base"] for r in nb if r["perc"] == t]) for t, _, _ in PERCS}
        hw = {t: np.median([r["dbeta_half"] for r in nb if r["perc"] == t]) for t, _, _ in PERCS}
        bh = {t: np.median([r["beta_half"] for r in nb if r["perc"] == t]) for t, _, _ in PERCS}
        print(f"{slug:10s} sig {sig}/{len(nb)}; corr med "
              + " ".join(f"{t}:{cor[t]:.2f}" for t in cor) + "; paired half med "
              + " ".join(f"{t}:{hw[t]:.1f}" for t in hw) + "; own half med " + " ".join(f"{t}:{bh[t]:.1f}" for t in bh))
