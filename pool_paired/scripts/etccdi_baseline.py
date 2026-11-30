"""Single-baseline version of the paired comparison: every configuration is compared with one fixed ETCCDI-style
baseline (P90, REF 1961-1990, POOL 5, in-base bootstrap, no seasonal-mean removal) at the same location.
Counts are normalised by their expected value 365 (1 - p), so trends are in % of the expected frequency per decade
and comparable across percentiles. Uses the yearly counts saved by vienna_paired.py / cities_paired.py."""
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
BASE = ("p90", (1961, 1990), 5, (False, True))  # percentile, REF, POOL, (seasonal-mean removal, in-base bootstrap)
OUT_FIG, OUT_TAB = f"{S}/figs/etccdi/", f"{S}/etccdi/"
YEARS = np.arange(1940, 2023)


def counts_path(slug, tag):
    return f"{S}/vienna_counts_{tag}.npy" if slug == "vienna" else f"{S}/cities/{slug}_counts_{tag}.npy"


def rates(slug):
    """{(tag, ref, pool, variant): yearly count in % of the expected 365 (1 - p) days}"""
    R = {}
    for tag, p, _ in PERCS:
        C = np.load(counts_path(slug, tag), allow_pickle=True).item()
        for ref in REFS:
            for v in VARIANTS:
                for pool in POOLS:
                    R[(tag, ref, pool, v)] = 100 * C[f"{ref[0]}-{ref[1]}|{int(v[0])}{int(v[1])}"][pool] / (365 * (1 - p))
    return R


def table(slug):
    R = rates(slug); x = YEARS.astype(float); B = R[BASE]
    rows = []
    for (tag, ref, pool, v), y in R.items():
        b, h, _ = ols(y, x); d, dh, r1 = ols(y - B, x)
        rows.append(dict(perc=tag, ref=f"{ref[0]}-{ref[1]}", deseason=v[0], bootstrap=v[1], pool=pool,
                         beta=b, beta_half=h, dbeta=d, dbeta_half=dh, r1_diff=r1,
                         corr_with_base=np.corrcoef(y, B)[0, 1] if (tag, ref, pool, v) != BASE else 1.0,
                         mean_rate=y.mean()))
    with open(f"{OUT_TAB}{slug}_etccdi_baseline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def figure(name, slug, cell, rows):
    pos, xt, xtl, centres, seps, xmax = layout()
    base = next(r for r in rows if (r["perc"], r["ref"], r["pool"], (r["deseason"], r["bootstrap"])) ==
                (BASE[0], "1961-1990", BASE[2], BASE[3]))
    lo = min(0.0, min(r["dbeta"] - r["dbeta_half"] for r in rows)); hi = max(0.0, max(r["dbeta"] + r["dbeta_half"] for r in rows))
    pad = 0.06 * (hi - lo); step = 5 if hi - lo > 20 else 2
    ylim = (np.floor((lo - pad) / step) * step, np.ceil((hi + pad) / step) * step)
    n = len(PERCS)
    fig, axs = plt.subplots(n, 1, figsize=(11.5, 3.5 * n), sharex=True, gridspec_kw=dict(hspace=0.22))
    fig.subplots_adjust(top=1 - 1.45 / (3.5 * n))
    for ax, (tag, _, plab), letter in zip(axs, PERCS, "abc"):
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
        ax.set_ylabel("Δβ relative to the baseline\n(% of expected frequency per decade)")
        ax.set_title(f"{letter}   Days above the {plab} percentile", loc="left", fontsize=9.5, color=INK,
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
          Line2D([], [], color=VAR_COL[BASE[3]], marker="*", mec=INK, mew=0.7, ls="none", ms=11,
                 label="baseline: P90, REF 1961–1990, POOL 5, in-base bootstrap (ETCCDI)")]
    axs[-1].legend(handles=h2, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False,
                   handletextpad=0.3, columnspacing=1.2)
    fig.suptitle(f"{name} (ERA5 {cell}, 1940–2022): trend of the normalised exceedance frequency relative to one "
                 f"ETCCDI baseline\nbaseline trend β = {base['beta']:.1f} ± {base['beta_half']:.1f} % of expected "
                 f"frequency per decade; Δβ with the paired 95% CI", fontsize=10, y=1.0, color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_FIG}fig_{slug}_etccdi_baseline_p90_p95_p99.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_FIG, exist_ok=True); os.makedirs(OUT_TAB, exist_ok=True)
    for name, slug, cell in CITIES:
        rows = table(slug)
        figure(name, slug, cell, rows)
        nb = [r for r in rows if r["dbeta_half"] > 0]
        sig = sum(abs(r["dbeta"]) > r["dbeta_half"] for r in nb)
        cor = {t: np.median([r["corr_with_base"] for r in nb if r["perc"] == t]) for t, _, _ in PERCS}
        hw = {t: np.median([r["dbeta_half"] for r in nb if r["perc"] == t]) for t, _, _ in PERCS}
        bh = {t: np.median([r["beta_half"] for r in nb if r["perc"] == t]) for t, _, _ in PERCS}
        print(f"{slug:10s} base β {rows[0]['beta']:.1f}; sig {sig}/{len(nb)}; corr med "
              + " ".join(f"{t}:{cor[t]:.2f}" for t in cor) + "; paired half med "
              + " ".join(f"{t}:{hw[t]:.1f}" for t in hw) + "; own half med " + " ".join(f"{t}:{bh[t]:.1f}" for t in bh))
