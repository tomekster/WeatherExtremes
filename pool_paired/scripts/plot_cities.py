"""Per-city paired POOL figures (same design as Vienna) and a cross-city summary of POOL 31 vs POOL 1."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
sys.path.insert(0, S)
import plot_pool_paired as P  # noqa: E402
from plot_pool_paired import read_csv, VAR_COL, INK, INK2, GRID  # noqa: E402
from pool_paired import REFS, VARIANTS, VAR_LABEL, POOL_BASE  # noqa: E402

OUT = f"{S}/figs/cities/"
# (display name, slug, ERA5 cell); Vienna's table lives in the scratch root
CITIES = [("Vienna", "vienna", "48.25°N 16.25°E"), ("New York", "new_york", "40.75°N 74.00°W"),
          ("São Paulo", "sao_paulo", "23.50°S 46.75°W"), ("Lagos", "lagos", "6.50°N 3.50°E"),
          ("Delhi", "delhi", "28.50°N 77.25°E"), ("Sydney", "sydney", "33.75°S 151.00°E")]
PERCS = (("p90", "90th"), ("p99", "99th"))


def csv_path(slug, tag):
    return f"{S}/vienna_pool_paired_{tag}.csv" if slug == "vienna" else f"{S}/cities/{slug}_pool_paired_{tag}.csv"


def city_figures():
    P.OUT = OUT
    for name, slug, cell in CITIES[1:]:
        for tag, plab in PERCS:
            P.fig_city(tag, plab, csv_path(slug, tag), f"{name} (ERA5 {cell}, 1940–2022)", f"fig_{slug}_pool_paired_{tag}")


def summary(pool=31):
    fig, axs = plt.subplots(2, 4, figsize=(12, 8.2), sharey=True, gridspec_kw=dict(wspace=0.10, hspace=0.42))
    for i, (tag, plab) in enumerate(PERCS):
        rows = {slug: read_csv(tag, csv_path(slug, tag)) for _, slug, _ in CITIES}
        pick = lambda slug, ref, v: next(r for r in rows[slug] if r["ref"] == f"{ref[0]}-{ref[1]}"
                                         and int(r["pool"]) == pool and r["v"] == v)
        sel = [pick(s, ref, v) for _, s, _ in CITIES for ref in REFS for v in VARIANTS]
        lo = min(min(r["dbeta"] - r["dbeta_half"] for r in sel), 0); hi = max(max(r["dbeta"] + r["dbeta_half"] for r in sel), 0)
        pad = 0.06 * (hi - lo); lo, hi = np.floor(lo - pad), np.ceil(hi + pad)
        for j, ref in enumerate(REFS):
            ax = axs[i, j]
            for ci, (name, slug, _) in enumerate(CITIES):
                if ci % 2 == 0:
                    ax.axhspan(ci - 0.5, ci + 0.5, color="#f4f3f0", zorder=0, lw=0)
                for k, v in enumerate(VARIANTS):
                    r = pick(slug, ref, v); c = VAR_COL[v]; y = ci + (k - 1.5) * 0.19
                    sig = abs(r["dbeta"]) > r["dbeta_half"]
                    ax.errorbar(r["dbeta"], y, xerr=r["dbeta_half"], fmt="o", ms=4.2, color=c, mfc=c if sig else "white",
                                mec=c, mew=1.0, elinewidth=1.0, capsize=0, zorder=3)
            ax.axvline(0, color=INK2, lw=0.7, zorder=1)
            ax.set_xlim(lo, hi); ax.set_ylim(len(CITIES) - 0.5, -0.5)
            step = 2 if hi - lo <= 10 else 5
            ax.set_xticks([t for t in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step) if lo < t < hi])
            ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            ax.set_title(f"REF {ref[0]}–{ref[1]}", fontsize=9.5, color=INK, pad=4)
            if j == 0:
                ax.set_yticks(range(len(CITIES)))
                ax.set_yticklabels([f"{n}\n{c}" for n, c, in [(n, c) for n, _, c in CITIES]], fontsize=8.5, color=INK)
        axs[i, 0].text(-0.33, 1.10, f"{'ab'[i]}   Days above the {plab} percentile:  Δβ = β(POOL {pool}) − β(POOL {POOL_BASE})",
                       transform=axs[i, 0].transAxes,
                       fontsize=10, color=INK, ha="left", va="bottom")
        for j in range(4):
            axs[i, j].set_xlabel("Δβ (exceedance days per decade)", fontsize=8.5)
    h = [Line2D([], [], color=VAR_COL[v], marker="o", ls="none", ms=6, label=VAR_LABEL[v]) for v in VARIANTS]
    h += [Line2D([], [], color=INK2, marker="o", ls="none", ms=5, label="paired 95% CI excludes 0"),
          Line2D([], [], color=INK2, marker="o", mfc="white", ls="none", ms=5, label="includes 0")]
    fig.legend(handles=h, fontsize=8.5, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.935), frameon=False,
               handletextpad=0.2, columnspacing=1.3)
    fig.suptitle(f"POOL {pool} vs POOL {POOL_BASE} in six cities (ERA5 Tmax 1940–2022): trend difference with its paired 95% CI",
                 fontsize=10.5, color=INK, y=0.995)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}fig_cities_pool_paired_summary.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def city_dbeta_figures():
    P.OUT = OUT
    for name, slug, cell in CITIES[1:]:
        P.fig_vienna_paired_combined(csv_paths={t: csv_path(slug, t) for t in ("p90", "p95", "p99")},
                                     place=f"{name} (ERA5 {cell}, 1940–2022)",
                                     out_name=f"fig_{slug}_pool_paired_dbeta_p90_p95_p99")


if __name__ == "__main__":
    import os; os.makedirs(OUT, exist_ok=True)
    city_figures(); summary(); city_dbeta_figures()
    print("ok")
