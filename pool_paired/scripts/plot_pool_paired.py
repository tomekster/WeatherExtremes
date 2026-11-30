"""Figures for the paired POOL comparison (Vienna and Europe)."""
import csv, sys
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy import stats

S = "/tmp/claude-0/-home-claude-WeatherExtremes/ea19fd9d-3762-5baf-a630-bd5b0473ad81/scratchpad"
OUT = f"{S}/figs/"
sys.path.insert(0, S)
from pool_paired import REFS, POOLS, POOL_BASE, VARIANTS, VAR_LABEL, ols  # noqa: E402

OTHERS = [p for p in POOLS if p != POOL_BASE]

# Colour-blind-checked categorical order (validated: adjacent CVD dE >= 9.2)
VAR_COL = {(False, False): "#eda100", (True, False): "#2a78d6", (False, True): "#eb6834", (True, True): "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
DIV = LinearSegmentedColormap.from_list("div", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f5a8a7", "#e34948", "#8a1c1c"])


def read_csv(tag, path=None):
    rows = list(csv.DictReader(open(path or f"{S}/vienna_pool_paired_{tag}.csv")))
    for r in rows:
        for k in r:
            if k not in ("ref", "deseason", "bootstrap"):
                r[k] = float(r[k])
        r["v"] = (r["deseason"] == "True", r["bootstrap"] == "True")
    return rows


def layout():
    """x position of (ref, pool, variant) and the tick/label positions, as in fig_vienna_trends."""
    pos, xt, xtl, centres, seps, x = {}, [], [], [], [], 0.0
    for ref in REFS:
        start = x
        for pool in POOLS:
            for k, v in enumerate(VARIANTS):
                pos[(ref, pool, v)] = x + (k - 1.5) * 0.19
            xt.append(x); xtl.append(str(pool)); x += 1.0
        centres.append(((start + x - 1.0) / 2, ref)); seps.append(x - 0.5 + 0.35); x += 0.7
    return pos, xt, xtl, centres, seps[:-1], x - 1.2


def fig_vienna(tag, perc_label):
    fig_city(tag, perc_label, None, "Vienna (ERA5, 1940–2022)", f"fig_vienna_pool_paired_{tag}")


def fig_city(tag, perc_label, csv_path, place, out_name):
    rows = read_csv(tag, csv_path)
    pos, xt, xtl, centres, seps, xmax = layout()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True, gridspec_kw=dict(hspace=0.28))
    top = max(r["beta"] + r["beta_half"] for r in rows)
    bottom = min(r["beta"] - r["beta_half"] for r in rows)
    span = np.ceil(max(top, 0) * 1.08 * 2) / 2
    floor = np.floor(min(bottom, 0) * 1.08 * 2) / 2
    base = {(r["ref"], r["v"]): r["beta_half"] for r in rows if int(r["pool"]) == POOL_BASE}
    naive_max = 0.0
    for r in rows:
        ref = tuple(int(y) for y in r["ref"].split("-")); x = pos[(ref, int(r["pool"]), r["v"])]; c = VAR_COL[r["v"]]
        a1.errorbar(x, r["beta"], yerr=r["beta_half"], fmt="o", ms=4.5, color=c, elinewidth=1.0, capsize=0, zorder=3)
        if int(r["pool"]) == POOL_BASE:
            a2.plot(x, 0, "_", ms=7, mew=1.6, color=c, zorder=3)
            continue
        naive = np.hypot(r["beta_half"], base[(r["ref"], r["v"])]); naive_max = max(naive_max, naive + abs(r["dbeta"]))
        a2.plot([x, x], [r["dbeta"] - naive, r["dbeta"] + naive], color="#dddcd6", lw=3.2, solid_capstyle="butt", zorder=2)
        sig = abs(r["dbeta"]) > r["dbeta_half"]
        a2.errorbar(x, r["dbeta"], yerr=r["dbeta_half"], fmt="o", ms=4.5, color=c, mfc=c if sig else "white",
                    mec=c, mew=1.0, elinewidth=1.0, capsize=0, zorder=3)
    lim = np.ceil(naive_max * 1.1 * 2) / 2
    a1.set_ylim(floor, span); a2.set_ylim(-lim, lim)
    if floor < 0:
        a1.axhline(0, color=INK2, lw=0.7)
    for a in (a1, a2):
        a.set_xlim(-0.6, xmax + 0.6)
        a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
        for s in seps:
            a.axvline(s, color=GRID, lw=0.8)
    a2.axhline(0, color=INK2, lw=0.7)
    for xc, ref in centres:
        a1.text(xc, 1.02, f"Reference period {ref[0]}–{ref[1]}", transform=a1.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=9, color=INK)
    a1.set_ylabel("β (exceedance days per decade)")
    a2.set_ylabel(f"Δβ = β(POOL) − β(POOL {POOL_BASE})\n(exceedance days per decade)")
    a2.set_xticks(xt); a2.set_xticklabels(xtl); a1.tick_params(labelbottom=True)
    a1.set_xticks(xt); a1.set_xticklabels(xtl)
    a2.set_xlabel("Pooling window POOL (days)")
    a1.set_title("a   Trend of each configuration, with its own 95% CI", loc="left", fontsize=9.5,
                 pad=22, color=INK)
    a2.set_title(f"b   Difference from POOL {POOL_BASE}, with the paired 95% CI (trend of the yearly difference series)", loc="left",
                 fontsize=9.5, color=INK)
    h = [Line2D([], [], color=VAR_COL[v], marker="o", ls="none", ms=6, label=VAR_LABEL[v]) for v in VARIANTS]
    fig.legend(handles=h, fontsize=8.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.925), frameon=False,
               handletextpad=0.2, columnspacing=1.6)
    h2 = [Line2D([], [], color=INK2, marker="o", ls="none", ms=5, label="paired 95% CI excludes 0"),
          Line2D([], [], color=INK2, marker="o", mfc="white", ls="none", ms=5, label="paired 95% CI includes 0"),
          Line2D([], [], color="#dddcd6", lw=3.2, label="95% CI if the two trends were independent"),
          Line2D([], [], color=INK2, marker="_", ls="none", ms=7, mew=1.6, label=f"POOL {POOL_BASE} (reference)")]
    a2.legend(handles=h2, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False,
              handletextpad=0.3, columnspacing=1.2)
    fig.suptitle(f"{place}, days above the {perc_label} percentile: individual vs paired uncertainty",
                 fontsize=10, y=1.0, color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}{out_name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_vienna_paired_combined(percs=(("p90", "90th"), ("p95", "95th"), ("p99", "99th")), csv_paths=None,
                               place="Vienna (ERA5, 1940–2022)", out_name=None):
    """Δβ vs POOL_BASE with the paired 95% CI, one panel per percentile, all on the same y scale.
    csv_paths: {tag: path} (default: the Vienna tables)."""
    csv_paths = csv_paths or {}
    tabs = {tag: read_csv(tag, csv_paths.get(tag)) for tag, _ in percs}
    nb = [r for t in tabs.values() for r in t if int(r["pool"]) != POOL_BASE]
    lo = min(0.0, min(r["dbeta"] - r["dbeta_half"] for r in nb)); hi = max(0.0, max(r["dbeta"] + r["dbeta_half"] for r in nb))
    pad = 0.06 * (hi - lo); ylim = (np.floor((lo - pad) * 4) / 4, np.ceil((hi + pad) * 4) / 4)
    pos, xt, xtl, centres, seps, xmax = layout()
    n = len(percs)
    fig, axs = plt.subplots(n, 1, figsize=(11.5, 3.5 * n), sharex=True, gridspec_kw=dict(hspace=0.22))
    fig.subplots_adjust(top=1 - 1.2 / (3.5 * n))
    for ax, (tag, plab), letter in zip(axs, percs, "abcdef"):
        rows = tabs[tag]
        for r in rows:
            ref = tuple(int(y) for y in r["ref"].split("-")); x = pos[(ref, int(r["pool"]), r["v"])]; c = VAR_COL[r["v"]]
            if int(r["pool"]) == POOL_BASE:
                ax.plot(x, 0, "_", ms=7, mew=1.6, color=c, zorder=3)
                continue
            sig = abs(r["dbeta"]) > r["dbeta_half"]
            ax.errorbar(x, r["dbeta"], yerr=r["dbeta_half"], fmt="o", ms=4.5, color=c, mfc=c if sig else "white",
                        mec=c, mew=1.0, elinewidth=1.0, capsize=0, zorder=3)
        ax.set_ylim(*ylim); ax.set_xlim(-0.6, xmax + 0.6)
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sx in seps:
            ax.axvline(sx, color=GRID, lw=0.8)
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_ylabel(f"Δβ = β(POOL) − β(POOL {POOL_BASE})\n(exceedance days per decade)")
        ax.set_title(f"{letter}   Days above the {plab} percentile", loc="left", fontsize=9.5, color=INK,
                     pad=22 if letter == "a" else 6)
        ax.set_xticks(xt); ax.set_xticklabels(xtl); ax.tick_params(labelbottom=True)
    for xc, ref in centres:
        axs[0].text(xc, 1.02, f"Reference period {ref[0]}–{ref[1]}", transform=axs[0].get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9, color=INK)
    axs[-1].set_xlabel("Pooling window POOL (days)")
    h = [Line2D([], [], color=VAR_COL[v], marker="o", ls="none", ms=6, label=VAR_LABEL[v]) for v in VARIANTS]
    fig.legend(handles=h, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.35 / fig.get_figheight()),
               frameon=False, handletextpad=0.2, columnspacing=1.6)
    h2 = [Line2D([], [], color=INK2, marker="o", ls="none", ms=5, label="paired 95% CI excludes 0"),
          Line2D([], [], color=INK2, marker="o", mfc="white", ls="none", ms=5, label="paired 95% CI includes 0"),
          Line2D([], [], color=INK2, marker="_", ls="none", ms=7, mew=1.6, label=f"POOL {POOL_BASE} (reference)")]
    axs[-1].legend(handles=h2, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False,
                  handletextpad=0.3, columnspacing=1.2)
    fig.suptitle(f"{place}: trend difference from POOL {POOL_BASE}, with the paired 95% CI "
                 "(trend of the yearly difference series)", fontsize=10, y=1.0, color=INK)
    for ext_ in ("png", "pdf"):
        fig.savefig(f"{OUT}{out_name or "fig_vienna_pool_paired_dbeta_" + "_".join(t for t, _ in percs)}.{ext_}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Per-percentile layout constants of the pair example (P90 keeps the values of the original one-column figure)
EXAMPLE = {"p90": dict(label_dy=-4, d_top=7), "p99": dict(label_dy=0, d_top=11)}


def _example_column(a1, a2, tag, ylabels):
    counts = np.load(f"{S}/vienna_counts_{tag}.npy", allow_pickle=True).item()
    C = counts["1981-2010|11"]; years = np.arange(1940, 2023); x = years.astype(float)
    a5, a31 = C[POOL_BASE], C[31]; d = a31 - a5
    for c, col, lab in ((a5, "#2a78d6", f"POOL {POOL_BASE}"), (a31, "#eb6834", "POOL 31")):
        fit = np.polyval(np.polyfit(x, c, 1), x)
        a1.plot(years, c, color=col, lw=1.4, label=lab)
        a1.plot(years, fit, color=col, lw=1.0, ls="--")
        sd = np.std(c - fit, ddof=2)
        a1.fill_between(years, fit - sd, fit + sd, color=col, alpha=0.15, lw=0, zorder=1)
    b5, h5, _ = ols(a5, x); b31, h31, _ = ols(a31, x); bd, hd, _ = ols(d, x)
    r5 = np.std(a5 - np.polyval(np.polyfit(x, a5, 1), x), ddof=2)
    rd = np.std(d - np.polyval(np.polyfit(x, d, 1), x), ddof=2)
    a1.text(0.01, 0.97, f"POOL {POOL_BASE}:  β = {b5:.2f} ± {h5:.2f} per decade\nPOOL 31: β = {b31:.2f} ± {h31:.2f} per decade\n"
            f"correlation of the two series r = {np.corrcoef(a5, a31)[0, 1]:.3f}", transform=a1.transAxes, va="top",
            fontsize=8.5, color=INK, linespacing=1.4)
    a1.text(years[-1] + 0.8, a5[-1], f"POOL {POOL_BASE}", color="#2a78d6", va="center", fontsize=8.5)
    a1.text(years[-1] + 0.8, a31[-1] + EXAMPLE[tag]["label_dy"], "POOL 31", color="#eb6834", va="center", fontsize=8.5)
    a2.axhline(0, color=INK2, lw=0.7)
    a2.plot(years, d, color=INK, lw=1.2)
    dfit = np.polyval(np.polyfit(x, d, 1), x)
    a2.plot(years, dfit, color=INK, lw=1.0, ls="--")
    a2.fill_between(years, dfit - rd, dfit + rd, color=INK2, alpha=0.18, lw=0, zorder=1)
    a2.text(0.01, 0.95, f"Δβ = {bd:+.2f} ± {hd:.2f} per decade (paired 95% CI)\n"
            f"residual SD {rd:.1f} days, against {r5:.1f} days for one series", transform=a2.transAxes, va="top",
            fontsize=8.5, color=INK, linespacing=1.4)
    if ylabels:
        a1.set_ylabel("Exceedance days per year")
        a2.set_ylabel(f"POOL 31 − POOL {POOL_BASE}\n(days per year)")
    a2.set_ylim(d.min() - 1.5, d.max() + EXAMPLE[tag]["d_top"])
    for a in (a1, a2):
        a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    a1.axvspan(1981, 2010, color="#f0efec", zorder=0); a2.axvspan(1981, 2010, color="#f0efec", zorder=0)
    a1.text(1995.5, a1.get_ylim()[1], "reference period", ha="center", va="top", fontsize=8, color=INK2)
    a2.set_xlim(1939, 2027)


def fig_example():
    """Vienna, REF 1981-2010, both corrections: POOL 31 vs POOL 1 at P90 (left) and P99 (right)."""
    fig, axs = plt.subplots(2, 2, figsize=(15, 6.6), sharex="col",
                            gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.12, wspace=0.13))
    for j, (tag, plab) in enumerate((("p90", "90th"), ("p99", "99th"))):
        _example_column(axs[0, j], axs[1, j], tag, ylabels=(j == 0))
        axs[0, j].set_title(f"{'ab'[j]}   Days above the {plab} percentile", loc="left", fontsize=9.5, color=INK, pad=6)
    fig.suptitle("Why the paired interval is narrower: Vienna, REF 1981–2010, seasonal mean removed + bootstrap\n"
                 "dashed: OLS trend · shaded: ± 1 residual standard deviation around it",
                 fontsize=10, color=INK, y=1.01)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}fig_vienna_pool_pair_example.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def europe():
    r = np.load(f"{S}/europe_paired_p90.npz"); R = r["res"]; K = list(r["keys"]); lat, lon = r["lat"], r["lon"]
    lsm = xr.open_zarr(f"{S}/lsm.zarr", consolidated=False)["land_sea_mask"]
    lsm = lsm.assign_coords(longitude=(((lsm.longitude + 180) % 360) - 180)).sortby("longitude").sortby("latitude")
    land = lsm.sel(latitude=xr.DataArray(lat, dims="y"), longitude=xr.DataArray(lon, dims="x"), method="nearest").values > 0.5
    fine = lsm.sel(latitude=slice(33, 73), longitude=slice(-13, 43))
    k = {n: K.index(n) for n in K}
    tcrit = stats.t.ppf(0.975, 81)

    def fdr_sig(d, h):  # Benjamini-Hochberg over land points, alpha_FDR = 0.10 (Wilks 2016)
        p = 2 * stats.t.sf(np.abs(d) / (h / tcrit), 81)
        pl = np.sort(p[land]); m = len(pl)
        ok = pl[pl <= 0.10 * np.arange(1, m + 1) / m]
        return (p <= (ok.max() if len(ok) else -1)) & land

    refs = [tuple(x) for x in r["refs"]]; vb = VARIANTS.index((True, True))
    levels = np.round(np.arange(-1.4, 1.41, 0.2), 1); norm = BoundaryNorm(levels, DIV.N, extend="both")
    fig, axs = plt.subplots(2, 3, figsize=(9.4, 7.4), gridspec_kw=dict(wspace=0.05, hspace=0.18))
    for a, ref in enumerate(refs):
        for c, p in enumerate(OTHERS):
            ax = axs[a, c]; ip = POOLS.index(p)
            d = R[:, :, a, vb, ip, k["dbeta"]]; h = R[:, :, a, vb, ip, k["dbeta_half"]]
            ax.set_facecolor("#f7f7f5")
            m = ax.pcolormesh(lon, lat, np.where(land, d, np.nan), cmap=DIV, norm=norm, shading="nearest")
            ax.contour(fine.longitude, fine.latitude, fine.values, levels=[0.5], colors=INK2, linewidths=0.4)
            sig = fdr_sig(d, h); jj, ii = np.meshgrid(lon, lat)
            ax.plot(jj[sig], ii[sig], ".", color=INK, ms=2.2)
            ax.plot(16.37, 48.21, marker="*", ms=9, mfc="white", mec=INK, mew=0.8)
            ax.set_xlim(-11, 41); ax.set_ylim(35, 71); ax.set_aspect(1 / np.cos(np.deg2rad(53)))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True); s.set_color(GRID)
            share = sig[land].mean(); med = np.median(d[land])
            ax.set_xlabel(f"median {med:+.2f} · {share:.0%} significant", fontsize=8.5, color=INK2, labelpad=3)
            if a == 0:
                ax.set_title(f"POOL {p} − POOL {POOL_BASE}", fontsize=9.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"REF {ref[0]}–{ref[1]}", fontsize=9.5, color=INK)
    cb = fig.colorbar(m, ax=axs, orientation="horizontal", fraction=0.035, pad=0.05, aspect=45, ticks=levels)
    cb.set_label(f"Δβ relative to POOL {POOL_BASE} (exceedance days per decade)\ndots: paired 95% CI excludes 0 (FDR 10%) · star: Vienna",
                 fontsize=8.5, color=INK)
    cb.outline.set_visible(False)
    fig.suptitle("Europe, 2° land points: ERA5 Tmax 1940–2022, P90,\nseasonal mean removed + in-base bootstrap",
                 fontsize=10, color=INK, y=0.97)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}fig_europe_pool_paired_p90.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Summary across all four variants, with Vienna's own values
    vrows = read_csv("p90")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1.7, 1], hspace=0.1))
    x, xt, xtl, centres = 0.0, [], [], []
    for a, ref in enumerate(refs):
        start = x
        for p in OTHERS:
            ip = POOLS.index(p)
            for b, v in enumerate(VARIANTS):
                xx = x + (b - 1.5) * 0.19; col = VAR_COL[v]
                d = R[:, :, a, b, ip, k["dbeta"]]; h = R[:, :, a, b, ip, k["dbeta_half"]]
                lo, med, hi = np.percentile(d[land], [10, 50, 90])
                a1.plot([xx, xx], [lo, hi], color=col, lw=1.2)
                a1.plot(xx, med, "o", color=col, ms=5)
                vr = next(q for q in vrows if q["ref"] == f"{ref[0]}-{ref[1]}" and int(q["pool"]) == p and q["v"] == v)
                a1.plot(xx + 0.07, vr["dbeta"], marker="*", ms=7, mfc="white", mec=INK, mew=0.6, ls="none")
                sig = fdr_sig(d, h)
                a2.bar(xx, 100 * sig[land].mean(), width=0.17, color=col)
            xt.append(x); xtl.append(f"{p} − {POOL_BASE}"); x += 1.0
        centres.append(((start + x - 1.0) / 2, ref)); x += 0.6
    a1.axhline(0, color=INK2, lw=0.7)
    for a in (a1, a2):
        a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    a1.axvline(2.8, color=GRID, lw=0.8); a2.axvline(2.8, color=GRID, lw=0.8)
    for xc, ref in centres:
        a1.text(xc, 1.02, f"Reference period {ref[0]}–{ref[1]}", transform=a1.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=9, color=INK)
    a1.set_ylabel(f"Δβ relative to POOL {POOL_BASE}\n(exceedance days per decade)")
    a2.set_ylabel("Land points with paired\nCI excluding 0 (%, FDR 10%)")
    a2.set_ylim(0, 100); a2.set_xticks(xt); a2.set_xticklabels(xtl); a2.set_xlabel("Pooling windows compared (days)")
    h = [Line2D([], [], color=VAR_COL[v], marker="o", lw=1.2, ms=5, label=VAR_LABEL[v]) for v in VARIANTS]
    h += [Line2D([], [], marker="*", ms=8, mfc="white", mec=INK, mew=0.6, ls="none", label="Vienna (48.25°N 16.25°E)")]
    fig.legend(handles=h, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.93), frameon=False,
               handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("Median and 10–90% range of Δβ over 258 European land points (2° grid), P90, ERA5 1940–2022",
                 fontsize=9.5, color=INK, y=1.03)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}fig_europe_pool_paired_summary_p90.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import os; os.makedirs(OUT, exist_ok=True)
    fig_vienna("p90", "90th"); fig_vienna("p99", "99th"); fig_vienna_paired_combined(); fig_example(); europe()
    print("ok")
