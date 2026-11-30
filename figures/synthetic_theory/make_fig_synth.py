"""fig_synth: 2x2 summary of the synthetic sweeps (beta in extremes per decade).
Run from ~/phd/WeatherExtremes2 with PYTHONPATH=~/claude_exp (only reads the zarr to fit the Vienna model).
Writes ~/claude_exp/figs/fig_synth.{png,pdf} (corrected: in-base bootstrap + seasonal-cycle removal)
and fig_synth_conventional.{png,pdf} (no bootstrap, no seasonal removal; panel b reuses the zb run).
"""
import glob
import os
import pickle
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import setup, stationary_std, expected_counts, ols_slope

DATA = os.path.expanduser("~/claude_exp/sweeps_v2/scripts/synthetic_plots/data/")
OUT = os.path.expanduser("~/claude_exp/figs/")
R61, R91 = "1961-1990", "1991-2020"
DEC = 10  # days/yr -> extremes per decade
CTRL = dict(ls=":", lw=1.0, ms=3, mfc="white", mew=0.8)  # alpha=0 control (conventional figure only): dotted, hollow markers
CTRL_MK = {R61: "o", R91: "s"}

v, model = setup()
SIG0, RHO0, ALPHA0 = stationary_std(model), model.model_params.ar_coeffs[0], model.model_params.trend


def load(name):
    """{cell key without sample id: array of OLS slopes (days/yr)}"""
    (path,) = glob.glob(DATA + "*/" + name + ".pkl")
    d = pickle.load(open(path, "rb"))
    g = defaultdict(list)
    for k, val in d.items():
        g[k[:-1]].append(val[0])
    return {k: np.array(x) for k, x in g.items()}


def stats(t, keys):
    a = [t[k] for k in keys]
    return np.array([x.mean() for x in a]) * DEC, np.array([x.std(ddof=1) for x in a]) * DEC, len(a[0])


def theory(alpha, sigma, rho, perc, pool, agg, ref, ds):
    return DEC * ols_slope(expected_counts(model, alpha, sigma, rho, perc, pool, agg, ref, deseason=ds))


def band(ax, x, m, s, c, ls, marker="o", lw=1.4, alpha_fill=0.15):
    ax.plot(x, m, ls=ls, marker=marker, ms=3, color=c, lw=lw)
    ax.fill_between(x, m - s, m + s, color=c, alpha=alpha_fill, lw=0)


def make(corrected):
    ds = corrected
    sfx = "_zb_sc" if corrected else ""
    files = {"a": f"a_data_ar{'_zb_sc' if corrected else ''}_boost5",
             "b": f"b_data_zb{'_sc' if corrected else ''}_boost5",
             "c": f"c_data{sfx}_boost5", "c0": f"c_data{sfx}_alpha0_boost5",
             "d": f"d_data{sfx}", "d0": f"d_data{sfx}_alpha0"}
    info, ctrl_max = {}, {}
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.5))
    th_ls = (0, (3, 2))  # theory: thin dashed
    ref_ls = {R61: "-", R91: "-."}

    # (a) beta vs sigma, colour = alpha, linestyle = REF; PERC=95, POOL=5, AGG=1
    ax = axes[0, 0]
    t = load(files["a"])
    alphas = sorted({k[0] for k in t}); sigmas = sorted({k[2] for k in t})
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(alphas)))
    for a, c in zip(alphas, cols):
        for ref in (R61, R91):
            m, s, n = stats(t, [(a, ref, sg) for sg in sigmas])
            band(ax, sigmas, m, s, c, ref_ls[ref])
            ax.plot(sigmas, [theory(a, sg, RHO0, 0.95, 5, 1, ref, ds) for sg in sigmas], ls=th_ls, color=c, lw=0.8)
    info["a"] = (files["a"], n)
    ax.set_xlabel("σ (°C)"); ax.set_title("(a) PERC=95, POOL=5 d, AGG=1 d", fontsize=8, loc="left")
    h = [Line2D([], [], color=c, lw=1.4, label=f"α={a:.2f}") for a, c in zip(alphas, cols)]
    h += [Line2D([], [], color="k", ls="-", lw=1, label="REF 1961–90"), Line2D([], [], color="k", ls="-.", lw=1, label="REF 1991–2020"),
          Line2D([], [], color="k", ls=th_ls, lw=0.8, label="Gaussian theory")]
    ax.legend(handles=h, fontsize=5.5, ncol=2, frameon=False, title="α (°C yr⁻¹)", title_fontsize=5.5)

    # (b) beta vs rho, colour = AGG, linestyle = alpha; PERC=95, POOL=5, REF 1961-90
    ax = axes[0, 1]
    t = load(files["b"])
    alphas_b = sorted({k[0] for k in t}); rhos = sorted({k[2] for k in t}); aggs = [1, 5, 15, 31]
    cols_agg = dict(zip(aggs, plt.cm.tab10([0, 1, 2, 3])))
    a_style = {alphas_b[0]: ("s", ":"), alphas_b[1]: ("^", "-."), alphas_b[2]: ("o", "-")}
    for a in alphas_b:
        mk, ls = a_style[a]
        for g in aggs:
            m, s, n = stats(t, [(a, g, r) for r in rhos])
            band(ax, rhos, m, s, cols_agg[g], ls, marker=mk, alpha_fill=0.10)
            if a > 0:
                ax.plot(rhos, [theory(a, SIG0, r, 0.95, 5, g, R61, ds) for r in rhos], ls=th_ls, color=cols_agg[g], lw=0.8)
    info["b"] = (files["b"], n)
    ax.set_xlabel("ρ"); ax.set_title("(b) PERC=95, POOL=5 d, REF 1961–90" + ("" if corrected else " (zb run)"),
                                       fontsize=8, loc="left")
    h = [Line2D([], [], color=cols_agg[g], lw=1.4, label=f"AGG={g} d") for g in aggs]
    h += [Line2D([], [], color="k", marker=a_style[a][0], ls=a_style[a][1], ms=3, lw=1, label=f"α={a:.3f}") for a in alphas_b]
    ax.legend(handles=h, fontsize=5.5, ncol=2, frameon=False)

    # (c) beta vs PERC, colour = AGG, linestyle = REF; alpha = fitted (grey: alpha=0); POOL=5
    ax = axes[1, 0]
    t, t0 = load(files["c"]), load(files["c0"])
    percs = sorted({k[0] for k in t}); P = [100 * p for p in percs]
    for g in aggs:
        for ref in (R61, R91):
            m, s, n = stats(t, [(p, g, ref) for p in percs])
            band(ax, P, m, s, cols_agg[g], ref_ls[ref])
            m0, _, n0 = stats(t0, [(p, g, ref) for p in percs])
            ctrl_max["c"] = max(ctrl_max.get("c", 0), np.abs(m0).max())
            if not corrected:
                ax.plot(P, m0, color=cols_agg[g], marker=CTRL_MK[ref], **CTRL)
            ax.plot(P, [theory(ALPHA0, SIG0, RHO0, p, 5, g, ref, ds) for p in percs], ls=th_ls, color=cols_agg[g], lw=0.8)
    info["c"] = (f"{files['c']} + {files['c0']} (α=0)", f"{n} / {n0}")
    ax.set_xlabel("PERC"); ax.set_title(f"(c) α={ALPHA0:.3f} °C yr⁻¹, POOL=5 d", fontsize=8, loc="left")
    h = [Line2D([], [], color=cols_agg[g], lw=1.4, label=f"AGG={g} d") for g in aggs]
    h += [Line2D([], [], color="k", ls="-", lw=1, label="REF 1961–90"), Line2D([], [], color="k", ls="-.", lw=1, label="REF 1991–2020"),
          ] + ([] if corrected else [Line2D([], [], color="k", marker="o", label="α = 0 control (dotted; ○ R61, □ R91)", **CTRL)])
    ax.legend(handles=h, fontsize=5.5, ncol=2, frameon=False)

    # (d) beta vs POOL, colour = PERC; AGG=1, REF 1961-90 (grey: alpha=0)
    ax = axes[1, 1]
    t, t0 = load(files["d"]), load(files["d0"])
    pools = [1, 5, 15, 31]; percs_d = sorted({k[2] for k in t})
    cols_p = plt.cm.plasma(np.linspace(0, 0.85, len(percs_d)))
    for p, c in zip(percs_d, cols_p):
        m, s, n = stats(t, [(b, 1, p) for b in pools])
        band(ax, pools, m, s, c, "-")
        m0, _, n0 = stats(t0, [(b, 1, p) for b in pools])
        ctrl_max["d"] = max(ctrl_max.get("d", 0), np.abs(m0).max())
        if not corrected:
            ax.plot(pools, m0, color=c, marker="o", **CTRL)
        ax.plot(pools, [theory(ALPHA0, SIG0, RHO0, p, b, 1, R61, ds) for b in pools], ls=th_ls, color=c, lw=0.8)
    info["d"] = (f"{files['d']} + {files['d0']} (α=0)", f"{n} / {n0}")
    ax.set_xlabel("POOL (d)"); ax.set_xticks(pools)
    ax.set_title(f"(d) AGG=1 d, REF 1961–90, α={ALPHA0:.3f} °C yr⁻¹", fontsize=8, loc="left")
    h = [Line2D([], [], color=c, lw=1.4, label=f"PERC={int(round(100 * p))}") for p, c in zip(percs_d, cols_p)]
    h += [] if corrected else [Line2D([], [], color="k", marker="o", label="α = 0 control (dotted)", **CTRL)]
    ax.legend(handles=h, fontsize=5.5, ncol=2, frameon=False)

    for ax in axes.flat:
        ax.axhline(0, color="k", lw=0.4)
        ax.set_ylabel("β (extremes decade⁻¹)", fontsize=8)
        ax.tick_params(labelsize=7); ax.xaxis.label.set_size(8)
    fig.tight_layout()
    name = "fig_synth" if corrected else "fig_synth_conventional"
    for ext in ("png", "pdf"):
        fig.savefig(OUT + f"{name}.{ext}", dpi=300)
    info["max |beta| of alpha=0 control (per decade)"] = ({k: round(float(x), 2) for k, x in ctrl_max.items()}, "")
    return name, info


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for corr in (True, False):
        name, info = make(corr)
        print(name)
        for k, (f, n) in info.items():
            print(f"  ({k}) {f}: n={n}")
