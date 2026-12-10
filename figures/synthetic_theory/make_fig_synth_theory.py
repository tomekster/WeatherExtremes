"""fig_synth_theory: theory-only counterpart of fig_synth (paper Fig. 7), from Appendix B of the paper.

Same four panels and settings as make_fig_synth.py (corrected procedure: in-base bootstrap + seasonal-cycle removal),
but every curve is computed from the Gaussian theory instead of simulations:
  * solid / dash-dotted lines: expected OLS slope beta of E[N_y] with the finite-sample threshold correction of
    App. B, Eq. (app_ptilde): p -> p~ with 1 - p~ = (1 - p) + (2p - 1)/(M + 1), M = 30 * POOL (independent pooled
    values). With the in-base bootstrap the in-base years follow the same out-of-base rate, so p~ applies to all years.
  * thin dashed lines: population beta (infinite reference sample, p unchanged) -- the dashed curves of Fig. 7.
  * shading: +-1 sd of beta from the counts alone, Eqs. (app_sd_beta) and (app_var): binomial variance times the
    dispersion factor D of the (aggregated) AR(1) noise; it omits the threshold error shared by all years outside REF.
E[N_y] uses the fitted Vienna mean (3 harmonics + trend), so the seasonal cycle and AGG smoothing are exact
(common.expected_counts); sigma_eff follows Eq. (app_sigma_eff).
Run from ~/phd/WeatherExtremes2 with PYTHONPATH=~/claude_exp. Writes ~/claude_exp/figs/fig_synth_theory.{png,pdf}
and prints the theory next to the simulated means of fig_synth for comparison.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.special import ndtr, ndtri
from scipy.integrate import quad

from common import setup, stationary_std, expected_counts, ols_slope, agg_std_factor

OUT = os.path.expanduser("~/claude_exp/figs/")
R61, R91 = "1961-1990", "1991-2020"
DEC = 10
N_A = 60
S_YY = N_A * (N_A ** 2 - 1) / 12

v, model = setup()
SIG0, RHO0, ALPHA0 = stationary_std(model), model.model_params.ar_coeffs[0], model.model_params.trend


def p_tilde(p, pool):
    """App. B Eq. (app_ptilde): exceedance probability of an estimated threshold, M = 30 * POOL values."""
    M = 30 * pool
    return 1 - ((1 - p) + (2 * p - 1) / (M + 1))


def agg_acf(rho, agg, kmax=364):
    """Lag-k correlation of the AGG-day running mean of a unit AR(1) process, k = 1..kmax."""
    i = np.arange(agg)
    lag = np.arange(1, kmax + 1)[:, None, None] + i[None, :, None] - i[None, None, :]
    cov = (rho ** np.abs(lag)).sum((1, 2)) / agg ** 2
    var0 = (rho ** np.abs(i[:, None] - i[None, :])).sum() / agg ** 2
    return cov / var0


def dispersion(u, r):
    """App. B Eq. (app_var): D for threshold u (standardised) and lag correlations r_k (Gaussian process)."""
    pi = ndtr(-u)
    k = np.arange(1, len(r) + 1)
    C = np.array([quad(lambda s: np.exp(-u ** 2 / (1 + s)) / (2 * np.pi * np.sqrt(1 - s ** 2)), 0, rk)[0]
                  if rk > 1e-12 else 0.0 for rk in r])
    return 1 + 2 / (pi * (1 - pi)) * np.sum((1 - k / 365) * C)


_acf_cache = {}


def theory(alpha, sigma, rho, perc, pool, agg, ref):
    """(beta_finite, beta_population, sd) in extremes per decade."""
    pt = p_tilde(perc, pool)
    b_fin = DEC * ols_slope(expected_counts(model, alpha, sigma, rho, pt, pool, agg, ref, deseason=True))
    b_pop = DEC * ols_slope(expected_counts(model, alpha, sigma, rho, perc, pool, agg, ref, deseason=True))
    key = (round(rho, 6), agg)
    if key not in _acf_cache:
        _acf_cache[key] = agg_acf(rho, agg)
    u = ndtri(pt)                                       # mean threshold position; pi of the mean year
    pi = ndtr(-u)
    sd = DEC * np.sqrt(365 * pi * (1 - pi) * dispersion(u, _acf_cache[key]) / S_YY)
    return b_fin, b_pop, sd


def curves(xs, f):
    r = np.array([f(x) for x in xs])
    return r[:, 0], r[:, 1], r[:, 2]


def draw(ax, x, fin, pop, sd, c, ls, marker="o", fill=0.15):
    ax.plot(x, fin, ls=ls, marker=marker, ms=4, color=c, lw=1.6)
    ax.fill_between(x, fin - sd, fin + sd, color=c, alpha=fill, lw=0)
    ax.plot(x, pop, ls=(0, (3, 2)), color=c, lw=0.9)


FS, FL, FT = 12, 13, 15          # ticks, axis labels, panel letters
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
ref_ls = {R61: "-", R91: "-."}
aggs = [1, 5, 15, 31]
cols_agg = dict(zip(aggs, plt.cm.tab10([0, 1, 2, 3])))
log = []

# (a) beta vs sigma, colour = alpha, linestyle = REF; PERC=95, POOL=5, AGG=1
ax = axes[0, 0]
alphas = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]; sigmas = np.linspace(1.5, 7.5, 13)
cols = plt.cm.viridis(np.linspace(0, 0.9, len(alphas)))
for a, c in zip(alphas, cols):
    for ref in (R61, R91):
        fin, pop, sd = curves(sigmas, lambda sg: theory(a, sg, RHO0, 0.95, 5, 1, ref))
        draw(ax, sigmas, fin, pop, sd, c, ref_ls[ref], marker="")
        log.append(("a", a, ref, dict(zip(np.round(sigmas, 2), np.round(fin, 2)))))
ax.set_xlabel("σ (°C)", fontsize=FL)
h = [Line2D([], [], color=c, lw=1.6, label=f"α={a:.2f}") for a, c in zip(alphas, cols)]
h += [Line2D([], [], color="k", ls="-", lw=1.2, label="REF 1961–90"), Line2D([], [], color="k", ls="-.", lw=1.2, label="REF 1991–2020")]
ax.legend(handles=h, fontsize=10, ncol=2, frameon=False, title="α (°C per year)", title_fontsize=10)

# (b) beta vs rho, colour = AGG, linestyle = alpha; PERC=95, POOL=5, REF 1961-90
ax = axes[0, 1]
alphas_b = [0.0, 0.025, 0.05]; rhos = np.linspace(0.66, 0.86, 11)
a_style = {0.0: ("s", ":"), 0.025: ("^", "-."), 0.05: ("o", "-")}
for a in alphas_b:
    mk, ls = a_style[a]
    for g in aggs:
        fin, pop, sd = curves(rhos, lambda r: theory(a, SIG0, r, 0.95, 5, g, R61))
        draw(ax, rhos, fin, pop, sd, cols_agg[g], ls, marker=mk, fill=0.10)
        log.append(("b", a, g, dict(zip(np.round(rhos, 2), np.round(fin, 2)))))
ax.set_xlabel("ρ", fontsize=FL)
h = [Line2D([], [], color=cols_agg[g], lw=1.6, label=f"AGG={g} d") for g in aggs]
h += [Line2D([], [], color="k", marker=a_style[a][0], ls=a_style[a][1], ms=4, lw=1.2, label=f"α={a:.3f}") for a in alphas_b]
ax.legend(handles=h, fontsize=10, ncol=2, frameon=False)

# (c) beta vs PERC, colour = AGG, linestyle = REF; alpha = fitted; POOL=5
ax = axes[1, 0]
percs = [0.90, 0.92, 0.95, 0.97, 0.99]; P = [100 * p for p in percs]
for g in aggs:
    for ref in (R61, R91):
        fin, pop, sd = curves(percs, lambda p: theory(ALPHA0, SIG0, RHO0, p, 5, g, ref))
        draw(ax, P, fin, pop, sd, cols_agg[g], ref_ls[ref])
        log.append(("c", g, ref, dict(zip(P, np.round(fin, 2)))))
ax.set_xlabel("PERC", fontsize=FL)
h = [Line2D([], [], color=cols_agg[g], lw=1.6, label=f"AGG={g} d") for g in aggs]
h += [Line2D([], [], color="k", ls="-", lw=1.2, label="REF 1961–90"), Line2D([], [], color="k", ls="-.", lw=1.2, label="REF 1991–2020")]
ax.legend(handles=h, fontsize=10, ncol=2, frameon=False)

# (d) beta vs POOL, colour = PERC; AGG=1, REF 1961-90
ax = axes[1, 1]
pools = [1, 5, 15, 31]
cols_p = plt.cm.plasma(np.linspace(0, 0.85, len(percs)))
for p, c in zip(percs, cols_p):
    fin, pop, sd = curves(pools, lambda b: theory(ALPHA0, SIG0, RHO0, p, b, 1, R61))
    draw(ax, pools, fin, pop, sd, c, "-")
    log.append(("d", p, "", dict(zip(pools, np.round(fin, 2)))))
ax.set_xlabel("POOL (d)", fontsize=FL); ax.set_xticks(pools)
h = [Line2D([], [], color=c, lw=1.6, label=f"PERC={int(round(100 * p))}") for p, c in zip(percs, cols_p)]
h += [Line2D([], [], color="k", ls="-", lw=1.6, label="finite sample (App. B)"),
      Line2D([], [], color="k", ls=(0, (3, 2)), lw=0.9, label="population")]
ax.legend(handles=h, fontsize=10, ncol=2, frameon=False)

for ax, letter in zip(axes.flat, "abcd"):
    ax.axhline(0, color="k", lw=0.4)
    ax.set_ylabel("β (extremes decade⁻¹)", fontsize=FL)
    ax.tick_params(labelsize=FS)
    ax.set_title(f"{letter})", loc="left", fontsize=FT, fontweight="bold")
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"fig_synth_theory.{ext}", dpi=300)
print(f"fitted: alpha={ALPHA0:.4f} C/yr, sigma={SIG0:.3f} C, rho={RHO0:.3f}")
for row in log:
    print(*row)
