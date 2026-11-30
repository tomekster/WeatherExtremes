"""Shared setup + semi-analytic (infinite-sample, Gaussian) expected exceedance counts.

Run from ~/phd/WeatherExtremes2 (relative zarr path); this file lives in ~/claude_exp and does not touch the repo.
"""
import sys
sys.path.insert(0, ".")

import numpy as np
import cftime
from scipy.special import ndtr

from scripts.load_vienna_data import load_vienna_subset
from src.synthetic_vienna.temperature_model import TemperatureModel
from src.synthetic_vienna.exceedances import ExceedancesCalculator

D = cftime.DatetimeNoLeap
REFS = {"1961-1990": (D(1961, 1, 1), D(1990, 12, 31)), "1991-2020": (D(1991, 1, 1), D(2020, 12, 31))}
ANALYSIS = (D(1961, 1, 1), D(2020, 12, 31))
REF_ROWS = {"1961-1990": slice(0, 30), "1991-2020": slice(30, 60)}
N_YEARS = 60


def setup():
    v = load_vienna_subset()
    y = v["daily_max_2m_temperature"].values
    model = TemperatureModel()
    model.fit(y, with_autocorrelation=True)
    return v, model


def stationary_std(model):
    rho = model.model_params.ar_coeffs[0]
    return model.model_params.innovation_std / np.sqrt(1 - rho ** 2)


def agg_std_factor(k, rho):
    """std of a k-day mean of a unit-variance AR(1) process."""
    lags = np.arange(1, k)
    return np.sqrt((k + 2 * np.sum((k - lags) * rho ** lags)) / k ** 2)


def rolling_mean(x, k):
    """centred, min_periods=1 rolling mean (same as xarray rolling(center=True, min_periods=1).mean())."""
    if k == 1:
        return x
    h = k // 2
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, len(x))
    return (c[hi] - c[lo]) / (hi - lo)


def expected_counts(model, alpha, sigma, rho, perc, pool, agg, ref, deseason):
    """Expected yearly exceedance counts (60,) for Gaussian noise with stationary std sigma, AR(1) rho,
    in the limit of an infinitely long sample (no threshold sampling error, no in-base jump)."""
    p = model.model_params
    from dataclasses import replace
    mu = model.X @ replace(p, trend=alpha).linear_coeffs()
    m = rolling_mean(mu, agg).reshape(N_YEARS, 365)
    s = sigma * agg_std_factor(agg, rho)
    rows = REF_ROWS[ref]
    if deseason:
        m = m - m[rows].mean(axis=0)
    h = pool // 2
    idx = (np.arange(365)[:, None] + np.arange(-h, h + 1)) % 365          # (365, pool)
    M = m[rows][:, idx]                                                   # (30, 365, pool)
    M = M.transpose(1, 0, 2).reshape(365, -1)                             # (365, 30*pool)
    lo, hi = M.min(1) - 10 * s, M.max(1) + 10 * s
    for _ in range(60):                                                   # bisection: mean Phi((q-M)/s) = perc
        q = (lo + hi) / 2
        f = ndtr((q[:, None] - M) / s).mean(1) - perc
        lo, hi = np.where(f < 0, q, lo), np.where(f < 0, hi, q)
    q = (lo + hi) / 2
    return (1 - ndtr((q[None, :] - m) / s)).sum(axis=1)


def ols_slope(counts):
    return np.polyfit(np.arange(len(counts)), counts, 1)[0]


def simulate_counts(v, model, ec, y_synth, perc, pool, agg, ref, deseason, zb):
    data = v.copy(deep=True)
    data["daily_max_2m_temperature"].values = y_synth
    ex = ec.compute_exceedances(data=data, percentile=perc, boosting_window=pool, aggregation_window=agg,
                                agg_method="mean", reference_window=REFS[ref], analysis_window=ANALYSIS,
                                subtract_seasonal_cycle=deseason, in_base_bootstrap=zb)
    return ex.sum(axis=1)
