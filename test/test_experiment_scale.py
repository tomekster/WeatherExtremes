"""
Tests for the ``scale`` option of ``Experiment`` (``--scale`` in src/main.py).

Runs the full band-by-band pipeline on a tiny synthetic zarr store, once
unscaled and once scaled, and checks that thresholds scale with the factor
while exceedances stay the same.

Running
-------
    python -m pytest test/test_experiment_scale.py -v
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from experiment import Config, Experiment


def _make_store(path):
    # 1959-12-31 .. 1964-01-01 (Gregorian, with a leap day) so that a
    # 3-day window has one day of padding around 1960–1963.
    time = pd.date_range("1959-12-31", "1964-01-01", freq="D")
    rng = np.random.default_rng(0)
    data = rng.gamma(0.5, 1e-4, size=(len(time), 3, 4)).astype(np.float32)
    xr.Dataset(
        {"precip": (("time", "lat", "lon"), data)},
        coords={"time": time, "lat": [-1.0, 0.0, 1.0],
                "lon": [0.0, 1.0, 2.0, 3.0]},
    ).to_zarr(path)


def _cfg(inp, out, **kw):
    return Config(
        input_zarr_path=inp, var="precip",
        ref_start=cftime.DatetimeNoLeap(1960, 1, 1),
        ref_end=cftime.DatetimeNoLeap(1963, 12, 31),
        an_start=cftime.DatetimeNoLeap(1960, 1, 1),
        an_end=cftime.DatetimeNoLeap(1963, 12, 31),
        agg_window=3, agg_method="sum", perc_boost=3, percentile=0.9,
        output_dir=out, **kw,
    )


def test_scale_multiplies_thresholds_and_keeps_exceedances(tmp_path):
    inp = str(tmp_path / "precip.zarr")
    _make_store(inp)
    out = str(tmp_path / "exp")

    base = Experiment(_cfg(inp, out))
    base.run()
    scaled = Experiment(_cfg(inp, out, scale=24000.0, units="mm/day"))
    scaled.run()

    assert scaled.experiment_dir != base.experiment_dir
    assert scaled.experiment_dir.endswith("_scale24000")

    thr0 = xr.open_zarr(base.thresholds_zarr_path)["data"]
    thr1 = xr.open_zarr(scaled.thresholds_zarr_path)["data"]
    np.testing.assert_allclose(thr1.values, thr0.values * 24000, rtol=1e-5)
    assert thr1.attrs["units"] == "mm/day"
    assert thr1.attrs["scale"] == 24000.0

    exc0 = xr.open_zarr(base.exceedances_zarr_path)["data"].values
    exc1 = xr.open_zarr(scaled.exceedances_zarr_path)["data"].values
    # Equal apart from float32 rounding at the threshold.
    assert (exc0 != exc1).mean() < 1e-3


def test_default_dir_name_unchanged(tmp_path):
    exp = Experiment(_cfg("unused.zarr", str(tmp_path)))
    assert os.path.basename(exp.experiment_dir) == (
        "precip_ref1960-1963_an1960-1963_agg3sum_boost3"
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_invalid_scale_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        Experiment(_cfg("unused.zarr", str(tmp_path), scale=bad))
