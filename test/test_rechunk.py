"""Tests for src/rechunk.py: chunk layout, scaling and units."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from rechunk import rechunk


def _make_store(path):
    time = pd.date_range("2000-01-01", periods=800, freq="D")
    rng = np.random.default_rng(1)
    data = rng.gamma(0.5, 1e-4, size=(len(time), 3, 4)).astype(np.float32)
    xr.Dataset(
        {"precip": (("time", "lat", "lon"), data)},
        coords={"time": time, "lat": [-1.0, 0.0, 1.0],
                "lon": [0.0, 1.0, 2.0, 3.0]},
    ).to_zarr(path)
    return data


def test_rechunk_scales_and_sets_units(tmp_path):
    src = str(tmp_path / "precip.zarr")
    data = _make_store(src)
    out = str(tmp_path / "precip_sum.zarr")
    rechunk(src, "precip", out, time_chunk=365, scale=24000.0, units="mm/day")

    arr = zarr.open_group(out, mode="r")["precip"]
    assert arr.chunks == (365, 1, 4)
    da = xr.open_zarr(out)["precip"]
    np.testing.assert_allclose(da.values, data * np.float32(24000), rtol=1e-6)
    assert da.attrs["units"] == "mm/day"
    assert da.dims == ("time", "latitude", "longitude")


def test_rechunk_of_rechunked_store_without_scale_is_identity(tmp_path):
    src = str(tmp_path / "precip.zarr")
    data = _make_store(src)
    first = str(tmp_path / "r1.zarr")
    rechunk(src, "precip", first, time_chunk=365)
    second = str(tmp_path / "r2.zarr")
    rechunk(first, "precip", second, time_chunk=365)
    np.testing.assert_array_equal(xr.open_zarr(second)["precip"].values, data)
    assert "units" not in xr.open_zarr(second)["precip"].attrs
