#!/usr/bin/env python3
"""
Tests for grid utilities
"""

import numpy as np
import pytest
import xarray as xr

from shoot.grid import Grid2D, get_dx_dy, get_wx_wy


class TestGetDxDy:
    """Test grid resolution calculations"""

    def test_get_dx_dy_with_provided_values(self):
        """Test that provided dx/dy values are returned as-is"""
        da = xr.DataArray(
            np.zeros((10, 10)),
            coords={"lat": np.linspace(40, 50, 10), "lon": np.linspace(0, 10, 10)},
            dims=["lat", "lon"],
        )
        da.lat.attrs["standard_name"] = "latitude"
        da.lon.attrs["standard_name"] = "longitude"

        dx_in = 1000.0
        dy_in = 1000.0

        dx, dy = get_dx_dy(da, dx=dx_in, dy=dy_in)

        assert dx == dx_in
        assert dy == dy_in

    def test_get_dx_dy_computed(self):
        """Test that dx/dy are computed from coordinates"""
        da = xr.DataArray(
            np.zeros((10, 10)),
            coords={"lat": np.linspace(40, 50, 10), "lon": np.linspace(0, 10, 10)},
            dims=["lat", "lon"],
        )
        da.lat.attrs["standard_name"] = "latitude"
        da.lon.attrs["standard_name"] = "longitude"

        dx, dy = get_dx_dy(da)

        assert isinstance(dx, xr.DataArray)
        assert isinstance(dy, xr.DataArray)
        assert dx.shape == (10, 10)
        assert dy.shape == (10, 10)
        assert dx.attrs["units"] == "m"
        assert dy.attrs["units"] == "m"

    def test_get_dx_dy_reasonable_values(self):
        """Test that computed dx/dy have reasonable values"""
        # 1 degree at ~45N should be roughly 70-110 km
        da = xr.DataArray(
            np.zeros((10, 10)),
            coords={"lat": np.linspace(44, 46, 10), "lon": np.linspace(0, 2, 10)},
            dims=["lat", "lon"],
        )
        da.lat.attrs["standard_name"] = "latitude"
        da.lon.attrs["standard_name"] = "longitude"

        dx, dy = get_dx_dy(da)

        # Should be on the order of tens of kilometers
        assert np.nanmean(dx.values) > 10000  # More than 10 km
        assert np.nanmean(dx.values) < 200000  # Less than 200 km
        assert np.nanmean(dy.values) > 10000
        assert np.nanmean(dy.values) < 200000


class TestGetWxWy:
    """Test window size calculations"""

    def test_get_wx_wy_basic(self):
        """Test window size calculation"""
        window = 50  # km
        dx = xr.DataArray(np.ones((10, 10)) * 5000)  # 5 km resolution
        dy = xr.DataArray(np.ones((10, 10)) * 5000)

        wx, wy = get_wx_wy(window, dx, dy)

        # 50 km / 5 km = 10, rounded to odd number should be 11
        assert wx % 2 == 1  # Must be odd
        assert wy % 2 == 1
        assert wx >= 9  # Should be around 11
        assert wy >= 9

    def test_get_wx_wy_returns_odd(self):
        """Test that window sizes are always odd numbers"""
        window = 100
        dx = xr.DataArray(np.ones((10, 10)) * 10000)
        dy = xr.DataArray(np.ones((10, 10)) * 10000)

        wx, wy = get_wx_wy(window, dx, dy)

        assert wx % 2 == 1
        assert wy % 2 == 1

    def test_get_wx_wy_different_resolutions(self):
        """Test with different dx and dy resolutions"""
        window = 50
        dx = xr.DataArray(np.ones((10, 10)) * 5000)  # 5 km
        dy = xr.DataArray(np.ones((10, 10)) * 10000)  # 10 km

        wx, wy = get_wx_wy(window, dx, dy)

        # wx should be larger than wy since dx is smaller
        assert wx > wy

    def test_get_wx_wy_large_window(self):
        """Test with large window size"""
        window = 200
        dx = xr.DataArray(np.ones((10, 10)) * 5000)
        dy = xr.DataArray(np.ones((10, 10)) * 5000)

        wx, wy = get_wx_wy(window, dx, dy)

        assert wx > 20  # Should be reasonably large
        assert wy > 20
        assert wx % 2 == 1
        assert wy % 2 == 1


def _grid_dataset(layout, dtype="f8"):
    """Regular 0.05° grid around 40°N with 1D or 2D coordinates

    layout is "1d" (dims lat, lon), "2d" (dims y, x) or "2d_xy" (dims x, y).
    """
    lon = np.arange(40) * 0.05
    lat = 40 + np.arange(30) * 0.05
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    attrs_lon = {"standard_name": "longitude"}
    attrs_lat = {"standard_name": "latitude"}
    if layout == "1d":
        coords = {"lon": ("lon", lon.astype(dtype), attrs_lon), "lat": ("lat", lat.astype(dtype), attrs_lat)}
        dims, shape = ("lat", "lon"), lat2d.shape
    elif layout == "2d":
        coords = {
            "lon": (("y", "x"), lon2d.astype(dtype), attrs_lon),
            "lat": (("y", "x"), lat2d.astype(dtype), attrs_lat),
        }
        dims, shape = ("y", "x"), lat2d.shape
    else:
        coords = {
            "lon": (("x", "y"), lon2d.T.astype(dtype), attrs_lon),
            "lat": (("x", "y"), lat2d.T.astype(dtype), attrs_lat),
        }
        dims, shape = ("x", "y"), lat2d.T.shape
    return xr.Dataset({"field": (dims, np.zeros(shape))}, coords=coords)


class TestGrid2D:
    """Test the grid information shared by the eddies"""

    def test_1d_and_2d_coordinates_give_same_grid(self):
        """1D and 2D coordinates give the same 2D longitudes, latitudes and resolution"""
        g1 = Grid2D(_grid_dataset("1d"))
        g2 = Grid2D(_grid_dataset("2d"))
        assert (g1.imax, g1.jmax) == (g2.imax, g2.jmax) == (30, 40)
        np.testing.assert_array_equal(g1.lon2d, g2.lon2d)
        np.testing.assert_array_equal(g1.lat2d, g2.lat2d)
        assert g1.dxm == pytest.approx(g2.dxm)
        assert g1.dym == pytest.approx(g2.dym)

    def test_xy_dimension_order(self):
        """Arrays are (Y, X) and dx/dy are not swapped when dims are stored as (X, Y)"""
        ref = Grid2D(_grid_dataset("2d"))
        g = Grid2D(_grid_dataset("2d_xy"))
        assert (g.xdim, g.ydim) == ("x", "y")
        assert g.lon2d.shape == (30, 40)
        np.testing.assert_array_equal(g.lon2d, ref.lon2d)
        np.testing.assert_array_equal(g.lat2d, ref.lat2d)
        assert g.dxm == pytest.approx(ref.dxm)
        assert g.dym == pytest.approx(ref.dym)

    def test_dtype_is_preserved(self):
        """Coordinates keep their dtype, so distances are computed as before"""
        g = Grid2D(_grid_dataset("2d", dtype="f4"))
        assert g.lon2d.dtype == np.float32
        assert g.lat2d.dtype == np.float32

    def test_mean_resolution(self):
        """Mean resolution of a 0.05° grid around 40.7°N"""
        g = Grid2D(_grid_dataset("1d"))
        deg = 2 * np.pi * 6371e3 / 360
        assert g.dym == pytest.approx(0.05 * deg, rel=1e-3)
        assert g.dxm == pytest.approx(0.05 * deg * np.cos(np.radians(40.725)), rel=1e-2)

    def test_lonlat(self):
        """lonlat returns the coordinates of the given grid indices"""
        g = Grid2D(_grid_dataset("1d"))
        points = g.lonlat([0, 3, 39], [0, 2, 29])
        assert points.shape == (3, 2)
        np.testing.assert_allclose(points[:, 0], [0.0, 0.15, 1.95])
        np.testing.assert_allclose(points[:, 1], [40.0, 40.1, 41.45])

    def test_check(self):
        """check accepts the dataset of the grid and rejects another size"""
        ds = _grid_dataset("1d")
        g = Grid2D(ds)
        g.check(ds)
        with pytest.raises(ValueError, match="incompatible"):
            g.check(ds.isel(lon=slice(0, 20)))
