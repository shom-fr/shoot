#!/usr/bin/env python3
"""
Grid utilities for computing spatial resolutions and window sizes
"""

import numpy as np
import xarray as xr

from . import geo as sgeo
from . import meta as smeta


class Grid2D:
    """Horizontal grid information computed once and shared by several eddies

    Reads the longitudes, latitudes and mean resolution of a dataset once,
    so that per-eddy computations do not access the dataset coordinates again.

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        Dataset or data array with 1D or 2D longitude and latitude coordinates.

    Attributes
    ----------
    xdim, ydim : str
        Names of the X and Y dimensions.
    jmax, imax : int
        Sizes of the X and Y dimensions.
    lon2d, lat2d : ndarray of shape (imax, jmax)
        Longitudes and latitudes, broadcast to 2D, with their original dtype.
    dxm, dym : float
        Mean resolution along X and Y in meters.
    """

    def __init__(self, ds):
        self.xdim = smeta.get_xdim(ds, errors="raise")
        self.ydim = smeta.get_ydim(ds, errors="raise")
        self.jmax = ds.sizes[self.xdim]
        self.imax = ds.sizes[self.ydim]

        lat2d, lon2d = xr.broadcast(smeta.get_lat(ds), smeta.get_lon(ds))
        self.lon2d = lon2d.transpose(self.ydim, self.xdim).values
        self.lat2d = lat2d.transpose(self.ydim, self.xdim).values

        # get_dx_dy differentiates along the last axis for X: put Y before X
        dx, dy = get_dx_dy(ds.transpose(self.ydim, self.xdim, ...))
        self.dxm = float(np.nanmean(dx))
        self.dym = float(np.nanmean(dy))

    def check(self, ds):
        """Raise an error if `ds` does not have the dimensions of this grid"""
        if ds.sizes.get(self.xdim) != self.jmax or ds.sizes.get(self.ydim) != self.imax:
            raise ValueError(
                f"Grid2D built for {self.ydim}={self.imax}, {self.xdim}={self.jmax}, "
                f"incompatible with dataset sizes {dict(ds.sizes)}"
            )

    def lonlat(self, x, y):
        """Longitudes and latitudes of grid points

        Parameters
        ----------
        x : array-like of int
            Grid indices along X.
        y : array-like of int
            Grid indices along Y.

        Returns
        -------
        ndarray of shape (npts, 2)
            Longitude and latitude of each point.
        """
        x = np.asarray(x, dtype=int)
        y = np.asarray(y, dtype=int)
        return np.array([self.lon2d[y, x], self.lat2d[y, x]]).T


def get_dx_dy(da, dx=None, dy=None):
    """Compute local grid resolution in meters

    Parameters
    ----------
    da : xarray.DataArray
        Data array with longitude and latitude coordinates.
    dx : xarray.DataArray, optional
        X resolution in meters. Computed if not provided.
    dy : xarray.DataArray, optional
        Y resolution in meters. Computed if not provided.

    Returns
    -------
    dx : xarray.DataArray
        Resolution along X in meters.
    dy : xarray.DataArray
        Resolution along Y in meters.
    """
    if dx is not None and dy is not None:
        return dx, dy

    lon = smeta.get_lon(da)
    lat = smeta.get_lat(da)

    lat2d, lon2d = xr.broadcast(lat, lon)
    dlonx = np.gradient(lon2d.values, axis=-1)
    dlony = np.gradient(lon2d.values, axis=-2)
    dlatx = np.gradient(lat2d.values, axis=-1)
    dlaty = np.gradient(lat2d.values, axis=-2)

    # cf = smeta.get_cf_specs()
    if dx is None:
        dx = sgeo.deg2m(dlonx, lat2d.values) ** 2
        dx += sgeo.deg2m(dlatx) ** 2
        dx = np.sqrt(dx)
        dx = xr.DataArray(dx, dims=lon2d.dims, coords=lon2d.coords, name="dx", attrs={"units": "m"})

    if dy is None:
        dy = sgeo.deg2m(dlony, lat2d.values) ** 2
        dy += sgeo.deg2m(dlaty) ** 2
        dy = np.sqrt(dy)
        dy = xr.DataArray(dy, dims=lon2d.dims, coords=lon2d.coords, name="dy", attrs={"units": "m"})

    return dx, dy


def get_wx_wy(window, dx, dy):
    """Convert window size from km to grid points

    Parameters
    ----------
    window : float
        Window size in kilometers.
    dx : float or xarray.DataArray
        Grid resolution along X in meters.
    dy : float or xarray.DataArray
        Grid resolution along Y in meters.

    Returns
    -------
    wx : int
        Window width in grid points (odd number).
    wy : int
        Window height in grid points (odd number).
    """
    dx = np.nanmean(dx)
    dy = np.nanmean(dy)
    wx = 2 * (int(np.ceil(window * 1e3 / dx)) // 2) + 1
    wy = 2 * (int(np.ceil(window * 1e3 / dy)) // 2) + 1
    return wx, wy
