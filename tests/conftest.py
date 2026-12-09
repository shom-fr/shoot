"""Shared fixtures for the tests"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from shoot.dyn import get_geos


@pytest.fixture(scope="session")
def eddy_series():
    """Two time steps of a synthetic field with a cyclone and an anticyclone"""
    lon = xr.DataArray(np.arange(80) / 12.0, dims="lon", attrs={"standard_name": "longitude"})
    lat = xr.DataArray(35 + np.arange(60) / 12.0, dims="lat", attrs={"standard_name": "latitude"})
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    ssh = []
    for shift in (0.0, 0.1):
        field = np.zeros(lat2d.shape)
        for x0, y0, amp in ((1.8 + shift, 37.5, 0.2), (4.7 + shift, 37.4, -0.15)):
            field += amp * np.exp(-((lon2d - x0) ** 2 + (lat2d - y0) ** 2) / (2 * 0.3**2))
        ssh.append(field)
    time = xr.DataArray(pd.date_range("2024-01-01", periods=2), dims="time", attrs={"standard_name": "time"})
    ssh = xr.DataArray(
        np.array(ssh), dims=("time", "lat", "lon"), coords={"time": time, "lat": lat, "lon": lon}
    )
    u, v = get_geos(ssh)
    return xr.Dataset({"ssh": ssh, "u": u, "v": v})
