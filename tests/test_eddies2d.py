"""Tests for shoot.eddies.eddies2d"""

import numpy as np
import xarray as xr

from shoot.eddies.eddies2d import Eddies2D, EvolEddies2D


def _summary(eddies):
    return sorted((e.glon, e.glat, e.radius, e.vmax_contour.mean_velocity) for e in eddies.eddies)


def test_detect_eddies_parallel_modes(eddy_series):
    """Parallel processing over time steps or centers gives the sequential eddies"""
    kw = dict(window_fit=120, min_radius=10, ellipse_error=0.05)
    seq = EvolEddies2D.detect_eddies(eddy_series, 50, u="u", v="v", ssh="ssh", paral=False, **kw)
    assert [len(e.eddies) for e in seq.eddies] == [2, 2]

    times = EvolEddies2D.detect_eddies(eddy_series, 50, u="u", v="v", ssh="ssh", paral=True, nb_procs=2, **kw)
    assert [_summary(e) for e in times.eddies] == [_summary(e) for e in seq.eddies]

    ds0 = eddy_series.isel(time=0)
    centers = Eddies2D.detect_eddies(ds0.u, ds0.v, 50, ssh=ds0.ssh, paral=True, nb_procs=2, **kw)
    assert _summary(centers) == _summary(seq.eddies[0])


def test_acoustic_impact_netcdf_round_trip(eddy_series, tmp_path):
    """The acoustic impact is written to netcdf only when computed, and read back"""
    ds0 = eddy_series.isel(time=0)
    eddies = Eddies2D.detect_eddies(
        ds0.u, ds0.v, 50, window_fit=120, ssh=ds0.ssh, min_radius=10, ellipse_error=0.05, paral=False
    )
    assert len(eddies.eddies) == 2
    assert "acoustic_impact" not in eddies.ds

    for eddy, impact in zip(eddies.eddies, (0.5, 2.25)):
        eddy.acoustic_impact = impact
    path = tmp_path / "eddies.nc"
    eddies.to_netcdf(path)

    with xr.open_dataset(path) as ds:
        np.testing.assert_array_equal(ds.acoustic_impact.values, [0.5, 2.25])
        assert ds.acoustic_impact.attrs["units"] == "1"
        reconstructed = Eddies2D.reconstruct(ds.load())
    assert [e.acoustic_impact for e in reconstructed.eddies] == [0.5, 2.25]
    # Written again from the reconstructed eddies
    np.testing.assert_array_equal(reconstructed.ds.acoustic_impact.values, [0.5, 2.25])
