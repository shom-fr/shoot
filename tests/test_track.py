#!/usr/bin/env python3
"""
Tests for eddy tracking
"""

import numpy as np
import pytest
import xarray as xr

from shoot.eddies.eddies2d import EvolEddies2D
from shoot.eddies.track import Track, Tracks, track_eddies


class MockEddy:
    """Mock eddy for testing"""

    def __init__(self, lon, lat, eddy_type="anticyclonic"):
        self.lon = lon
        self.lat = lat
        self.eddy_type = eddy_type
        self.track_id = None


class TestTrack:
    """Test the Track class"""

    def test_track_initialization(self):
        """Test creating a track"""
        eddy = MockEddy(10.0, 42.0)
        time = np.datetime64("2024-01-01")

        track = Track(eddy, time, number=0, dt=1.0, Tc=10.0)

        assert len(track.eddies) == 1
        assert len(track.times) == 1
        assert track.eddies[0] == eddy
        assert track.times[0] == time
        assert track.number == 0
        assert track.active is True

    def test_track_initialization_with_list(self):
        """Test creating a track with list of eddies"""
        eddies = [MockEddy(10.0, 42.0), MockEddy(10.1, 42.1)]
        times = [np.datetime64("2024-01-01"), np.datetime64("2024-01-02")]

        track = Track(eddies, times, number=0, dt=1.0, Tc=10.0)

        assert len(track.eddies) == 2
        assert len(track.times) == 2

    def test_track_update(self):
        """Test adding an eddy to a track"""
        eddy1 = MockEddy(10.0, 42.0)
        time1 = np.datetime64("2024-01-01")

        track = Track(eddy1, time1, number=0, dt=1.0, Tc=10.0)

        eddy2 = MockEddy(10.1, 42.1)
        time2 = np.datetime64("2024-01-02")
        track.update(eddy2, time2)

        assert len(track.eddies) == 2
        assert len(track.times) == 2
        assert track.eddies[1] == eddy2
        assert track.times[1] == time2

    def test_track_reconstruct(self):
        """Test reconstructing a track from eddies and times"""
        eddies = [MockEddy(10.0, 42.0), MockEddy(10.1, 42.1)]
        times = [np.datetime64("2024-01-01"), np.datetime64("2024-01-02")]

        track = Track.reconstruct(
            eddies,
            times,
            number=5,
            dt=1.0,
            Tc=10.0,
            time_first=times[0],
            lon_start=10.0,
            lat_start=42.0,
            track_type="anticyclonic",
        )

        assert len(track.eddies) == 2
        assert len(track.times) == 2
        assert track.number == 5

    def test_track_start_information(self):
        """The global information of a new track comes from its first eddy"""
        track = Track(
            MockEddy(10.0, 42.0, "cyclonic"), np.datetime64("2024-01-03"), number=0, dt=1.0, Tc=10.0
        )
        track.update(MockEddy(10.1, 42.1, "anticyclonic"), np.datetime64("2024-01-04"))

        assert track.time_first == np.datetime64("2024-01-03")
        assert (track.lon_start, track.lat_start, track.track_type) == (10.0, 42.0, "cyclonic")
        ds = track.ds
        assert ds.track_type.values[0] == "cyclonic"
        assert ds.life_time.values[0] == 1.0

    def test_track_reconstruct_requires_start_information(self):
        """Reconstructing without the global information is an error, not a silent guess"""
        with pytest.raises(TypeError):
            Track.reconstruct(
                [MockEddy(10.0, 42.0)], [np.datetime64("2024-01-01")], number=0, dt=1.0, Tc=10.0
            )

    def test_track_reconstruct_without_first_eddies(self):
        """The global information is kept when the first eddies are missing"""
        eddies = [MockEddy(10.3, 42.3), MockEddy(10.4, 42.4)]
        times = [np.datetime64("2024-01-08"), np.datetime64("2024-01-09")]

        track = Track.reconstruct(
            eddies,
            times,
            number=3,
            dt=1.0,
            Tc=10.0,
            time_first=np.datetime64("2024-01-01"),
            lon_start=10.0,
            lat_start=42.0,
            track_type="cyclonic",
        )
        ds = track.ds

        assert ds.date_first_detection.values[0] == np.datetime64("2024-01-01")
        assert ds.date_last_detection.values[0] == np.datetime64("2024-01-09")
        assert ds.life_time.values[0] == 8.0
        assert (ds.x_start.values[0], ds.y_start.values[0]) == (10.0, 42.0)
        assert (ds.x_end.values[0], ds.y_end.values[0]) == (10.4, 42.4)
        assert ds.track_type.values[0] == "cyclonic"

    def test_track_ds_property(self):
        """Test that ds property creates a dataset"""
        eddy1 = MockEddy(10.0, 42.0)
        eddy2 = MockEddy(10.1, 42.1)
        time1 = np.datetime64("2024-01-01")
        time2 = np.datetime64("2024-01-05")

        track = Track(eddy1, time1, number=0, dt=1.0, Tc=10.0)
        track.update(eddy2, time2)

        ds = track.ds

        assert "date_first_detection" in ds
        assert "date_last_detection" in ds
        assert "life_time" in ds
        assert "x_start" in ds
        assert "y_start" in ds

        # Check values
        assert ds.date_first_detection.values[0] == time1
        assert ds.date_last_detection.values[0] == time2
        assert ds.life_time.values[0] == 4.0  # 4 days
        assert ds.x_start.values[0] == 10.0
        assert ds.y_start.values[0] == 42.0

    def test_track_multiple_updates(self):
        """Test adding multiple eddies sequentially"""
        eddy = MockEddy(10.0, 42.0)
        time = np.datetime64("2024-01-01")

        track = Track(eddy, time, number=0, dt=1.0, Tc=10.0)

        for i in range(1, 5):
            new_eddy = MockEddy(10.0 + i * 0.1, 42.0 + i * 0.1)
            new_time = np.datetime64(f"2024-01-0{i + 1}")
            track.update(new_eddy, new_time)

        assert len(track.eddies) == 5
        assert len(track.times) == 5
        assert track.eddies[-1].lon == 10.4
        assert track.times[-1] == np.datetime64("2024-01-05")

    def test_track_ds_eddies_coordinate(self):
        """The track number is the coordinate of the eddies dimension"""
        track = Track(MockEddy(10.0, 42.0), np.datetime64("2024-01-01"), number=7, dt=1.0, Tc=10.0)
        np.testing.assert_array_equal(track.ds.eddies.values, [7])


@pytest.fixture(scope="module")
def tracked(eddy_series):
    """Tracks of a cyclone and an anticyclone over two time steps"""
    eddies = EvolEddies2D.detect_eddies(
        eddy_series,
        50,
        u="u",
        v="v",
        ssh="ssh",
        window_fit=120,
        min_radius=10,
        ellipse_error=0.05,
        paral=False,
    )
    tracks = track_eddies(eddies, nback=1)
    types = {number: track.eddies[0].eddy_type for number, track in tracks.track_eddies.items()}
    assert sorted(types) == [0, 1] and len(set(types.values())) == 2
    return tracks.ds.load(), types


def _obs_types(ds):
    """Track number and type of each reconstructed observation"""
    eddies = EvolEddies2D.reconstruct(ds)
    return sorted((e.track_id, e.eddy_type) for step in eddies.eddies for e in step.eddies)


def _tracks_types(ds):
    """Type of each reconstructed track"""
    tracks = Tracks.reconstruct(ds, nback=1)
    return {int(number): track.eddies[0].eddy_type for number, track in tracks.track_eddies.items()}


class TestTracksEddiesCoordinate:
    """Tracks are identified by their number along the eddies dimension"""

    def test_written_and_read_back(self, tracked, tmp_path):
        ds, types = tracked
        np.testing.assert_array_equal(ds.eddies.values, [0, 1])
        assert ds.eddies.attrs["long_name"] == "Track number"
        path = tmp_path / "tracks.nc"
        ds.to_netcdf(path)
        with xr.open_dataset(path) as ds_read:
            np.testing.assert_array_equal(ds_read.eddies.values, [0, 1])
            assert _tracks_types(ds_read.load()) == types

    @pytest.mark.parametrize("renumber", [{0: 1, 1: 0}, {0: 5, 1: 2}], ids=["swapped", "non_contiguous"])
    def test_numbers_differ_from_positions(self, tracked, renumber):
        """Track types are read by track number, not by position along eddies"""
        ds, types = tracked
        ds = ds.assign(track_id=("obs", [renumber[int(n)] for n in ds.track_id.values]))
        ds = ds.assign_coords(eddies=[renumber[int(n)] for n in ds.eddies.values])
        expected = {renumber[n]: t for n, t in types.items()}
        assert _tracks_types(ds) == expected
        assert {n: t for n, t in _obs_types(ds)} == expected

    def test_former_file_without_coordinate(self, tracked):
        """Files written before the coordinate are read by position"""
        ds, types = tracked
        ds_former = ds.drop_vars("eddies")
        assert "eddies" not in ds_former.coords
        assert _tracks_types(ds_former) == types
        assert _obs_types(ds_former) == _obs_types(ds)


TRACK_INFO = ["date_first_detection", "x_start", "y_start", "life_time", "track_type"]


class TestTracksStartInformation:
    """The global information of the tracks is read in the file"""

    def test_round_trip(self, tracked):
        ds, _ = tracked
        ds_again = Tracks.reconstruct(ds, nback=1).ds
        for name in TRACK_INFO + ["date_last_detection", "x_end", "y_end"]:
            np.testing.assert_array_equal(ds_again[name].values, ds[name].values)

    @pytest.mark.parametrize("with_coordinate", [True, False], ids=["coordinate", "former_file"])
    def test_first_eddy_removed(self, tracked, with_coordinate):
        """A track whose first eddy is not in the file keeps its start"""
        ds, _ = tracked
        if not with_coordinate:
            ds = ds.drop_vars("eddies")
        track0 = np.where(ds.track_id.values == 0)[0]
        first = track0[np.argmin(ds.time.values[track0])]
        truncated = ds.isel(obs=[k for k in range(ds.sizes["obs"]) if k != first])
        assert (truncated.track_id.values == 0).sum() == (ds.track_id.values == 0).sum() - 1

        ds_again = Tracks.reconstruct(truncated, nback=1).ds
        for name in TRACK_INFO:
            np.testing.assert_array_equal(ds_again[name].values, ds[name].values)
