#!/usr/bin/env python3
"""
Tests for eddy tracking
"""

import numpy as np
import pytest
import xarray as xr

from shoot.eddies.eddies2d import Eddies2D, Eddy, EvolEddies2D
from shoot.eddies.track import Track, Tracks, track_eddies, update_tracks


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


# %% Pruning

DAY0 = np.datetime64("2024-01-01T00:00:00", "ns")

#: Synthetic tracks: day -> position. The tracks are 2 degrees apart and move by
#: 0.01 degree a day, so that their associations are obvious.
SCENARIO = {
    "A": {day: (1.0 + 0.01 * day, 40.0) for day in range(10)},  # lives all along
    "B": {day: (3.0, 40.0) for day in range(3)},  # disappears after day 2
    "C": {day: (5.0 + 0.01 * day, 40.0) for day in range(10) if day != 2},  # gap at day 2
    "D": {day: (7.0, 40.0) for day in range(5, 10)},  # appears at day 5
}


def _synthetic_eddy(time, lon, lat):
    """Reconstructed eddy of radius 20 km with circular contours"""
    angles = np.linspace(0, 2 * np.pi, 8)
    x = lon + 0.2 * np.cos(angles)
    y = lat + 0.2 * np.sin(angles)
    return Eddy(
        time, lon, lat, 0, 0, 0.1, "cyclone", None, False,
        20.0, 125.0, 25.0, 157.0, 20e3, 125e3, 0.3,
        x, y, x, y, lon, lat, 20.0, 20.0, 0.0,
    )  # fmt: skip


def _synthetic_eddies(day, empty=(), scenario=SCENARIO):
    """Synthetic eddies of a day, none on the empty days"""
    time = DAY0 + np.timedelta64(day, "D")
    eddies = [
        _synthetic_eddy(time, *scenario[name][day])
        for name in scenario
        if day in scenario[name] and day not in empty
    ]
    return Eddies2D(time, eddies, 50.0, 120.0, 5.0)


def _synthetic_tracks(ndays, nback=2, prune=False, empty=(), scenario=SCENARIO):
    """Track the synthetic eddies of the first ndays days"""
    eddies = EvolEddies2D([_synthetic_eddies(day, empty, scenario) for day in range(ndays)])
    tracks = Tracks(eddies, nback, prune=prune)
    tracks.tracking()
    return tracks


def _track_names(tracks):
    """Scenario name and days of each track"""
    names = {}
    for number, track in tracks.track_eddies.items():
        days = [int((time - DAY0) / np.timedelta64(1, "D")) for time in track.times]
        lon = track.eddies[-1].lon
        name = min(SCENARIO, key=lambda n: abs(SCENARIO[n].get(days[-1], (np.inf,))[0] - lon))
        names[name] = (number, days)
    return names


class TestPrune:
    """Removal of the dead tracks and of the old eddies of the alive tracks"""

    def test_scenario_tracking(self):
        """Without pruning, the scenario gives the expected tracks"""
        names = _track_names(_synthetic_tracks(10))
        assert names == {
            "A": (0, list(range(10))),
            "B": (1, [0, 1, 2]),
            "C": (2, [0, 1] + list(range(3, 10))),
            "D": (3, list(range(5, 10))),
        }

    def test_nkeep(self):
        eddies = EvolEddies2D([_synthetic_eddies(0), _synthetic_eddies(1)])
        assert Tracks(eddies, 2).nkeep == 5
        assert Tracks(eddies, 8).nkeep == 8

    @pytest.mark.parametrize("ndays, alive", [(4, True), (5, False)])
    def test_dead_track(self, ndays, alive):
        """With nback = 2, B (last seen at day 2) can be a parent at day 4, not at day 5"""
        names = _track_names(_synthetic_tracks(ndays, prune=True))
        assert ("B" in names) == alive

    def test_gap_shorter_than_nback(self):
        """C, missing at day 2, stays alive and is associated again at day 3"""
        names = _track_names(_synthetic_tracks(4, prune=True))
        assert names["C"] == (2, [0, 1, 3])

    @pytest.mark.parametrize("nback, nkeep", [(2, 5), (8, 8)])
    def test_last_eddies_kept(self, nback, nkeep):
        """The alive tracks keep their last max(nback, 5) eddies"""
        full = _synthetic_tracks(10, nback=nback)
        pruned = _synthetic_tracks(10, nback=nback, prune=True)
        full_numbers = {name: number for name, (number, _) in _track_names(full).items()}
        for name, (number, _) in _track_names(pruned).items():
            track = pruned.track_eddies[number]
            full_track = full.track_eddies[full_numbers[name]]
            assert len(track.eddies) == min(nkeep, len(full_track.eddies))
            positions = [(eddy.lon, eddy.lat) for eddy in track.eddies]
            assert positions == [(eddy.lon, eddy.lat) for eddy in full_track.eddies[-nkeep:]]
            assert track.times == full_track.times[-nkeep:]

    def test_same_associations(self):
        """Pruning does not change the associations"""
        full = _track_names(_synthetic_tracks(10))
        pruned = _track_names(_synthetic_tracks(10, prune=True))
        assert set(pruned) == {"A", "C", "D"}
        for name, (_, days) in pruned.items():  # numbers are reused when pruning
            assert full[name][1][-len(days) :] == days

    def test_parent_window_kept(self):
        """All the eddies of the last nback time steps are kept"""
        tracks = _synthetic_tracks(10, nback=2, prune=True)
        kept = {id(eddy) for track in tracks.track_eddies.values() for eddy in track.eddies}
        for step in tracks.eddies.eddies[-2:]:
            assert all(id(eddy) in kept for eddy in step.eddies)

    def test_ds(self):
        """The pruned file holds the alive tracks, their kept eddies and their start"""
        full = _synthetic_tracks(10)
        ds_full = full.ds
        full_numbers = {name: number for name, (number, _) in _track_names(full).items()}
        tracks = _synthetic_tracks(10, prune=True)
        ds = tracks.ds
        np.testing.assert_array_equal(ds.eddies.values, sorted(tracks.track_eddies))
        assert ds.sizes["obs"] == sum(len(track.eddies) for track in tracks.track_eddies.values())
        for name, (number, _) in _track_names(tracks).items():
            obs = ds.time.values[ds.track_id.values == number]
            np.testing.assert_array_equal(np.sort(obs), tracks.track_eddies[number].times)
            for var in TRACK_INFO + ["date_last_detection", "x_end", "y_end"]:
                assert ds[var].sel(eddies=number).values == ds_full[var].sel(eddies=full_numbers[name]).values

    def test_ds_without_prune_unchanged(self):
        """Without pruning, all the tracks and eddies are written"""
        tracks = _synthetic_tracks(10)
        ds = tracks.ds
        assert ds.sizes["obs"] == sum(len(SCENARIO[name]) for name in SCENARIO)
        np.testing.assert_array_equal(ds.eddies.values, [0, 1, 2, 3])

    def test_update_from_pruned_file(self, tmp_path):
        """Updating a pruned file gives the same file as pruning all along"""
        path = tmp_path / "state.nc"
        _synthetic_tracks(9, prune=True).ds.to_netcdf(path)
        with xr.open_dataset(path) as ds:
            tracks = Tracks.reconstruct(ds.load(), nback=2, prune=True)
        tracks.refresh(_synthetic_eddies(9))
        xr.testing.assert_identical(tracks.ds, _synthetic_tracks(10, prune=True).ds)


def _write_read(tracks, path):
    tracks.ds.to_netcdf(path)
    with xr.open_dataset(path) as ds:
        return ds.load()


def _pruned_state(ndays, tmp_path, prune=True, empty=(), scenario=SCENARIO):
    """Tracking file of the first ndays days, pruned by default, read back"""
    tracks = _synthetic_tracks(ndays, prune=prune, empty=empty, scenario=scenario)
    return _write_read(tracks, tmp_path / f"state_{ndays}.nc")


def _daily_updates(ds, start, end, tmp_path, nback=2, prune=True, empty=(), scenario=SCENARIO):
    """Update a tracking file day by day, writing and reading it each day"""
    for day in range(start, end):
        tracks = Tracks.reconstruct(ds, nback=nback, prune=prune)
        tracks.refresh(_synthetic_eddies(day, empty, scenario))
        ds = _write_read(tracks, tmp_path / f"update_{day}.nc")
    return ds


class TestTrackNumbers:
    """Numbers of the new tracks"""

    def test_dead_number_reused_when_pruning(self):
        """D, created at day 5 after the death of B (number 1), takes number 1"""
        names = _track_names(_synthetic_tracks(10, prune=True))
        assert {name: number for name, (number, _) in names.items()} == {"A": 0, "C": 2, "D": 1}

    def test_no_reuse_without_pruning(self):
        names = _track_names(_synthetic_tracks(10))
        assert {name: number for name, (number, _) in names.items()} == {"A": 0, "B": 1, "C": 2, "D": 3}

    def test_next_number_after_reconstruct(self, tmp_path):
        """The next number follows the largest one, not the number of tracks"""
        ds = _pruned_state(5, tmp_path)  # alive tracks 0 (A) and 2 (C)
        np.testing.assert_array_equal(ds.eddies.values, [0, 2])
        assert Tracks.reconstruct(ds, nback=2).nb_tracks == 3
        assert Tracks.reconstruct(ds, nback=2, prune=True).nb_tracks == 3

    @pytest.mark.parametrize("prune, number", [(True, 1), (False, 3)])
    def test_new_track_when_updating_pruned_file(self, tmp_path, prune, number):
        """A track created by an update does not replace an alive track"""
        tracks = Tracks.reconstruct(_pruned_state(5, tmp_path), nback=2, prune=prune)
        tracks.refresh(_synthetic_eddies(5))
        names = _track_names(tracks)
        assert names["C"] == (2, [0, 1, 3, 4, 5])
        assert names["D"] == (number, [5])

    @pytest.mark.parametrize("start", [2, 4, 5, 7])
    def test_daily_updates_equal_continuous_pruning(self, tmp_path, start):
        """Pruned tracking then daily updates of the pruned file give the same file"""
        ds = _daily_updates(_pruned_state(start, tmp_path), start, 10, tmp_path)
        xr.testing.assert_identical(ds, _synthetic_tracks(10, prune=True).ds)


class TestTrackingParameters:
    """Time step and parameters of the tracking stored in the file"""

    @pytest.mark.parametrize("prune", [False, True])
    def test_attributes(self, prune):
        ds = _synthetic_tracks(4, prune=prune).ds
        assert ds.attrs["tracking_dt"] == 86400.0
        assert ds.attrs["nbackward"] == 2
        assert ds.attrs["pruned"] == int(prune)

    def test_time_step_read_in_file(self, tmp_path):
        """The time step comes from the file, not from its irregular dates"""
        ds = _pruned_state(6, tmp_path, empty=(4,))  # dates 0 to 3 and 5: mean interval 1.25 day
        assert EvolEddies2D.reconstruct(ds).dt == 1.25 * 86400
        assert Tracks.reconstruct(ds, nback=2)._dt == 86400.0

    def test_former_file_without_attributes(self, tmp_path):
        """Without attributes, the time step is the mean interval, as before"""
        ds = _pruned_state(4, tmp_path, prune=False)
        ds.attrs = {k: v for k, v in ds.attrs.items() if k not in ("tracking_dt", "nbackward", "pruned")}
        tracks = Tracks.reconstruct(ds, nback=2)
        assert tracks._dt == 86400.0
        assert tracks._Tc == 2 * 86400.0

    @pytest.mark.parametrize(
        "prune, nback, ok", [(True, 2, True), (True, 1, True), (True, 3, False), (False, 3, True)]
    )
    def test_nbackward_of_pruned_file(self, tmp_path, prune, nback, ok):
        """A pruned file cannot be updated with more backward time steps than it holds"""
        ds = _pruned_state(4, tmp_path, prune=prune)  # written with nback = 2
        if ok:
            Tracks.reconstruct(ds, nback=nback, prune=prune)
        else:
            with pytest.raises(ValueError, match="pruned tracking file"):
                Tracks.reconstruct(ds, nback=nback, prune=prune)

    @pytest.mark.parametrize("prune", [False, True])
    def test_start_from_single_time_step(self, tmp_path, prune):
        """A tracking started from one date gets its time step from the first update"""
        ds = _pruned_state(1, tmp_path, prune=prune)
        assert "tracking_dt" not in ds.attrs
        ds = _daily_updates(ds, 1, 6, tmp_path, prune=prune)
        xr.testing.assert_identical(ds, _synthetic_tracks(6, prune=prune).ds)


#: E is missing at days 4 and 5 and comes back at the same place at day 6. With
#: nback = 2, day 3 is too old to be a parent of day 6: E then starts a new track.
GAP_SCENARIO = {
    "A": SCENARIO["A"],
    "E": {day: (9.0, 40.0) for day in range(10) if day not in (4, 5)},
}


class TestTimeStepWithoutEddy:
    """A time step without eddy is not written, but must not shift the parents"""

    @pytest.mark.parametrize("prune", [False, True])
    @pytest.mark.parametrize("start", [4, 5, 6])
    def test_daily_updates_equal_continuous_tracking(self, tmp_path, prune, start):
        """Day 4 has no eddy: updates after it give the continuous tracking"""
        kw = dict(prune=prune, empty=(4,), scenario=GAP_SCENARIO)
        ds = _pruned_state(start, tmp_path, **kw)
        assert DAY0 + np.timedelta64(4, "D") not in ds.time.values
        ds = _daily_updates(ds, start, 10, tmp_path, **kw)
        continuous = _synthetic_tracks(10, **kw).ds
        xr.testing.assert_identical(ds, continuous)
        # E starts a new track at day 6
        e_tracks = np.unique(continuous.track_id.values[continuous.x_cen.values == 9.0])
        assert len(e_tracks) == (1 if prune else 2)

    def test_parents_located_by_date(self, tmp_path):
        """After a file without day 4, the parents of day 6 are days 5 and nothing before"""
        ds = _pruned_state(6, tmp_path, prune=False, empty=(4,))
        tracks = Tracks.reconstruct(ds, nback=2)
        tracks.eddies.add(_synthetic_eddies(6))
        tracks.times.append(DAY0 + np.timedelta64(6, "D"))
        steps, dts = tracks._parent_steps(len(tracks.times) - 1)
        assert [tracks.times[j] for j in steps] == [DAY0 + np.timedelta64(5, "D")]
        assert dts == [86400.0]


class TestPublicFunctions:
    """prune option of track_eddies and update_tracks"""

    @pytest.mark.parametrize("prune", [False, True])
    def test_track_eddies(self, prune):
        eddies = EvolEddies2D([_synthetic_eddies(day) for day in range(10)])
        ds = track_eddies(eddies, 2, prune=prune).ds
        xr.testing.assert_identical(ds, _synthetic_tracks(10, prune=prune).ds)

    @pytest.mark.parametrize("file_pruned", [False, True])
    def test_update_tracks_follows_file(self, tmp_path, file_pruned):
        """By default, an update keeps the file pruned or not"""
        ds = _pruned_state(9, tmp_path, prune=file_pruned)
        tracks = update_tracks(ds, _synthetic_eddies(9), 2)
        assert tracks.prune_tracks == file_pruned
        xr.testing.assert_identical(tracks.ds, _synthetic_tracks(10, prune=file_pruned).ds)

    def test_update_tracks_prunes_full_file(self, tmp_path):
        """prune=True prunes a file that was not"""
        ds = _pruned_state(9, tmp_path, prune=False)
        tracks = update_tracks(ds, _synthetic_eddies(9), 2, prune=True)
        assert tracks.ds.attrs["pruned"] == 1
        assert set(_track_names(tracks)) == {"A", "C", "D"}

    def test_update_tracks_with_tracked_eddies(self, tmp_path):
        """New eddies already used for an update give an explicit error"""
        ds = _pruned_state(9, tmp_path)
        new_eddies = _synthetic_eddies(9)
        update_tracks(ds, new_eddies, 2)
        with pytest.raises(ValueError, match="already tracked"):
            update_tracks(ds, new_eddies, 2)
