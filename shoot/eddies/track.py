#!/usr/bin/env python3
"""
Created on Thu Jan  9 13:24:21 2025

@author: jbroust
"""

import functools
import logging

import numpy as np
import xarray as xr
from scipy.optimize import linear_sum_assignment

from ..core import track as ctrack
from . import eddies2d as seddies

logger = logging.getLogger(__name__)


def _vmax_radius(eddy):
    """Radius of the maximal speed contour of a detected or reconstructed eddy"""
    try:
        return eddy.vmax_contour.radius
    except AttributeError:
        return eddy.vmax_radius


def _eddy_type_codes(*eddy_lists):
    """Integer codes of eddy types for each list of eddies"""
    codes = {}
    return [[codes.setdefault(eddy.eddy_type, len(codes)) for eddy in eddies] for eddies in eddy_lists]


def _association_cost(new_eddies, parent_eddies, dist_ref, radius_ref_avg, ro_ref_avg, time_cost_ref):
    """Cost matrix between new and parent eddies with :func:`shoot.core.track.association_cost`"""
    if not len(new_eddies) or not len(parent_eddies):
        return np.zeros((len(new_eddies), len(parent_eddies)))
    type_new, type_ref = _eddy_type_codes(new_eddies, parent_eddies)
    return ctrack.association_cost(
        [eddy.lon for eddy in new_eddies],
        [eddy.lat for eddy in new_eddies],
        [eddy.radius for eddy in new_eddies],
        [eddy.ro for eddy in new_eddies],
        type_new,
        [eddy.lon for eddy in parent_eddies],
        [eddy.lat for eddy in parent_eddies],
        [eddy.radius for eddy in parent_eddies],
        [eddy.ro for eddy in parent_eddies],
        type_ref,
        dist_ref,
        dist_new=[_vmax_radius(eddy) for eddy in new_eddies],
        radius_ref_avg=radius_ref_avg,
        ro_ref_avg=ro_ref_avg,
        time_cost_ref=time_cost_ref,
    )


class Associate:
    """Associate eddies between time steps for tracking

    Uses the Ameda tracking algorithm with cost function
    based on distance, Rossby number, and radius similarity.

    Parameters
    ----------
    track_eddies : list
        List of Track objects containing eddy trajectories.
    parent_eddies : list
        Eddies from the previous time step.
    new_eddies : list
        Eddies from the current time step to associate.
    Dt : float
        Time step (s) between parent and new eddies.
    Tc : float
        Characteristic time scale for tracking.
    C : float, default 6.5
        Characteristic eddy drift speed (km/day).

    Attributes
    ----------
    cost : ndarray
        Cost matrix for eddy association (cached property).
    """

    def __init__(
        self,
        track_eddies,
        parent_eddies,
        new_eddies,
        Dt,
        Tc,
        C=6.5,
    ):
        """Initialize eddy tracking association

        Parameters
        ----------
        track_eddies : list
            List of Track objects containing eddy trajectories.
        parent_eddies : list
            Eddies from the previous time step.
        new_eddies : list
            Eddies from the current time step to associate.
        Dt : float
            Time step (s) between parent and new eddies.
        Tc : float
            Characteristic time scale for tracking.
        C : float, default 6.5
            Characteristic eddy drift speed (km/day).
        """
        self.parent_eddies = parent_eddies  # reference eddies
        self.new_eddies = new_eddies  # next time eddies
        self.track_eddies = track_eddies
        self._Dt = Dt  # actual time step between eddies 1 and eddies 2
        self._Tc = Tc
        self._C = C

    def search_dist_ref(self, eddyj, dt):
        """Parent eddy part of the search distance for eddy association

        The full search distance is this plus the vmax radius of the new eddy.
        `dt` is given in seconds and the result in meters.
        """
        istart = max(0, len(self.track_eddies[eddyj.track_id].eddies) - 5)
        n = 0
        Ravg = 0
        for i in range(istart, len(self.track_eddies[eddyj.track_id].eddies)):
            Ravg += _vmax_radius(self.track_eddies[eddyj.track_id].eddies[i])
            n += 1
        return self._C * 1e3 * (1 + dt / 86400) / 2 + Ravg / n  # km/day -> m

    def search_dist(self, eddyj, eddyi):
        """Compute search distance for eddy association"""
        return self.search_dist_ref(eddyj, self._Dt) + _vmax_radius(eddyi)

    def ro_avg(self, eddyj):
        """Average Rossby number over last 5 time steps"""
        istart = max(0, len(self.track_eddies[eddyj.track_id].eddies) - 5)
        n = 0
        ro = 0
        for i in range(istart, len(self.track_eddies[eddyj.track_id].eddies)):
            ro += self.track_eddies[eddyj.track_id].eddies[i].ro
            n += 1
        return ro / n

    def rad_avg(self, eddyj):
        """Average radius over last 5 time steps"""
        istart = max(0, len(self.track_eddies[eddyj.track_id].eddies) - 5)
        n = 0
        radius = 0
        for i in range(istart, len(self.track_eddies[eddyj.track_id].eddies)):
            radius += self.track_eddies[eddyj.track_id].eddies[i].radius
            n += 1
        return radius / n

    @functools.cached_property
    def cost(self):
        """Cost function between each eddy pair"""
        return _association_cost(
            self.new_eddies,
            self.parent_eddies,
            [self.search_dist_ref(eddy, self._Dt) for eddy in self.parent_eddies],
            [self.rad_avg(eddy) for eddy in self.parent_eddies],
            [self.ro_avg(eddy) for eddy in self.parent_eddies],
            [(0.5 * self._Dt / self._Tc) ** 2] * len(self.parent_eddies),
        )

    def order(self):
        M = self.cost
        idel = []
        for i in range(M.shape[0]):
            if (M[i] > 1e3).all():
                idel.append(i)
        Mclean = np.delete(M, idel, axis=0)  # delete impossible solutions
        raw, col = linear_sum_assignment(Mclean)
        for i, j in zip(raw, col):
            np.delete(self.new_eddies, idel)[i].track_id = self.parent_eddies[j].track_id


class AssociateMulti:
    """Associate eddies with multiple backward time steps for tracking"""

    def __init__(
        self,
        track_eddies,
        parent_eddies,  ## list of backward eddies
        new_eddies,
        Dt,  ##list of dt
        Tc,
        C=6.5,
    ):
        self.parent_eddies = parent_eddies  # reference backward eddies
        self.new_eddies = new_eddies  # next time eddies
        self.track_eddies = track_eddies
        self._Dt = Dt  # time steps
        self._Tc = Tc
        self._C = C

    search_dist_ref = Associate.search_dist_ref

    def search_dist(self, eddyj, eddyi, dt):
        """Compute search distance for eddy association"""
        return self.search_dist_ref(eddyj, dt) + _vmax_radius(eddyi)

    def ro_avg(self, eddyj):
        istart = max(0, len(self.track_eddies[eddyj.track_id].eddies) - 5)
        n = 0
        ro = 0
        for i in range(istart, len(self.track_eddies[eddyj.track_id].eddies)):
            ro += self.track_eddies[eddyj.track_id].eddies[i].ro
            n += 1
        return ro / n

    def rad_avg(self, eddyj):
        istart = max(0, len(self.track_eddies[eddyj.track_id].eddies) - 5)
        n = 0
        radius = 0
        for i in range(istart, len(self.track_eddies[eddyj.track_id].eddies)):
            radius += self.track_eddies[eddyj.track_id].eddies[i].radius
            n += 1
        return radius / n

    @functools.cached_property
    def cost(self):
        """Cost function between each eddy pair"""
        parents = [eddy for eddies in self.parent_eddies for eddy in eddies]
        dts = [dt for eddies, dt in zip(self.parent_eddies, self._Dt) for eddy in eddies]
        return _association_cost(
            self.new_eddies,
            parents,
            [self.search_dist_ref(eddy, dt) for eddy, dt in zip(parents, dts)],
            [self.rad_avg(eddy) for eddy in parents],
            [self.ro_avg(eddy) for eddy in parents],
            [(0.5 * dt / self._Tc) ** 2 for dt in dts],
        )

    def indexmatching(self):
        index = {}
        cmp = 0
        for k in range(len(self.parent_eddies)):
            for kj in range(len(self.parent_eddies[k])):
                index[cmp] = (k, kj)
                cmp += 1
        return index

    def order(self):
        # compute global matrix
        M = self.cost
        index = self.indexmatching()

        jdel = []  # eliminate already parent eddies that can't be assigned again
        for j in range(M.shape[1]):
            if self.parent_eddies[index[j][0]][index[j][1]].is_parent:
                jdel.append(j)
                del index[j]
        Mclean = np.delete(M, jdel, axis=1)
        index = {i: index[k] for i, k in enumerate(index)}

        # Clean this matrix with impossible connections
        idel = []  # new eddies impossible to match
        for i in range(M.shape[0]):
            if (Mclean[i] > 1e3).all():
                idel.append(i)
        Mclean = np.delete(Mclean, idel, axis=0)  # delete impossible solutions
        # Connect rows with columns with Hungarian algorithm
        raw, col = linear_sum_assignment(Mclean)

        for i, j in zip(raw, col):
            k = index[j][0]
            kj = index[j][1]
            if Mclean[i, j] > 1000:
                continue
            np.delete(self.new_eddies, idel)[i].track_id = self.parent_eddies[k][kj].track_id
            self.parent_eddies[k][kj].is_parent = True


class Track:
    """Individual eddy track containing a temporal sequence of eddies

    Represents a single eddy trajectory through time. Stores the sequence
    of associated :class:`~shoot.eddies.eddies2d.GriddedEddy2D` objects
    and their corresponding times.

    The global information of the track (date of first detection, start
    position and type) is taken from the first eddy given, which starts the
    track. Use :meth:`reconstruct` to give it explicitly when the first
    eddies of the track are not available.

    Parameters
    ----------
    eddy : GriddedEddy2D or list
        Initial eddy or list of eddies.
    time : numpy.datetime64 or list
        Time(s) of the eddy detection(s).
    number : int
        Unique track identifier.
    dt : float
        Time step between detections in seconds.
    Tc : float
        Characteristic time scale for tracking in seconds.
    C : float, default 6.5
        Characteristic eddy drift speed (km/day).

    Attributes
    ----------
    time_first : numpy.datetime64
        Date of the first detection of the track.
    lon_start, lat_start : float
        Position of the first eddy of the track.
    track_type : str
        Type of the first eddy of the track.
    """

    def __init__(
        self,
        eddy,
        time,
        number,
        dt,
        Tc,
        C=6.5,
    ):
        self.eddies = [eddy] if not isinstance(eddy, list) else eddy
        self.number = number
        self.active = True
        self.times = [time] if not isinstance(time, list) else time
        self._dt = dt
        self._Tc = Tc
        self._C = C
        # Global information of the track, from the eddy that starts it
        self.time_first = self.times[0]
        self.lon_start = self.eddies[0].lon
        self.lat_start = self.eddies[0].lat
        self.track_type = self.eddies[0].eddy_type

    @classmethod
    def reconstruct(
        cls, eddies, times, number, dt, Tc, C=6.5, *, time_first, lon_start, lat_start, track_type
    ):
        """Reconstruct a track from its last eddies and its global information

        Parameters
        ----------
        eddies : list
            Eddies of the track, possibly without the first ones.
        times : list
            Times of these eddies.
        number : int
            Unique track identifier.
        dt : float
            Time step between detections in seconds.
        Tc : float
            Characteristic time scale for tracking in seconds.
        C : float, default 6.5
            Characteristic eddy drift speed (km/day).
        time_first : numpy.datetime64
            Date of the first detection of the track.
        lon_start, lat_start : float
            Position of the first eddy of the track.
        track_type : str
            Type of the first eddy of the track.

        Returns
        -------
        Track
        """
        track = cls(eddies, times, number, dt, Tc, C)
        track.time_first = time_first
        track.lon_start = lon_start
        track.lat_start = lat_start
        track.track_type = track_type
        return track

    def update(self, eddy, time):
        self.eddies.append(eddy)
        self.times.append(time)

    @property
    def ds(self):
        return xr.Dataset(
            {
                "date_first_detection": (("eddies"), [self.time_first]),
                "date_last_detection": (("eddies"), [self.times[-1]]),
                "life_time": (
                    ("eddies"),
                    [(self.times[-1] - self.time_first) / np.timedelta64(1, "D")],
                    {"long_name": "Track life time", "units": "day"},
                ),
                "x_start": (("eddies"), [self.lon_start], {"units": "degrees_east"}),
                "y_start": (("eddies"), [self.lat_start], {"units": "degrees_north"}),
                "x_end": (("eddies"), [self.eddies[-1].lon], {"units": "degrees_east"}),
                "y_end": (("eddies"), [self.eddies[-1].lat], {"units": "degrees_north"}),
                "track_type": (("eddies"), [self.track_type]),
            },
            # Tracks are identified by their number, not by their position along eddies
            coords={"eddies": ("eddies", [self.number], {"long_name": "Track number"})},
        )


class Tracks:
    """Collection of eddy tracks over time

    Performs eddy tracking on an :class:`~shoot.eddies.eddies2d.EvolEddies2D`
    object using the Chelton et al. (2011) algorithm with backward association.

    Parameters
    ----------
    eddies : EvolEddies2D
        Detected eddies at multiple time steps.
    nback : int
        Number of backward time steps for multi-step association.
    C : float, default 6.5
        Characteristic eddy drift speed (km/day).
    prune : bool, default False
        Keep only the current state needed to continue the tracking:
        after each time step, the dead tracks, which can no longer be
        associated, are removed, and the alive tracks keep only their last
        ``max(nback, 5)`` eddies. See :meth:`prune`.
    dt : float, optional
        Time step of the tracking in seconds. Defaults to the mean interval
        between the time steps of `eddies`. When it is unknown, with a single
        time step, it is set by the first :meth:`refresh`.

    Notes
    -----
    The parents of the eddies of a time step are the eddies of the previous
    time steps that are at most ``nback`` time steps of `dt` before it. A time
    step is located by its date, so a time step without eddy, which is not
    written in the tracking file, does not shift the others.
    """

    def __init__(
        self,
        eddies,
        nback,
        C=6.5,
        prune=False,
        dt=None,
        **attrs,
    ):
        self.eddies = eddies  #  EvolEddies object
        self.times = [e.time for e in eddies.eddies]  # corresponding time vector
        self.nback = nback
        self._C = C
        self._set_dt(eddies.dt if dt is None else dt)
        self.nb_tracks = 0
        self.prune_tracks = prune
        self.attrs = attrs
        self.track_eddies = {}  # list of tracks

    def _set_dt(self, dt):
        """Set the time step of the tracking in seconds, and the time scale"""
        self._dt = dt
        self._Tc = None if dt is None else self.nback * dt
        self.nb_step = None if dt is None else int(self._Tc / self._dt)  # maximum backward timesteps

    def _steps_between(self, time0, time1):
        """Number of time steps of the tracking between two dates

        Rounded, so that slightly irregular dates count as the expected number of
        time steps, as the former selection by index did.
        """
        return int(round((time1 - time0) / np.timedelta64(1, "s") / self._dt))

    def _parent_steps(self, i):
        """Indices and intervals in seconds of the parent time steps of time step i

        The time steps at most ``nback`` time steps of :attr:`dt` before time
        step i, from the most recent one.
        """
        steps, dts = [], []
        for j in range(i - 1, -1, -1):
            k = self._steps_between(self.times[j], self.times[i])
            if k > self.nback:
                break
            if k >= 1:
                steps.append(j)
                dts.append(self._dt * k)
        return steps, dts

    @property
    def nkeep(self):
        """Number of eddies kept per alive track when pruning

        The last ``nback`` time steps give the parent eddies, and the last 5
        eddies of a track give its mean radius and Rossby number.
        """
        return max(self.nback, 5)

    def _is_alive(self, track, i):
        """Whether a track can still be associated after the time step i

        The next time step looks for parents up to ``nback`` time steps before it,
        that is up to ``nback - 1`` time steps before time step i: a track whose
        last eddy is older is dead. Time steps are located by their date.
        """
        return self._steps_between(track.times[-1], self.times[i]) <= self.nback - 1

    def prune(self, i=None):
        """Remove what is no longer needed to continue the tracking after time step i

        The dead tracks are removed and the alive tracks keep only their last
        :attr:`nkeep` eddies. The time steps are counted in the time steps of
        the tracking (:attr:`dt`), not in days.

        Parameters
        ----------
        i : int, optional
            Index of the time step just processed, the last one by default.
        """
        if i is None:
            i = len(self.times) - 1
        for number in list(self.track_eddies):
            track = self.track_eddies[number]
            if not self._is_alive(track, i):
                del self.track_eddies[number]
            elif len(track.eddies) > self.nkeep:
                track.eddies = track.eddies[-self.nkeep :]
                track.times = track.times[-self.nkeep :]

    @classmethod
    def reconstruct(cls, ds, nback, C=6.5, prune=False):
        """Reconstruct tracks from a tracked xarray dataset

        The time step of the tracking is read in the ``tracking_dt`` attribute
        when it exists, since the dates of a pruned file, or of a file with time
        steps without eddy, are not regular. A pruned file must have been
        written with at least `nback` backward time steps.
        """
        if int(ds.attrs.get("pruned", 0)) and int(ds.attrs.get("nbackward", nback)) < nback:
            raise ValueError(
                f"This pruned tracking file only holds the eddies needed for "
                f"{ds.attrs['nbackward']} backward time steps: it cannot be updated "
                f"with {nback} backward time steps"
            )
        ## Reconstruct eddies
        eddies = seddies.EvolEddies2D.reconstruct(ds)
        dt = float(ds.attrs["tracking_dt"]) if "tracking_dt" in ds.attrs else eddies.dt
        ## Reconstruct tracks
        track_eddies = {}  # dictionary of tracks
        for i in np.unique(ds.track_id):
            tmp = ds.where(ds.track_id == i, drop=True)  # select eddies belonging to track i
            trace_times = list(tmp.time.values)
            trace_number = int(i)
            trace_eddies = []
            for j in range(len(tmp.obs)):
                trace_eddies.append(seddies.Eddy.reconstruct(tmp.isel(obs=j), track=True))
            # Global information of the track, read in the file since its first
            # eddies may not be there
            if "eddies" in ds.coords:
                info = ds.sel(eddies=i)
            else:  # former files: track numbers are the positions along eddies
                info = ds.isel(eddies=int(i))
            track_eddies[int(i)] = Track.reconstruct(
                trace_eddies,
                trace_times,
                trace_number,
                dt,
                None if dt is None else dt * nback,
                C,
                time_first=info.date_first_detection.values[()],
                lon_start=float(info.x_start.values),
                lat_start=float(info.y_start.values),
                track_type=str(info.track_type.values),
            )
        my_tracks = cls(eddies, nback, C, prune=prune, dt=dt)
        my_tracks.track_eddies = track_eddies
        # Next track number: the numbers are not contiguous once dead tracks are removed
        my_tracks.nb_tracks = max(track_eddies) + 1 if track_eddies else 0
        return my_tracks

    @property
    def ds(self):
        ds = None
        # Sorted by number, as read back: numbers are reused in creation order when pruning
        for nb_track in sorted(self.track_eddies):
            track = self.track_eddies[nb_track]
            if ds is None:
                ds = track.ds
            else:
                ds = xr.concat([ds, track.ds], dim="eddies")
        ds_eddies = self.eddies.ds
        if self.prune_tracks:
            # Only the eddies still referenced by the alive tracks, identified by
            # their track and time since a track has at most one eddy per time step
            kept = {
                (int(number), np.datetime64(time, "ns"))
                for number, track in self.track_eddies.items()
                for time in track.times
            }
            mask = [
                (int(number), np.datetime64(time, "ns")) in kept
                for number, time in zip(ds_eddies.track_id.values, ds_eddies.time.values)
            ]
            ds_eddies = ds_eddies.isel(obs=np.flatnonzero(mask))
        ds = xr.merge([ds_eddies, ds], compat="override")
        # Parameters needed to update the tracking from this file
        if self._dt is not None:
            ds.attrs["tracking_dt"] = float(self._dt)
        ds.attrs["nbackward"] = int(self.nback)
        ds.attrs["pruned"] = int(self.prune_tracks)
        return ds

    def to_netcdf(self, path_nc):
        "Save to NetCDF format"
        self.ds.to_netcdf(path_nc)

    def track_init(self):
        logger.info("Initializing tracks from first time step")
        for i, eddy in enumerate(self.eddies.eddies[0].eddies):  # initialized with the first detected eddies
            self.track_eddies[i] = Track(eddy, self.times[0], i, self._dt, self._Tc, self._C)
            eddy.track_id = i  # update eddy track number
            self.nb_tracks += 1

    def _new_track_number(self):
        """Number of a new track

        When pruning, the smallest number not used by an alive track, so that the
        numbers do not grow forever: the numbers of dead tracks are reused.
        Otherwise, the next number, so that a number identifies a single track
        over the whole history.
        """
        if self.prune_tracks:
            number = 0
            while number in self.track_eddies:
                number += 1
            return number
        return self.nb_tracks

    def _track_step(self, i):
        """Associate the eddies of time step i, then create or extend their tracks"""
        t = self.times[i]
        logger.debug("Tracking time step: %s", t)
        new_eddies = self.eddies.eddies[i].eddies
        steps, dts = self._parent_steps(i)
        self.update_multi([self.eddies.eddies[j].eddies for j in steps], new_eddies, dts)
        for eddy in new_eddies:
            if eddy.track_id is None:  # Create a new track
                number = self._new_track_number()
                self.track_eddies[number] = Track(eddy, t, number, self._dt, self._Tc, self._C)
                eddy.track_id = number  # update eddy track number
                self.nb_tracks = max(self.nb_tracks, number + 1)

            else:  ## append to existing track
                self.track_eddies[eddy.track_id].update(eddy, t)
        if self.prune_tracks:
            self.prune(i)

    def track_steps(self):
        logger.info("Processing tracking steps")
        for i in range(1, len(self.times)):  # compute tracking on all following time steps
            self._track_step(i)

    def track_step(self):
        """
        Track only for the last eddies.
        Supposes the job has been done before for others.
        Useful for update concerns.
        """
        self._track_step(len(self.times) - 1)

    def tracking(self):
        """compute the eddy tracking"""
        self.track_init()
        self.track_steps()
        # return self.track_eddies

    def update(self, parent_eddies, new_eddies, Dt):
        """Update based on last detected eddies"""
        Associate(self.track_eddies, parent_eddies, new_eddies, Dt, self._Tc, self._C).order()

    def update_multi(self, parent_eddies, new_eddies, Dt):
        """Update based on several preceding time eddies"""
        AssociateMulti(self.track_eddies, parent_eddies, new_eddies, Dt, self._Tc, self._C).order()

    def refresh(self, new_eddies):
        """refresh a track with a new Eddies object (next time)"""
        if self._dt is None:  # tracking started from a single time step
            self._set_dt((new_eddies.time - self.times[-1]) / np.timedelta64(1, "s"))
        self.eddies.add(new_eddies)
        self.times.append(new_eddies.time)
        self.track_step()


def track_eddies(eddies, nback, C=6.5, prune=False):
    """Track eddies across time steps

    Parameters
    ----------
    eddies : EvolEddies2D
        Detections at several time steps.
        The time interval should preferably be constant.
    nback : int
        Number of backward time steps for eddy tracking.
        Typically around 10 days for satellite altimetry
        and 1 or 2 days for numerical simulations.
    C : float, default 6.5
        Characteristic eddy drift speed (km/day).
    prune : bool, default False
        Keep only the current state needed to update the tracking with
        :func:`update_tracks`: the alive tracks, which can still be
        associated, and their last ``max(nback, 5)`` eddies. The numbers of
        dead tracks are reused. Meant for operational runs, where the history
        is not needed.

    Returns
    -------
    Tracks
        Tracks object with eddy trajectories.

    Example
    -------
    >>> from shoot.eddies.track import track_eddies
    >>> tracks = track_eddies(evol_eddies, nback=10)  # doctest: +SKIP
    >>> tracks.to_netcdf("tracked.nc")  # doctest: +SKIP

    Current state only, for daily updates:

    >>> track_eddies(evol_eddies, nback=10, prune=True).to_netcdf("state.nc")  # doctest: +SKIP
    """
    tracks = Tracks(eddies, nback, C=C, prune=prune)
    tracks.tracking()
    return tracks


def update_tracks(ds, new_eddies, nback, C=6.5, prune=None):
    """Update tracking based on new eddies detection

    Parameters
    ----------
    ds : xarray.Dataset
        Already tracked period, as written by :meth:`Tracks.to_netcdf`.
    new_eddies : Eddies2D
        Detections at the new time step. They get their track numbers, so a
        new detection is needed for each update.
    nback : int
        Number of backward time steps for eddy tracking.
        Typically around 10 days for satellite altimetry
        and 1 or 2 days for numerical simulations.
        A pruned file cannot be updated with more backward time steps than it
        was written with.
    C : float, default 6.5
        Characteristic eddy drift speed (km/day).
    prune : bool, optional
        Keep only the current state, see :func:`track_eddies`. By default, as
        the tracking file (``pruned`` attribute), so that a pruned file stays
        pruned from one update to the next.

    Returns
    -------
    Tracks
        Updated tracks object.

    Example
    -------
    Daily update of a pruned tracking file:

    >>> import xarray as xr
    >>> from shoot.eddies.track import update_tracks
    >>> with xr.open_dataset("state.nc") as ds:  # doctest: +SKIP
    ...     tracks = update_tracks(ds.load(), new_eddies, nback=10)
    >>> tracks.to_netcdf("state.nc")  # doctest: +SKIP
    """
    if any(eddy.track_id is not None for eddy in new_eddies.eddies):
        raise ValueError(
            "The new eddies are already tracked: detect them again for each update of a tracking"
        )
    if prune is None:
        prune = bool(int(ds.attrs.get("pruned", 0)))
    tracks = Tracks.reconstruct(ds, nback, C=C, prune=prune)
    tracks.refresh(new_eddies)
    return tracks
