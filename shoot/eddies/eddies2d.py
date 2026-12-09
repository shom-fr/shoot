#!/usr/bin/env python3
"""
2D eddy detection and analysis

Functions and classes for detecting and analyzing mesoscale eddies from
horizontal velocity fields using local angular momentum and contour methods.
"""

import contextlib
import functools
import gc
import json
import logging
import os
from itertools import repeat
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import psutil
import xarray as xr

from .. import dyn as sdyn
from .. import fit as sfit
from .. import geo as sgeo
from .. import grid as sgrid
from .. import meta as smeta
from .. import num as snum
from .. import paral as sparal
from .. import plot as splot
from .. import streamline as strl
from ..core import contours as ccontours
from ..core import eddies as ceddies

logger = logging.getLogger(__name__)

COLORS = {"anticyclone": "tab:red", "cyclone": "tab:blue", "undefined": "0.5"}

#: Attributes of the eddy variables written to netcdf
EDDY_VAR_ATTRS = {
    "i_cen": {"long_name": "Grid index of the eddy center along x"},
    "j_cen": {"long_name": "Grid index of the eddy center along y"},
    "x_cen": {"long_name": "Longitude of the eddy center", "units": "degrees_east"},
    "y_cen": {"long_name": "Latitude of the eddy center", "units": "degrees_north"},
    "ro": {"long_name": "Rossby number", "units": "1"},
    "radius": {"long_name": "Radius of the fitted ellipse", "units": "km"},
    "length": {"long_name": "Perimeter of the fitted ellipse", "units": "km"},
    "x_ell": {"long_name": "Longitude of the fitted ellipse center", "units": "degrees_east"},
    "y_ell": {"long_name": "Latitude of the fitted ellipse center", "units": "degrees_north"},
    "a_ell": {"long_name": "Semi-major axis of the fitted ellipse", "units": "km"},
    "b_ell": {"long_name": "Semi-minor axis of the fitted ellipse", "units": "km"},
    "angle_ell": {"long_name": "Orientation angle of the fitted ellipse", "units": "degrees"},
    "eff_radius": {"long_name": "Mean radius of the boundary contour", "units": "m"},
    "eff_length": {"long_name": "Length of the boundary contour", "units": "m"},
    "vmax_radius": {"long_name": "Mean radius of the maximal speed contour", "units": "m"},
    "vmax_length": {"long_name": "Length of the maximal speed contour", "units": "m"},
    "vmax": {"long_name": "Mean speed along the maximal speed contour", "units": "m s-1"},
    "x_eff_contour": {"long_name": "Longitudes of the boundary contour", "units": "degrees_east"},
    "y_eff_contour": {"long_name": "Latitudes of the boundary contour", "units": "degrees_north"},
    "x_vmax_contour": {"long_name": "Longitudes of the maximal speed contour", "units": "degrees_east"},
    "y_vmax_contour": {"long_name": "Latitudes of the maximal speed contour", "units": "degrees_north"},
}

#: Optional diagnostics of the eddies, written to netcdf when computed for all the eddies
EDDY_DIAG_ATTRS = {
    "acoustic_impact": {
        "long_name": "Acoustic impact, sum of the relative differences of the acoustic "
        "parameters inside and outside the eddy",
        "units": "1",
    },
}

#: Global attributes that describe eddies read from a PV file (:meth:`Eddies2D.from_pv`)
PV_ATTRS = ("source", "pv_file", "eff_factor", "eff_contour")

#: Acoustic impact read from the class ``Tendance`` of a PV file: the center of the class
PV_TENDANCE_IMPACT = {1: 0.5, 2: 1.5, 3: 2.5}


def impact_to_tendance(impact):
    """Class of an acoustic impact, written as ``Tendance`` in a PV file

    Parameters
    ----------
    impact : float or None

    Returns
    -------
    int or str
        1 if the impact is < 1 (low impact), 2 if it is in [1, 2[ (impact),
        3 if it is >= 2 (high impact), ``"-"`` if it is None or NaN.
    """
    if impact is None or not np.isfinite(impact):
        return "-"
    return 1 if impact < 1 else 2 if impact < 2 else 3


def tendance_to_impact(tendance):
    """Acoustic impact from the class ``Tendance`` of a PV file

    Parameters
    ----------
    tendance : str or None
        Value of ``Tendance``: 1, 2 or 3, None if missing.

    Returns
    -------
    float or None
        Center of the class (:data:`PV_TENDANCE_IMPACT`): 0.5, 1.5 or 2.5,
        None if missing.

    Raises
    ------
    ValueError
        If the value is not a class.
    """
    if tendance is None:
        return
    try:
        return PV_TENDANCE_IMPACT[int(tendance)]
    except (ValueError, KeyError):
        raise ValueError(
            f"Unknown Tendance {tendance!r}: expected one of {', '.join(map(str, PV_TENDANCE_IMPACT))}"
        ) from None


def _read_km(ds, name):
    """Read a global attribute such as ``"50 km"`` as a float, None if absent or unknown"""
    value = ds.attrs.get(name)
    if value is None:
        return
    value = str(value).removesuffix("km").strip()
    if value == "None":
        return
    return float(value)


#: Minimal estimated sequential time (s) of the processing of the center
#: candidates of a single field to automatically process them in parallel
PARAL_MIN_SECONDS = 2.0

#: Number of center candidates processed sequentially to estimate
#: the sequential time of all candidates
PARAL_SAMPLE_SIZE = 10

#: Minimal number of time steps to automatically process them in parallel
PARAL_MIN_TIMES = 2


def _detect_eddies_step(args):
    """Sequential detection of eddies at a single time step, for pool workers"""
    u, v, ssh, kwargs = args
    return Eddies2D.detect_eddies(u, v, ssh=ssh, paral=False, verbose=False, **kwargs)


def find_eddy_centers(u, v, window, dx=None, dy=None, paral=False):
    """Detect eddy centers from velocity field

    Uses local normalized angular momentum peaks in vortex-dominated
    regions (negative Okubo-Weiss) to identify eddy centers.

    Parameters
    ----------
    u : xarray.DataArray
        Zonal velocity component (2D).
    v : xarray.DataArray
        Meridional velocity component (2D).
    window : float
        Search window size in kilometers.
    dx : xarray.DataArray, optional
        Grid resolution along X in meters.
    dy : xarray.DataArray, optional
        Grid resolution along Y in meters.
    paral : bool, default False
        Use parallel processing for peak detection.

    Returns
    -------
    xarray.Dataset
        Dataset with detected eddy center locations and properties.
    """
    assert u.ndim == 2, "It only works for 2d arrays for the moment"
    dx, dy = sgrid.get_dx_dy(u, dx=dx, dy=dy)
    dxm = np.nanmean(dx)
    dym = np.nanmean(dy)

    # LNAM peaks where OW < 0
    centers = ceddies.find_centers(u.values, v.values, dxm, dym, window, paral=paral)
    ii, jj, wx, wy = centers.i, centers.j, centers.wx, centers.wy

    # Sort cyclones and anti-cyclones
    lat2d, lon2d = xr.broadcast(smeta.get_lat(u), smeta.get_lon(u))
    xx, yy = lon2d.values, lat2d.values
    ecorio = sdyn.get_coriolis(yy[jj, ii])
    elons = xx[jj, ii]
    elats = yy[jj, ii]
    elnam = centers.lnam
    eow = centers.ow

    return xr.Dataset(
        {
            "lnam": (
                "neddies",
                elnam,
                {"long_name": "Local normalized angular momentum"},
            ),
            "coriolis": (
                "neddies",
                ecorio,
                {"long_name": "Coriolis parameter"},
            ),
            "ow": ("neddies", eow, {"long_name": "Okubo-Weiss"}),
        },
        coords={
            "gi": ("neddies", ii, {"long_name": "Grid indices along X"}),
            "gj": ("neddies", jj, {"long_name": "Grid indices along Y"}),
            "lon": ("neddies", elons, {"long_name": "Longitudes"}),
            "lat": ("neddies", elats, {"long_name": "Latitudes"}),
        },
        attrs={
            "window": window,
            "wx": wx,
            "wy": wy,
            "dx_mean": dxm,
            "dy_mean": dym,
        },
    )


class Ellipse:
    """Ellipse representation for eddy contours

    Parameters
    ----------
    lon : float
        Center longitude in degrees.
    lat : float
        Center latitude in degrees.
    a : float
        Semi-major axis in kilometers.
    b : float
        Semi-minor axis in kilometers.
    angle : float
        Orientation angle in degrees.
    sign : int, default 0
        Rotation sign.
    fit : float, optional
        Fit error metric.
    """

    def __init__(self, lon, lat, a, b, angle, sign=0, fit=None):
        self.lon, self.lat, self.a, self.b, self.angle, self.sign = (
            lon,
            lat,
            a,
            b,
            angle,
            sign,
        )
        self.fit_error = fit
        self.radius = np.sqrt(self.a * self.b)
        self.length = np.pi * (3 * (self.a + self.b) - np.sqrt((3 * self.a + self.b) * (self.a + 3 * self.b)))

    @classmethod
    def from_coords(cls, lons, lats):
        """Create ellipse from coordinate arrays"""
        params, fit = sfit.fit_ellipse_from_coords(lons, lats, get_fit=True)
        return cls(*(list(params.values()) + [0, fit]))

    @classmethod
    def reconstruct(cls, elon, elat, a, b, angle):
        """Reconstruct ellipse from parameters"""
        return cls(elon, elat, a, b, angle)

    @property
    def _params_str_(self):
        return f"lon={self.lon}, lat={self.lat}, a={self.a}, b={self.b}, angle={self.angle}, sign={self.sign}"

    def __str__(self):
        return f"Ellipse({self._params_str_})"

    def __repr__(self):
        return f"<{self}>"

    def to_json(self):
        """Export ellipse parameters as JSON string"""
        obj = {
            "lon": self.lon,
            "lat": self.lat,
            "a": self.a,
            "b": self.b,
            "angle": self.angle,
            "eddy_type": self.eddy_type,
        }
        return json.dumps(obj)

    @property
    def eddy_type(self):
        """Eddy type based on rotation and hemisphere"""
        if self.sign == 0:
            return "undefined"
        if (self.sign * self.lat) > 0:
            return "cyclone"
        return "anticyclone"

    @property
    def color(self):
        """Color for plotting based on eddy type"""
        return COLORS[self.eddy_type]

    @property
    def sample(self):
        """Sample points along ellipse perimeter"""
        theta = np.radians(self.angle)
        ca = np.cos(theta)
        sa = np.sin(theta)

        angles = np.linspace(0, 360.0, 100)
        alphas = np.radians(angles)
        cas = np.cos(alphas)
        sas = np.sin(alphas)

        am = self.a * 1e3
        bm = self.b * 1e3
        x = sgeo.deg2m(self.lon, self.lat) + am * ca * cas - bm * sa * sas
        y = sgeo.deg2m(self.lat) + am * sa * cas + bm * ca * sas

        return x, y

    def plot(self, ax=None, color=None, npts=100, **kwargs):
        """Plot ellipse on map axes"""
        if color is None:
            color = self.color

        return splot.plot_ellipse(
            self.lon,
            self.lat,
            self.a,
            self.b,
            self.angle,
            ax=ax,
            npts=npts,
            color=color,
            **kwargs,
        )


def _eddy_contour_to_dataset(contour, lon_center, lat_center):
    """Convert a :class:`shoot.core.eddies.EddyContour` to a dataset"""
    ellipse = Ellipse(*contour.ellipse.values(), 0, contour.fit_error)
    ellipse.sign = np.sign(contour.mean_angular_momentum)
    return xr.Dataset(
        {
            "line": (("npts", "ncoords"), contour.line),
            "u": ("npts", contour.u, {"long_name": "Velocity along X"}),
            "v": ("npts", contour.v, {"long_name": "Velocity along Y"}),
            "am": ("npts", contour.am, {"long_name": "Angular momentum", "units": "m2.s-2"}),
            "dx": ("npts", contour.dx, {"units": "m"}),
            "dy": ("npts", contour.dy, {"units": "m"}),
        },
        coords={
            "lon": ("npts", contour.lon, {"long_name": "Longitude"}),
            "lat": ("npts", contour.lat, {"long_name": "Latitude"}),
        },
        attrs={
            "ssh": contour.level,
            "lon_center": lon_center,
            "lat_center": lat_center,
            "ellipse": ellipse,
            "mean_velocity": contour.mean_velocity,
            "mean_angular_momentum": contour.mean_angular_momentum,
            "radius": contour.radius,
            "length": contour.length,
        },
    )


class GriddedEddy2D:
    """An eddy detected on a grid with contour and ellipse properties

    Represents a single eddy candidate at a grid point. Given a local
    velocity field, it computes SSH contours, fits ellipses, and determines
    eddy boundaries and maximum velocity contours.

    Parameters
    ----------
    i : int
        Grid index along X for the eddy center.
    j : int
        Grid index along Y for the eddy center.
    u : xarray.DataArray
        Local zonal velocity field.
    v : xarray.DataArray
        Local meridional velocity field.
    ssh : xarray.DataArray, optional
        Local SSH field. If None, computed from streamfunction.
    dx : xarray.DataArray, optional
        Grid resolution along X in meters.
    dy : xarray.DataArray, optional
        Grid resolution along Y in meters.
    max_ellipse_error : float, default 0.01
        Maximum allowed ellipse fit error.
    min_radius : float, optional
        Minimum eddy radius in km.
    lon2d : ndarray, optional
        2D longitudes of the local fields. Inferred from `u` if not provided.
    lat2d : ndarray, optional
        2D latitudes of the local fields. Inferred from `u` if not provided.
    """

    def __init__(
        self,
        i,
        j,
        u,
        v,
        ssh=None,
        dx=None,
        dy=None,
        uv_error=0.01,
        max_ellipse_error=0.01,  # 0.1,  # 0.03,  # 0.01,
        nlevels=100,
        robust=0.03,
        lon2d=None,
        lat2d=None,
        **attrs,
    ):
        self.i, self.j = i, j
        if lon2d is None or lat2d is None:
            lat2d, lon2d = xr.broadcast(smeta.get_lat(u), smeta.get_lon(u))
            lon2d, lat2d = lon2d.values, lat2d.values
        self._lon2d, self._lat2d = lon2d, lat2d
        self.glon, self.glat = float(lon2d[j, i]), float(lat2d[j, i])
        self.u, self.v = u, v
        self._ssh = ssh
        self._dx, self._dy = sgrid.get_dx_dy(u, dx=dx, dy=dy)
        self.uv_error = uv_error
        self.max_ellipse_error = max_ellipse_error
        self.nlevels = nlevels
        self.robust = robust
        self.track_id = None
        self.is_parent = False
        self.attrs = attrs

    @functools.cached_property
    def ssh(self):
        """Sea surface height field

        Without SSH, the streamfunction integrated from the eddy center
        is converted to an equivalent SSH in meters with the Coriolis
        parameter at the center.
        """
        if self._ssh is not None:
            return self._ssh
        return 1e3 * self.f_center * strl.psi(self.u, self.v, ci=self.i, cj=self.j) / sdyn.GRAVITY

    @functools.cached_property
    def _uvgeos(self):
        return sdyn.get_geos(self.ssh)

    @property
    def ugeos(self):
        """Geostrophic zonal velocity"""
        return self._uvgeos[0]

    @property
    def vgeos(self):
        """Geostrophic meridional velocity"""
        return self._uvgeos[1]

    @functools.cached_property
    def contours(self):
        """Closed contours around the center that are well fitted by an ellipse"""
        contours = ceddies.find_eddy_contours(
            self.ssh.values,
            self.u.values,
            self.v.values,
            self._lon2d,
            self._lat2d,
            self.i,
            self.j,
            nlevels=self.nlevels,
            robust=self.robust,
            max_ellipse_error=self.max_ellipse_error,
        )
        return [_eddy_contour_to_dataset(contour, self.glon, self.glat) for contour in contours]

    @functools.cached_property
    def ncontours(self):
        return len(self.contours)

    def is_eddy(self, min_radius):
        if not self.ncontours:
            return False
        if min_radius and self.radius < min_radius:
            return False
        if np.isnan(self.vmax_contour.mean_velocity):
            return False
        return True

    @functools.cached_property
    def boundary_contour(self):
        if not self.ncontours:
            return
        dsb = self.contours[ceddies.argmax_first([ds.length for ds in self.contours])]
        dsb["lon_int"], dsb["lat_int"] = ccontours.smooth_contour(dsb.lon.values, dsb.lat.values, tol=1e-10)
        return dsb

    @property
    def ellipse(self):
        """Ellipse fitted from :attr:`boundary_contour` or None"""
        if self.ncontours:
            return self.vmax_contour.ellipse

    @functools.cached_property
    def radius(self):  # differs from AMEDA which compute from the AREA
        """Radius deduced from :attr:`ellipse` or 0"""
        if not self.ncontours:
            return 0.0
        return self.ellipse.radius

    @functools.cached_property
    def length(self):  # differs from AMEDA which compute from the AREA
        """Length deduced from :attr:`ellipse` or 0"""
        if not self.ncontours:
            return 0.0
        return self.ellipse.length

    @functools.cached_property
    def f_center(self):
        return 2 * sdyn.OMEGA * np.sin(np.deg2rad(self.glat))

    @functools.cached_property
    def ro(self):
        """Rossby number of the eddy"""
        return self.vmax_contour.mean_velocity / (self.f_center * self.vmax_contour.radius)

    @functools.cached_property
    def elon(self):
        """Longitude of :attr:`ellipse` or None"""
        if self.ellipse:
            return self.ellipse.lon

    @functools.cached_property
    def elat(self):
        """Latitude of :attr:`ellipse` or None"""
        if self.ellipse:
            return self.ellipse.lat

    @functools.cached_property
    def lon(self):
        """Longitude of center either from grid or :attr:`ellipse`"""
        return self.ellipse.lon if self.ellipse else self.glon

    @functools.cached_property
    def lat(self):
        """Latitude of center either from grid or :attr:`ellipse`"""
        return self.ellipse.lat if self.ellipse else self.glat

    @functools.cached_property
    def vmax_contour(self):
        if not self.ncontours:
            return
        dsv = self.contours[ceddies.argmax_first([ds.mean_velocity for ds in self.contours])]
        dsv["lon_int"], dsv["lat_int"] = ccontours.smooth_contour(dsv.lon.values, dsv.lat.values)
        return dsv

    @property
    def sign(self):
        if not self.ncontours:
            return 0
        return np.sign(self.vmax_contour.mean_angular_momentum)

    @functools.cached_property
    def coriolis(self):
        return sdyn.get_corio(self.lat)

    @functools.cached_property
    def eddy_type(self):
        if not self.ncontours:
            return "invalid"
        if (self.sign * self.lat) > 0:
            return "cyclone"
        return "anticyclone"

    @functools.cached_property
    def color(self):
        return COLORS.get(self.eddy_type, COLORS["undefined"])

    def contains_points(self, lons, lats):
        points = np.array([lons, lats]).T
        return snum.points_in_polygon(
            points,
            np.array([self.boundary_contour.lon, self.boundary_contour.lat]).T,
        )

    @functools.cached_property
    def _vmax_polygon(self):
        """Numpy (n, 2) array of the :attr:`vmax_contour` coordinates"""
        return np.ascontiguousarray(np.array([self.vmax_contour.lon.values, self.vmax_contour.lat.values]).T)

    def contains_eddy(self, eddy):
        valid = snum.points_in_polygon(eddy._vmax_polygon, self._vmax_polygon)
        return valid.all()

    def intersects_eddy(self, eddy):
        return snum.any_points_in_polygon(eddy._vmax_polygon, self._vmax_polygon)

    def plot(self, ax=None, lw=1, color=None, vmax=False, boundary=False, **kwargs):
        """Quickly plot the eddy"""
        if ax is None:
            ax = plt.gca()
        if color is None:
            color = self.color
        kw = dict(color=color, **kwargs)
        out = {"center": ax.scatter(self.lon, self.lat, **kw)}
        if self.ncontours:
            out["ellipse"] = self.ellipse.plot(ax=ax, lw=lw / 2, **kw)
            if vmax:
                out["velmax"] = ax.plot(
                    self.vmax_contour.lon,
                    self.vmax_contour.lat,
                    "--",
                    lw=lw,
                    **kw,
                )
            if boundary:
                out["boundary"] = ax.plot(
                    self.boundary_contour.lon_int,
                    self.boundary_contour.lat_int,
                    lw=lw,
                    **kw,
                )
        return out

    def lignes(self, nb_eddy, date):
        tendance = impact_to_tendance(getattr(self, "acoustic_impact", None))
        "provide the expected lignes for plan vecteur format"
        lignes_tmp = [
            f"{'Nom':<38}{f'A{nb_eddy:02d}':<3}\n",
            f"{'Reference':<38}{nb_eddy:<3.0f}\n",
            f"{'Commentaire':<38}{'-':<3}\n",
            f"{'Indice_de_fiabilite':<38}{'-':<3}\n",
            f"{'Antecedents':<38}{'-':<3}\n",
            f"{'Gisements':<38}{'toto.gisement':<3}\n",
            f"{'Origines':<38}{'MODELsea_surface_elevation':<26}\n",
            f"{'Date':<38}{str(date).replace('T', '/')[:16]:<3}\n",
            f"{'Suivi':<38}{f'/A{nb_eddy:.0f}/-':<3}\n",
            "Liste_Points(lon/lat)\n",
        ]
        list_points = [
            f"{lon:.4f}/{lat:.4f}\n" for lon, lat in zip(self.vmax_contour.lon_int, self.vmax_contour.lat_int)
        ]
        lignes_tmp += list_points
        lignes_tmp += [
            f"{'Surface(km2)':<38}{np.pi * self.ellipse.a * self.ellipse.b:<3.0f}\n",
            f"{'Longueur(km)':<38}{2 * self.ellipse.a:<3.1f}\n",  # ellipse demi grand axe
            f"{'Largeur(km)':<38}{2 * self.ellipse.b:<3.1f}\n",  # ellipse demi petit axe
            # f"{'Tendance':<38}{'-':<3}\n",
            f"{'Tendance':<38}{tendance:<3}\n",
            f"{'Module_de_vitesse(m/s)':<38}{self.vmax_contour.mean_velocity:<3.3f}\n",
            f"{'Orientation/E(deg)':<38}{self.ellipse.angle:<3.1f}\n",
            f"{'Centre(lon/lat)':<38}{f'{self.lon:.4f}/{self.lat:.4f}':<3}\n"
            f"{'Sens_de_rotation':<38}{self.eddy_type.capitalize()[:-1] + 'ique':<3}\n",
            f"{'Valeur_pointee_interieure(lon/lat)':<38}{'-':<3}\n",
            f"{'Valeur_pointee_exterieure(lon/lat)':<38}{'-':<3}\n",
            f"{'Profil_hydro_interieur(lon/lat)':<38}{'-':<3}\n",
            f"{'Profil_hydro_exterieur(lon/lat)':<38}{'-':<3}\n",
            "\n",
            "\n",
        ]
        return lignes_tmp

    def plot_previ(self, ax=None, lw=1, color=None, **kwargs):
        """Quickly plot the eddy"""
        if ax is None:
            ax = plt.gca()
        if color is None:
            color = self.color
        kw = dict(color=color, **kwargs)
        out = {"center": ax.scatter(self.lon, self.lat, **kw)}
        if self.ncontours:
            out["ellipse"] = self.ellipse.plot(ax=ax, lw=lw / 2, **kw)
            out["velmax"] = ax.plot(self.vmax_contour.lon, self.vmax_contour.lat, "--", lw=lw, **kw)
        return out


def _mean_distance(lons, lats, lon_center, lat_center):
    """Mean distance in meters of the points of a closed contour to a center

    The last point, equal to the first one, is not counted twice.
    """
    xdist = sgeo.deg2m(lons[:-1] - lon_center, lat_center)
    ydist = sgeo.deg2m(lats[:-1] - lat_center)
    return float(np.mean(np.sqrt(xdist**2 + ydist**2)))


class Eddy:
    """Lightweight eddy representation reconstructed from saved data

    Unlike :class:`GriddedEddy2D`, this class does not perform any computation.
    It is used to reconstruct eddies from NetCDF datasets for visualization
    and tracking purposes.
    """

    def __init__(
        self,
        time,
        lon,
        lat,
        i,
        j,
        ro,
        eddy_type,
        track_id,
        is_parent,
        radius,
        length,
        eff_radius,
        eff_length,
        vmax_radius,
        vmax_length,
        vmax,
        x_eff,
        y_eff,
        x_vmax,
        y_vmax,
        elon,
        elat,
        a,
        b,
        angle,
    ):
        self.time = time
        self.lon = lon
        self.lat = lat
        self.i = i
        self.j = j
        self.ro = ro
        self.radius = radius
        self.length = length
        self.eff_radius = eff_radius
        self.eff_length = eff_length
        self.vmax = vmax
        self.vmax_length = vmax_length
        self.vmax_radius = vmax_radius
        self.ellipse = Ellipse.reconstruct(elon, elat, a, b, angle)
        self.eddy_type = eddy_type
        self.track_id = track_id
        self.is_parent = is_parent
        self.x_eff = x_eff
        self.y_eff = y_eff
        self.x_vmax = x_vmax
        self.y_vmax = y_vmax

    @classmethod
    def reconstruct(cls, ds, track):
        if track:
            track_id = int(ds.track_id.values)
            if "eddies" in ds.coords:  # tracks identified by their number
                eddy_type = str(ds.track_type.sel(eddies=track_id).values)
            else:  # former files: track numbers are the positions along eddies
                eddy_type = str(ds.track_type[track_id].values)
        else:
            eddy_type = str(ds.eddy_type.values)
            track_id = None

        eddy = cls(
            ds.time.values,
            float(ds.x_cen.values),
            float(ds.y_cen.values),
            int(ds.i_cen.values),
            int(ds.j_cen.values),
            float(ds.ro.values),
            eddy_type,
            track_id,
            bool(ds.is_parent.values),
            float(ds.radius.values),
            float(ds.length.values),
            float(ds.eff_radius.values),
            float(ds.eff_length.values),
            float(ds.vmax_radius.values),
            float(ds.vmax_length.values),
            float(ds.vmax.values),
            ds.x_eff_contour.values,
            ds.y_eff_contour.values,
            ds.x_vmax_contour.values,
            ds.y_vmax_contour.values,
            float(ds.x_ell.values),
            float(ds.y_ell.values),
            float(ds.a_ell.values),
            float(ds.b_ell.values),
            float(ds.angle_ell.values),
        )
        for name in EDDY_DIAG_ATTRS:
            if name in ds:
                setattr(eddy, name, float(ds[name].values))
        return eddy

    @classmethod
    def from_pv(cls, block, eff_factor=1.3, npts=50):
        """Reconstruct an eddy from a block of a "plan vecteur" (PV) file

        A PV block contains the maximum velocity contour, the center, the
        ellipse, the maximum velocity and the rotation of the eddy
        (see :mod:`shoot.pv`). The other attributes are deduced from them:

        - the maximum velocity contour is closed and resampled to `npts`
          points with :func:`shoot.core.contours.smooth_contour`. A contour of
          `npts` points written by :meth:`Eddies2D.to_pv` is unchanged;
        - ``vmax_radius`` is the mean distance of the contour to the center,
          ``vmax_length`` the length of the contour, and
          ``ro = vmax / (f vmax_radius)``. They are approximations: at the
          detection, they are computed on the raw contour, around the grid
          point of the center (a few % of difference);
        - the boundary contour is not in a PV file: it is the maximum velocity
          contour scaled by `eff_factor` around the center, and ``eff_radius``
          and ``eff_length`` are computed on it;
        - the ellipse is centered on the eddy center, with the axes
          (``Longueur(km)``, ``Largeur(km)``) and the orientation of the block.
          If one of them is missing, the ellipse is fitted on the contour;
        - the maximum velocity is NaN if missing, and so is the Rossby number;
        - the eddy is not tracked (``track_id = None``) and the grid indices
          ``i`` and ``j`` are unknown (-1).

        The acoustic impact is not in a PV file, only its class ``Tendance``:
        ``acoustic_impact`` is the center of the class (1 -> 0.5, 2 -> 1.5,
        3 -> 2.5, see :func:`impact_to_tendance`), and is not set if the class is
        missing (``-``) or unknown (with a warning).

        Parameters
        ----------
        block : shoot.pv.PVBlock
            Eddy block, as in :attr:`shoot.pv.PV.eddies`.
        eff_factor : float, default 1.3
            Scaling factor of the boundary contour with respect to the maximum
            velocity contour. 1 gives the same contour.
        npts : int, default 50
            Number of points of the contours.

        Returns
        -------
        Eddy

        Raises
        ------
        shoot.pv.PVError
            If the block is not a valid eddy, or if its contour has less than
            three distinct points.
        """
        from .. import pv as spv  # shoot.pv imports shoot, which imports this module
        from .. import shoot_warn

        block.check_eddy()
        if eff_factor <= 0:
            raise ValueError(f"eff_factor must be positive: {eff_factor}")
        lon, lat = block.center

        # Maximum velocity contour
        x, y = block.lon, block.lat
        if x[0] != x[-1] or y[0] != y[-1]:
            x, y = np.append(x, x[0]), np.append(y, y[0])
        if len(np.unique(block.points, axis=0)) < 3:
            raise spv.PVError(f"Less than 3 distinct points in the contour of eddy {block.where}")
        try:
            x_vmax, y_vmax = ccontours.smooth_contour(x, y, npts=npts)
        except ValueError as e:
            raise spv.PVError(f"Cannot resample the contour of eddy {block.where}: {e}") from None
        vmax_radius = _mean_distance(x_vmax, y_vmax, lon, lat)
        vmax_length = ccontours.contour_steps(x_vmax, y_vmax)[2]

        # Boundary contour
        x_eff = lon + eff_factor * (x_vmax - lon)
        y_eff = lat + eff_factor * (y_vmax - lat)
        eff_radius = _mean_distance(x_eff, y_eff, lon, lat)
        eff_length = ccontours.contour_steps(x_eff, y_eff)[2]

        # Ellipse
        axes = [block.get_float(key) for key in ("Longueur(km)", "Largeur(km)", "Orientation/E(deg)")]
        if None in axes:
            fitted = Ellipse.from_coords(x_vmax, y_vmax)
            a, b, angle = fitted.a, fitted.b, fitted.angle
        else:
            a, b, angle = axes[0] / 2, axes[1] / 2, axes[2]
        ellipse = Ellipse.reconstruct(lon, lat, a, b, angle)

        # Rossby number
        vmax = block.get_float("Module_de_vitesse(m/s)")
        vmax = np.nan if vmax is None else vmax
        f = 2 * sdyn.OMEGA * np.sin(np.deg2rad(lat))
        ro = vmax / (f * vmax_radius)

        eddy = cls(
            block.date.astype("M8[ns]"),
            lon,
            lat,
            -1,
            -1,
            ro,
            block.eddy_type,
            None,
            False,
            ellipse.radius,
            ellipse.length,
            eff_radius,
            eff_length,
            vmax_radius,
            vmax_length,
            vmax,
            x_eff,
            y_eff,
            x_vmax,
            y_vmax,
            lon,
            lat,
            a,
            b,
            angle,
        )

        # Acoustic impact from its class
        try:
            impact = tendance_to_impact(block.get("Tendance"))
        except ValueError:
            shoot_warn(
                f"Unknown Tendance {block.get('Tendance')!r} in eddy {block.where}, expected "
                f"{', '.join(map(str, PV_TENDANCE_IMPACT))}: no acoustic impact",
                stacklevel=3,
            )
            impact = None
        if impact is not None:
            eddy.acoustic_impact = impact
        return eddy

    def contains_points(self, lons, lats):
        points = np.array([lons, lats]).T
        return snum.points_in_polygon(
            points,
            np.array([self.x_eff, self.y_eff]).T,
        )

    @functools.cached_property
    def color(self):
        return COLORS.get(self.eddy_type, COLORS["undefined"])

    def plot(self, ax=None, lw=1, color=None, **kwargs):
        """Quickly plot the eddy"""
        if ax is None:
            ax = plt.gca()
        if color is None:
            color = self.color
        kw = dict(color=color, **kwargs)
        out = {"center": ax.scatter(self.lon, self.lat, **kw)}
        out["boundary"] = ax.plot(self.x_eff, self.y_eff, lw=lw, **kw)
        out["ellipse"] = self.ellipse.plot(ax=ax, lw=lw / 2, **kw)
        out["velmax"] = ax.plot(self.x_vmax, self.y_vmax, "--", lw=lw, **kw)
        return out

    def plot_previ(self, ax=None, lw=1, color=None, **kwargs):
        """Quickly plot the eddy"""
        if ax is None:
            ax = plt.gca()
        if color is None:
            color = self.color
        kw = dict(color=color, **kwargs)
        out = {"center": ax.scatter(self.lon, self.lat, **kw)}
        out["ellipse"] = self.ellipse.plot(ax=ax, lw=lw / 2, **kw)
        out["velmax"] = ax.plot(self.x_vmax, self.y_vmax, "--", lw=lw, **kw)
        return out

    def lignes(self, nb_eddy, date):
        tendance = impact_to_tendance(getattr(self, "acoustic_impact", None))
        "provide the expected lignes for plan vecteur format"
        lignes_tmp = [
            f"{'Nom':<38}{f'A{nb_eddy:02d}':<3}\n",
            f"{'Reference':<38}{nb_eddy:<3.0f}\n",
            f"{'Commentaire':<38}{'-':<3}\n",
            f"{'Indice_de_fiabilite':<38}{'-':<3}\n",
            f"{'Antecedents':<38}{'-':<3}\n",
            f"{'Gisements':<38}{'toto.gisement':<3}\n",
            f"{'Origines':<38}{'MODELsea_surface_elevation':<26}\n",
            f"{'Date':<38}{str(date).replace('T', '/')[:16]:<3}\n",
            f"{'Suivi':<38}{f'/A{nb_eddy:.0f}/-':<3}\n",
            "Liste_Points(lon/lat)\n",
        ]
        list_points = [f"{lon:.4f}/{lat:.4f}\n" for lon, lat in zip(self.x_vmax, self.y_vmax)]
        lignes_tmp += list_points
        lignes_tmp += [
            f"{'Surface(km2)':<38}{np.pi * self.ellipse.a * self.ellipse.b:<3.0f}\n",
            f"{'Longueur(km)':<38}{2 * self.ellipse.a:<3.1f}\n",  # ellipse demi grand axe
            f"{'Largeur(km)':<38}{2 * self.ellipse.b:<3.1f}\n",  # ellipse demi petit axe
            # f"{'Tendance':<38}{'-':<3}\n",
            f"{'Tendance':<38}{tendance:<3}\n",
            f"{'Module_de_vitesse(m/s)':<38}{self.vmax:<3.3f}\n",
            f"{'Orientation/E(deg)':<38}{self.ellipse.angle:<3.1f}\n",
            f"{'Centre(lon/lat)':<38}{f'{self.lon:.4f}/{self.lat:.4f}':<3}\n"
            f"{'Sens_de_rotation':<38}{self.eddy_type.capitalize()[:-1] + 'ique':<3}\n",
            f"{'Valeur_pointee_interieure(lon/lat)':<38}{'-':<3}\n",
            f"{'Valeur_pointee_exterieure(lon/lat)':<38}{'-':<3}\n",
            f"{'Profil_hydro_interieur(lon/lat)':<38}{'-':<3}\n",
            f"{'Profil_hydro_exterieur(lon/lat)':<38}{'-':<3}\n",
            "\n",
            "\n",
        ]
        return lignes_tmp


class Eddies2D:
    """Collection of detected eddies at a single time step

    Provides the main entry point for eddy detection via :meth:`detect_eddies`
    and serialization to NetCDF via :meth:`to_netcdf`.

    Parameters
    ----------
    time : numpy.datetime64 or None
        Time of the detection.
    eddies : list
        List of :class:`GriddedEddy2D` or :class:`Eddy` objects.
    window_center : float
        Window size (km) used for center detection.
    window_fit : float
        Window size (km) used for contour fitting.
    min_radius : float
        Minimum eddy radius (km).
    attrs : dict, optional
        Additional global attributes of :attr:`ds`, such as the origin of
        eddies read from a PV file (:meth:`from_pv`).

    Detection parameters may be None when unknown, as for eddies read from a
    PV file: they are then not written to :attr:`ds`.
    """

    def __init__(self, time, eddies, window_center, window_fit, min_radius, attrs=None):
        self.time = time
        self.eddies = eddies  # list of 2DRawEddies or Eddy object
        self.window_center = window_center
        self.window_fit = window_fit
        self.min_radius = min_radius
        self.attrs = {} if attrs is None else dict(attrs)

    @classmethod
    def reconstruct(cls, ds):
        window_center = _read_km(ds, "window_center")
        window_fit = _read_km(ds, "window_fit")
        min_radius = _read_km(ds, "min_radius")
        attrs = {name: ds.attrs[name] for name in PV_ATTRS if name in ds.attrs}
        eddies = []
        track = hasattr(ds, "track_type")  # if ds.eddy_type.dims[0] == "obs" else True
        for i in range(len(ds.obs)):
            eddies.append(Eddy.reconstruct(ds.isel(obs=i), track))
            if i == 0:
                time = ds.isel(obs=i).time.values
        return cls(time, eddies, window_center, window_fit, min_radius, attrs=attrs)

    @classmethod
    def from_pv(cls, path, window_center=None, window_fit=None, min_radius=None, eff_factor=1.3, npts=50):
        """Reconstruct eddies from a "plan vecteur" (PV) file

        Each eddy block of the file gives an :class:`Eddy`, built by
        :meth:`Eddy.from_pv`: see it for what is read from the file and what is
        deduced or approximated. Front blocks and other blocks are ignored.

        Parameters
        ----------
        path : str
            Path of the PV file.
        window_center, window_fit, min_radius : float, optional
            Detection parameters (km), not in a PV file. When None, they are
            not written to :attr:`ds`.
        eff_factor : float, default 1.3
            Scaling factor of the boundary contour with respect to the maximum
            velocity contour.
        npts : int, default 50
            Number of points of the contours.

        Returns
        -------
        Eddies2D
            Its time is the date of the eddies. A file without eddy gives no
            eddy, at the date of the fronts if they have a single one,
            otherwise at an unknown date (None).

        Raises
        ------
        shoot.pv.PVError
            If an eddy block is not valid, or if the eddies are not all at
            the same date.

        Examples
        --------
        .. code-block:: python

            from shoot.eddies.eddies2d import Eddies2D

            eddies = Eddies2D.from_pv("structures.pv")
            ds = eddies.ds
        """
        from .. import pv as spv  # shoot.pv imports shoot, which imports this module

        pv = spv.read_pv(path)
        dates = pv.dates
        if pv.eddies and len(dates) > 1:
            raise spv.PVError(
                f"The eddies of PV file {str(path)!r} are not all at the same date: "
                + ", ".join(str(date) for date in dates)
            )
        time = dates[0].astype("M8[ns]") if len(dates) == 1 else None
        eddies = [Eddy.from_pv(block, eff_factor=eff_factor, npts=npts) for block in pv.eddies]
        attrs = {
            "source": "plan vecteur",
            "pv_file": os.path.basename(str(path)),
            "eff_factor": float(eff_factor),
            "eff_contour": f"maximum velocity contour scaled by {eff_factor:g} around the center",
        }
        return cls(time, eddies, window_center, window_fit, min_radius, attrs=attrs)

    def test_eddy(eddy, min_radius):
        if eddy.is_eddy(min_radius):
            return eddy

    @classmethod
    def detect_eddies(
        cls,
        u,
        v,
        window_center,
        window_fit=None,
        ssh=None,
        dx=None,
        dy=None,
        min_radius=None,
        paral=None,
        nb_procs=None,
        ellipse_error=0.1,
        verbose=True,
        pool=None,
        **kwargs,
    ):
        """Detect all eddies in a velocity field

        Parameters
        ----------
        u : xarray.DataArray
            Zonal velocity component (2D).
        v : xarray.DataArray
            Meridional velocity component (2D).
        window_center : float
            Window size (km) for LNAM computation and center detection.
        window_fit : float, optional
            Window size (km) for SSH contour fitting. Default: 1.5 * window_center.
        ssh : xarray.DataArray, optional
            Sea surface height. If None, estimated from streamfunction.
        dx : xarray.DataArray, optional
            Grid resolution along X in meters.
        dy : xarray.DataArray, optional
            Grid resolution along Y in meters.
        min_radius : float, optional
            Minimum eddy radius (km) to retain.
        paral : bool, optional
            Process the center candidates in parallel.
            When None, the first :data:`PARAL_SAMPLE_SIZE` candidates are
            processed sequentially to estimate the sequential time of all of them,
            and the others are processed in parallel if this time is greater than
            :data:`PARAL_MIN_SECONDS`, only with the "fork" multiprocessing start
            method. Results do not depend on this choice.
        nb_procs : int, optional
            Number of parallel processes. Defaults to the available cores.
        ellipse_error : float, default 0.01
            Maximum allowed ellipse fit error.
        pool : multiprocessing.pool.Pool, optional
            Pool of workers to use, typically from :func:`shoot.paral.create_pool`
            with ``warmup=shoot.core.eddies.warmup``,
            which switches on parallel processing.
            By default, a pool is created for the detection when needed.

        Returns
        -------
        Eddies2D
            Collection of detected eddies.

        Example
        -------
        >>> from shoot.eddies.eddies2d import Eddies2D
        >>> eddies = Eddies2D.detect_eddies(
        ...     ds.u, ds.v, window_center=50,
        ...     window_fit=120, min_radius=10,
        ... )  # doctest: +SKIP
        """
        if window_fit is None:
            window_fit = 1.5 * window_center

        if dx is None or dy is None:
            dxdy = sgrid.get_dx_dy(u)
            if dx is None:
                dx = dxdy[0]
            if dy is None:
                dy = dxdy[1]
        dxm = np.nanmean(dx)
        dym = np.nanmean(dy)

        lat = smeta.get_lat(u)
        lon = smeta.get_lon(u)
        lat2d, lon2d = xr.broadcast(lat, lon)

        # find eddy centers
        centers = find_eddy_centers(u, v, window_center, dx=dxm, dy=dym, paral=False)

        # Fit window
        wx, wy = sgrid.get_wx_wy(
            window_fit, dxm, dym
        )  # window on which we look for streamlines closed contours
        wx2 = wx // 2
        wy2 = wy // 2
        xdim = smeta.get_xdim(u)
        ydim = smeta.get_ydim(u)

        if not isinstance(xdim, str):
            xdim = xdim[0]
            ydim = ydim[0]

        nx = u.sizes[xdim]
        ny = u.sizes[ydim]
        lon2d = lon2d.transpose(ydim, xdim).values
        lat2d = lat2d.transpose(ydim, xdim).values

        def def_eddy(ic, wx2c, wy2c):
            # Local selection
            i = int(centers.gi[ic])
            j = int(centers.gj[ic])
            imin = max(i - wx2c, 0)
            imax = min(i + wx2c + 1, nx)
            jmin = max(j - wy2c, 0)
            jmax = min(j + wy2c + 1, ny)
            isel = {xdim: slice(imin, imax), ydim: slice(jmin, jmax)}
            ul = u[isel]
            vl = v[isel]
            sshl = ssh[isel] if ssh is not None else None
            if isinstance(dx, xr.DataArray):
                dxl = dx[isel]
                dyl = dy[isel]
            else:
                dxl, dyl = dx, dy

            # Init eddy
            eddy = GriddedEddy2D(
                i - imin,
                j - jmin,
                ul,
                vl,
                ssh=sshl,
                dx=dxl,
                dy=dyl,
                max_ellipse_error=ellipse_error,
                lon2d=lon2d[jmin:jmax, imin:imax],
                lat2d=lat2d[jmin:jmax, imin:imax],
                **kwargs,
            )
            eddy.attrs.update(
                lnam=float(centers.lnam[ic]),
                coriolis=float(centers.coriolis[ic]),
                window_center=window_center,
                window_fit=window_fit,
            )
            return eddy

        eddies = []
        wx2c = wx2
        wy2c = wy2

        # Parallel or sequential processing of the centers
        if pool is not None:
            paral = True
        elif paral is None and not (sparal.can_auto_paral() and sparal.get_nb_procs(nb_procs) > 1):
            paral = False
        if verbose and paral is not None:
            mode = "in parallel" if paral else "sequentially"
            logger.info("Processing %i center candidates %s", centers.lon.shape[0], mode)

        with contextlib.ExitStack() as stack:
            while (centers.lon.shape[0] > 0) and (wx2c < 2 * wx2):
                eddies_tmp = []
                for ic in range(centers.lon.shape[0]):
                    eddies_tmp.append(def_eddy(ic, wx2c, wy2c))

                # Automatic choice from the sequential processing of a sample
                sample = []
                if paral is None:
                    ceddies.warmup()  # to exclude compilation from the estimate
                    nsample = min(PARAL_SAMPLE_SIZE, len(eddies_tmp))
                    t0 = perf_counter()
                    sample = [Eddies2D.test_eddy(eddy, min_radius) for eddy in eddies_tmp[:nsample]]
                    estimate = (perf_counter() - t0) / max(nsample, 1) * len(eddies_tmp)
                    paral = estimate > PARAL_MIN_SECONDS
                    eddies_tmp = eddies_tmp[nsample:]
                    if verbose:
                        logger.info(
                            "Processing %i center candidates %s (estimated sequential time: %.1f s)",
                            nsample + len(eddies_tmp),
                            "in parallel" if paral else "sequentially",
                            estimate,
                        )

                if paral and eddies_tmp:
                    if pool is None:
                        pool = stack.enter_context(sparal.create_pool(nb_procs, warmup=ceddies.warmup))
                    eddies_tmp = pool.starmap(Eddies2D.test_eddy, zip(eddies_tmp, repeat(min_radius)))
                else:
                    eddies_tmp = [Eddies2D.test_eddy(eddy, min_radius) for eddy in eddies_tmp]
                eddies_tmp = sample + eddies_tmp

                ind_good = []
                for i, eddy in enumerate(eddies_tmp):
                    if eddy is not None:
                        if wx2c + int(wx2c / 2) >= 2 * wx2:  # no more chance to be conserved
                            eddies.append(eddy)
                        else:
                            if (
                                len(eddy.vmax_contour.line) == len(eddy.boundary_contour.line)
                                and (eddy.vmax_contour.line == eddy.boundary_contour.line).all()
                            ):
                                ind_good.append(i)
                            else:
                                eddies.append(eddy)

                centers = centers.isel(neddies=ind_good)
                del eddies_tmp
                gc.collect()
                wx2c += int(wx2c / 2)
                wy2c += int(wy2c / 2)

        ## Checking inclusion step
        ## This step can be modified to account for eddy-eddy interaction
        keep = ceddies.filter_intersecting(
            [eddy._vmax_polygon for eddy in eddies], [eddy.vmax_contour.mean_velocity for eddy in eddies]
        )
        eddies = [eddy for eddy, kept in zip(eddies, keep) if kept]
        time = smeta.get_time(u, errors="ignore")
        return cls(
            time.values if time is not None else None,
            eddies,
            window_center,
            window_fit,
            min_radius,
        )

    def transfer_eddy_attr(self, other_eddy, attr_name):
        if len(self.eddies) == 0:
            raise AssertionError("obj does not contains any Gridededdies")
        if not hasattr(self.eddies[0], attr_name):
            raise AttributeError(f"{attr_name} does not exists in parent")
        if not hasattr(self.eddies[0], 'id'):
            raise AttributeError(f"{id} does not exists in parent")
        if not hasattr(other_eddy.eddies[0], 'id'):
            raise AttributeError(f"{id} does not exists in child")
        ids = [self.eddies[i].id for i in range(len(self.eddies))]
        for eddy in other_eddy.eddies:
            if eddy.id in ids:
                i = ids.index(eddy.id)
                setattr(eddy, attr_name, getattr(self.eddies[i], attr_name))
            else:
                setattr(eddy, attr_name, None)

    @property
    def ds(self):
        # Check whether we have GriddedEddy2D or Eddy object
        has_contours = hasattr(self.eddies[0], "boundary_contour")

        # Common fields that don't depend on eddy type
        common_data = {
            "i_cen": (("obs"), [e.i for e in self.eddies]),
            "j_cen": (("obs"), [e.j for e in self.eddies]),
            "x_cen": (("obs"), [e.lon for e in self.eddies]),
            "y_cen": (("obs"), [e.lat for e in self.eddies]),
            "track_id": (("obs"), [e.track_id for e in self.eddies]),
            "is_parent": (("obs"), [e.is_parent for e in self.eddies]),
            "eddy_type": (("obs"), [e.eddy_type for e in self.eddies]),
            "ro": (("obs"), [e.ro for e in self.eddies]),
            "radius": (("obs"), [e.radius for e in self.eddies]),
            "length": (("obs"), [e.length for e in self.eddies]),
            "x_ell": (("obs"), [e.ellipse.lon for e in self.eddies]),
            "y_ell": (("obs"), [e.ellipse.lat for e in self.eddies]),
            "a_ell": (("obs"), [e.ellipse.a for e in self.eddies]),
            "b_ell": (("obs"), [e.ellipse.b for e in self.eddies]),
            "angle_ell": (("obs"), [e.ellipse.angle for e in self.eddies]),
        }

        # Fields that depend on eddy type
        if has_contours:
            type_specific_data = {
                "eff_radius": (("obs"), [e.boundary_contour.radius for e in self.eddies]),
                "eff_length": (("obs"), [e.boundary_contour.length for e in self.eddies]),
                "vmax_radius": (("obs"), [e.vmax_contour.radius for e in self.eddies]),
                "vmax_length": (("obs"), [e.vmax_contour.length for e in self.eddies]),
                "vmax": (("obs"), [e.vmax_contour.mean_velocity for e in self.eddies]),
                "x_eff_contour": (("obs", "nb_sample"), [e.boundary_contour.lon_int for e in self.eddies]),
                "y_eff_contour": (("obs", "nb_sample"), [e.boundary_contour.lat_int for e in self.eddies]),
                "x_vmax_contour": (("obs", "nb_sample"), [e.vmax_contour.lon_int for e in self.eddies]),
                "y_vmax_contour": (("obs", "nb_sample"), [e.vmax_contour.lat_int for e in self.eddies]),
            }
        else:
            type_specific_data = {
                "eff_radius": (("obs"), [e.eff_radius for e in self.eddies]),
                "eff_length": (("obs"), [e.eff_length for e in self.eddies]),
                "vmax_radius": (("obs"), [e.vmax_radius for e in self.eddies]),
                "vmax_length": (("obs"), [e.vmax_length for e in self.eddies]),
                "vmax": (("obs"), [e.vmax for e in self.eddies]),
                "x_eff_contour": (("obs", "nb_sample"), [e.x_eff for e in self.eddies]),
                "y_eff_contour": (("obs", "nb_sample"), [e.y_eff for e in self.eddies]),
                "x_vmax_contour": (("obs", "nb_sample"), [e.x_vmax for e in self.eddies]),
                "y_vmax_contour": (("obs", "nb_sample"), [e.y_vmax for e in self.eddies]),
            }

        ds = xr.Dataset(
            {**common_data, **type_specific_data},
            coords={"time": (("obs"), np.repeat(self.time, len(self.eddies)))},
            attrs={
                **{
                    name: f"{value} km"
                    for name, value in [
                        ("window_center", self.window_center),
                        ("window_fit", self.window_fit),
                        ("min_radius", self.min_radius),
                    ]
                    if value is not None
                },
                "project": "SHOOT",
                "institution": "SHOM",
                "contact": "jean.baptiste.roustan@shom.fr",
                **self.attrs,
            },
        )
        for name, attrs in EDDY_VAR_ATTRS.items():
            ds[name].attrs.update(attrs)
        for name, attrs in EDDY_DIAG_ATTRS.items():
            if all(hasattr(e, name) for e in self.eddies):
                ds[name] = ("obs", np.array([float(getattr(e, name)) for e in self.eddies]), attrs)

        if hasattr(self.eddies[0], "track_id"):  # tracking case
            ds = ds.assign(p_id=(("obs",), [e.track_id for e in self.eddies]))

        return ds

    def to_pv(self, path_pv, name_pv="TOTO"):
        "Save to plan vecteur format"
        lignes = [
            f"{'NomPV':<12}{name_pv:<3}\n",
            f"{'TypePV':<12}{'PVT':<3}\n",
            f"{'Nb_Tourb':<12}{len(self.eddies):>4}\n",
            f"{'Nb_Front':<12}{0:>4}\n",
            f"{'Nb_ZE':<12}{0:>4}\n",
            "\n",
            "\n",
        ]

        with open(path_pv, "w", encoding="utf-8") as f:
            f.writelines(lignes)
            for nb, eddy in enumerate(self.eddies):
                f.writelines(eddy.lignes(nb, self.time))
        logger.info("Saved to plan vecteur format: %s", path_pv)

    def to_netcdf(self, path_nc):
        "Save to NetCDF format"
        self.ds.to_netcdf(path_nc)


class EvolEddies2D:
    """Time series of :class:`Eddies2D` detections

    Stores detected eddies across multiple time steps for subsequent
    tracking with :func:`~shoot.eddies.track.track_eddies`.

    Parameters
    ----------
    eddies : list of Eddies2D
        Eddies detected at each time step.
    """

    def __init__(self, eddies):
        self.eddies = eddies  # list of Eddies object
        if len(eddies) > 1:
            self.dt = np.mean(
                [
                    (eddies[i].time - eddies[i - 1].time) / np.timedelta64(1, "s")
                    for i in range(1, len(eddies))
                ]
            )
        else:
            self.dt = None

    def clean_track(self):
        for eddy in self.eddies:
            for e in eddy.eddies:
                e.track_id = None
                e.is_parent = False

    @classmethod
    def merge_ds(cls, dss):
        """Merge multiple detection datasets into one

        Takes a list of xarray datasets and merges them.
        Track IDs are reset when merging is performed.

        Parameters
        ----------
        dss : list of xarray.Dataset
            Datasets to merge.

        Returns
        -------
        EvolEddies2D or None
            Merged detections, or None if no datasets provided.
        """
        try:
            logger.info("Merging %i datasets", len(dss))
        except TypeError:
            logger.warning("No datasets to merge")
            return
        eddies = []
        for ds in dss:
            eddies_tmp = EvolEddies2D.reconstruct(ds)
            # refresh track_id
            eddies_tmp.clean_track()
            eddies += eddies_tmp.eddies
        return cls(eddies)

    @classmethod
    def from_pv(cls, paths, window_center=None, window_fit=None, min_radius=None, eff_factor=1.3, npts=50):
        """Reconstruct a time series of eddies from "plan vecteur" (PV) files

        Each file gives an :class:`Eddies2D` with :meth:`Eddies2D.from_pv`, and
        they are sorted by date, for instance to track them with
        :func:`~shoot.eddies.track.track_eddies`.

        Parameters
        ----------
        paths : list of str
            Paths of the PV files, one per date, in any order.
        window_center, window_fit, min_radius, eff_factor, npts
            See :meth:`Eddies2D.from_pv`.

        Returns
        -------
        EvolEddies2D

        Raises
        ------
        shoot.pv.PVError
            If a file is not valid, has no date (no eddy nor front), or if two
            files are at the same date.

        Examples
        --------
        .. code-block:: python

            from glob import glob

            from shoot.eddies.eddies2d import EvolEddies2D
            from shoot.eddies.track import track_eddies

            evol = EvolEddies2D.from_pv(glob("pv/*.pv"))
            tracks = track_eddies(evol, nbackward=10)
        """
        from .. import pv as spv  # shoot.pv imports shoot, which imports this module

        eddies = [
            Eddies2D.from_pv(
                path,
                window_center=window_center,
                window_fit=window_fit,
                min_radius=min_radius,
                eff_factor=eff_factor,
                npts=npts,
            )
            for path in paths
        ]
        for path, eddies2d in zip(paths, eddies):
            if eddies2d.time is None:
                raise spv.PVError(f"PV file {str(path)!r} has no date: no eddy nor front with a single date")
        times = [eddies2d.time for eddies2d in eddies]
        if len(set(times)) < len(times):
            same = sorted(str(path) for path, time in zip(paths, times) if times.count(time) > 1)
            raise spv.PVError("PV files at the same date: " + ", ".join(same))
        return cls(sorted(eddies, key=lambda eddies2d: eddies2d.time))

    @classmethod
    def reconstruct(cls, ds):
        "reconstructs an EvolEddies object from an xarray dataset"
        time = smeta.get_time(ds)
        eddies = []
        for t in np.unique(time):
            eddies.append(Eddies2D.reconstruct(ds.where(time == t, drop=True)))
        return cls(eddies)

    @classmethod
    def detect_eddies(
        cls,
        ds,
        window_center,
        window_fit,
        min_radius,
        u=None,
        v=None,
        ssh=None,
        paral=None,
        nb_procs=None,
        ellipse_error=0.1,
    ):
        """Detect eddies across all time steps of a dataset

        Parameters
        ----------
        ds : xarray.Dataset
            Dataset with velocity and optional SSH fields with a time dimension.
        window_center : float
            Window size (km) for center detection.
        window_fit : float
            Window size (km) for contour fitting.
        min_radius : float
            Minimum eddy radius (km) to retain.
        u : str, optional
            Name of zonal velocity variable. Auto-detected if None.
        v : str, optional
            Name of meridional velocity variable. Auto-detected if None.
        ssh : str, optional
            Name of SSH variable. Auto-detected if None.
        paral : bool, optional
            Process the time steps in parallel, each of them being processed
            sequentially. With a single time step, the centers are processed in
            parallel as with :meth:`Eddies2D.detect_eddies`.
            When None, it is switched on when there are at least
            :data:`PARAL_MIN_TIMES` time steps, and only with the "fork"
            multiprocessing start method.
        nb_procs : int, optional
            Number of parallel processes. Defaults to the available cores.

        Returns
        -------
        EvolEddies2D
            Detected eddies at all time steps.
        """
        # Names
        time = smeta.get_time(ds)
        if u is None:
            u = smeta.get_u(ds).name
        if v is None:
            v = smeta.get_v(ds).name
        if not ssh:
            ssh = smeta.get_ssh(ds).name
        ntimes = len(time)
        kwargs = dict(
            window_center=window_center,
            window_fit=window_fit,
            min_radius=min_radius,
            ellipse_error=ellipse_error,
        )

        def get_step(i):
            """Loaded fields at time step i"""
            dss = ds.isel({time.name: i})
            # check if ssh field is not full of nan
            if not ssh or (dss[ssh].isnull().mean().item() > 0.9):
                logger.info("SSH field unavailable or mostly NaN, proceeding without SSH")
                ssh_ = None
            else:
                ssh_ = dss[ssh].load()
            return dss[u].load(), dss[v].load(), ssh_

        # Parallel over time steps
        paral_times = paral
        if paral_times is None:
            paral_times = (
                sparal.can_auto_paral() and sparal.get_nb_procs(nb_procs) > 1 and ntimes >= PARAL_MIN_TIMES
            )
        if paral_times and ntimes > 1:
            nprocs = min(sparal.get_nb_procs(nb_procs), ntimes)
            logger.info("Processing %i time steps in parallel with %i processes", ntimes, nprocs)
            tasks = ((*get_step(i), kwargs) for i in range(ntimes))
            with sparal.create_pool(nprocs, warmup=ceddies.warmup) as pool:
                eddies = list(pool.imap(_detect_eddies_step, tasks))
            return cls(eddies)

        # Sequential time loop
        eddies = []
        verbose = True
        for i in range(ntimes):
            process = psutil.Process(os.getpid())
            logger.debug("Used memory: %.2f MB", process.memory_info().rss / 1024**2)
            u_, v_, ssh_ = get_step(i)
            eddies_ = Eddies2D.detect_eddies(
                u_, v_, ssh=ssh_, paral=paral, nb_procs=nb_procs, verbose=verbose, **kwargs
            )
            eddies.append(eddies_)
            verbose = False
        return cls(eddies)

    def add(self, eddies):
        """update base on the new Eddies object"""
        self.eddies.append(eddies)

    @property
    def ds(self):
        dss = [eddies.ds for eddies in self.eddies if len(eddies.eddies)]
        if not dss:
            return
        # attributes that differ, such as the PV file name, are dropped
        return xr.concat(dss, dim="obs", combine_attrs="drop_conflicts")

    @property
    def ds_track(self):
        ds = None
        for eddies in self.eddies:  # warning info eddies have been detected it crashes
            if len(eddies.eddies) == 0:
                continue
            if ds is None:
                ds = eddies.ds_track
            else:
                ds = xr.concat([ds, eddies.ds_track], dim="obs")
        return ds

    def to_netcdf(self, path_nc):
        "Save to NetCDF format"
        self.ds.to_netcdf(path_nc)
