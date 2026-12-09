"""
Acoustic impact of eddies from SOFAR features

This module compares acoustic features computed by the SOFAR algorithm
inside and outside each eddy, and sums their relative differences into a
single acoustic impact.

The SOFAR features are read from a dataset on a horizontal grid,
without time dimension, with the following variables:

.. list-table::
    :header-rows: 1

    * - Variable
      - Attributes of :class:`SOFAREddy`
      - Used in the impact
    * - ``z_sld``
      - ``ecs_*``
      - yes
    * - ``z_min_ops``
      - ``iminops_*``
      - yes
    * - ``z_max_ops``
      - ``imaxops_*``
      - yes
    * - ``z_min_global``
      - ``iminc_*``
      - no
    * - ``z_max_global``
      - ``mcp_*``
      - no

The points inside and outside an eddy are selected by
:class:`shoot.hydrology.Field2D`:

- inside: grid points within the maximum velocity contour of the eddy;
- outside: grid points around the eddy that are outside the boundary
  contours of all the eddies. The search box is enlarged until such points
  are found.

The main entry point is :func:`acoustic_points_sofar`, which is called by
the :ref:`shoot eddies diags <cli_shoot_eddies_diags>` command with
``--acoustic-sofar``. Its result is written to netcdf as the
``acoustic_impact`` variable of the eddies.

Example
-------
.. code-block:: python

    import xarray as xr
    from shoot.eddies.eddies2d import Eddies2D
    from shoot.sofar import acoustic_points_sofar

    eddies = Eddies2D.reconstruct(xr.open_dataset("eddies.nc"))
    sofar = xr.open_dataset("sofar.nc")
    acoustic_points_sofar(eddies, sofar)
    impacts = [eddy.acoustic_impact for eddy in eddies.eddies]
"""

import functools

import numpy as np

from . import grid as sgrid
from .hydrology import Field2D, has_acoustic_impact

#: SOFAR variables read by :class:`SOFAREddy`
SOFAR_VARIABLES = ["z_sld", "z_min_global", "z_max_global", "z_min_ops", "z_max_ops"]


class SOFAREddy:
    """Acoustic features of the SOFAR algorithm inside and outside an eddy

    The values at the points inside and outside the eddy are given by the
    ``*_insides`` and ``*_outsides`` attributes. Their means are given by the
    ``*_inside`` and ``*_outside`` attributes, and are NaN when half
    of the points or more are NaN.
    All attributes are computed on first access and cached.

    Parameters
    ----------
    field2d : shoot.hydrology.Field2D
        Selection of the points inside and outside the eddy, on the grid of a
        dataset that contains the :data:`SOFAR_VARIABLES`.

    Attributes
    ----------
    ecs_inside, ecs_outside : float
        Mean of ``z_sld`` inside and outside the eddy.
    iminops_inside, iminops_outside : float
        Mean of ``z_min_ops`` inside and outside the eddy.
    imaxops_inside, imaxops_outside : float
        Mean of ``z_max_ops`` inside and outside the eddy.
    iminc_inside, iminc_outside : float
        Mean of ``z_min_global`` inside and outside the eddy.
        Not used in the acoustic impact.
    mcp_inside, mcp_outside : float
        Mean of ``z_max_global`` inside and outside the eddy.
        Not used in the acoustic impact.
    acoustic_impact : float
        Sum of the relative differences between inside and outside
        for ``z_sld``, ``z_min_ops`` and ``z_max_ops``.

    See Also
    --------
    acoustic_points_sofar
    shoot.hydrology.Field2D

    Example
    -------
    .. code-block:: python

        from shoot.hydrology import Field2D
        from shoot.sofar import SOFAREddy

        acous = SOFAREddy(Field2D(eddy, eddies, sofar))
        print(acous.ecs_inside, acous.ecs_outside, acous.acoustic_impact)
    """

    def __init__(self, field2d):
        self.field2d = field2d

    @functools.cached_property
    def ecs_insides(self):
        """Values of ``z_sld`` at the points inside the eddy"""
        return self.field2d.ds_inside.z_sld

    @functools.cached_property
    def iminc_insides(self):
        """Values of ``z_min_global`` at the points inside the eddy"""
        return self.field2d.ds_inside.z_min_global

    @functools.cached_property
    def iminops_insides(self):
        """Values of ``z_min_ops`` at the points inside the eddy"""
        return self.field2d.ds_inside.z_min_ops

    @functools.cached_property
    def imaxops_insides(self):
        """Values of ``z_max_ops`` at the points inside the eddy"""
        return self.field2d.ds_inside.z_max_ops

    @functools.cached_property
    def mcp_insides(self):
        """Values of ``z_max_global`` at the points inside the eddy"""
        return self.field2d.ds_inside.z_max_global

    @functools.cached_property
    def ecs_outsides(self):
        """Values of ``z_sld`` at the points outside the eddy"""
        return self.field2d.ds_outside.z_sld

    @functools.cached_property
    def iminc_outsides(self):
        """Values of ``z_min_global`` at the points outside the eddy"""
        return self.field2d.ds_outside.z_min_global

    @functools.cached_property
    def iminops_outsides(self):
        """Values of ``z_min_ops`` at the points outside the eddy"""
        return self.field2d.ds_outside.z_min_ops

    @functools.cached_property
    def imaxops_outsides(self):
        """Values of ``z_max_ops`` at the points outside the eddy"""
        return self.field2d.ds_outside.z_max_ops

    @functools.cached_property
    def mcp_outsides(self):
        """Values of ``z_max_global`` at the points outside the eddy"""
        return self.field2d.ds_outside.z_max_global

    @functools.cached_property
    def ecs_inside(self):
        """Mean of ``z_sld`` inside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.ecs_insides.mean()
            if np.sum(np.isnan(self.ecs_insides)) < 0.5 * len(self.ecs_insides)
            else np.nan
        )

    @functools.cached_property
    def iminc_inside(self):
        """Mean of ``z_min_global`` inside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.iminc_insides.mean()
            if np.sum(np.isnan(self.iminc_insides)) < 0.5 * len(self.iminc_insides)
            else np.nan
        )

    @functools.cached_property
    def iminops_inside(self):
        """Mean of ``z_min_ops`` inside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.iminops_insides.mean()
            if np.sum(np.isnan(self.iminops_insides)) < 0.5 * len(self.iminops_insides)
            else np.nan
        )

    @functools.cached_property
    def imaxops_inside(self):
        """Mean of ``z_max_ops`` inside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.imaxops_insides.mean()
            if np.sum(np.isnan(self.imaxops_insides)) < 0.5 * len(self.imaxops_insides)
            else np.nan
        )

    @functools.cached_property
    def mcp_inside(self):
        """Mean of ``z_max_global`` inside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.mcp_insides.mean()
            if np.sum(np.isnan(self.mcp_insides)) < 0.5 * len(self.mcp_insides)
            else np.nan
        )

    @functools.cached_property
    def ecs_outside(self):
        """Mean of ``z_sld`` outside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.ecs_outsides.mean()
            if np.sum(np.isnan(self.ecs_outsides)) < 0.5 * len(self.ecs_outsides)
            else np.nan
        )

    @functools.cached_property
    def iminc_outside(self):
        """Mean of ``z_min_global`` outside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.iminc_outsides.mean()
            if np.sum(np.isnan(self.iminc_outsides)) < 0.5 * len(self.iminc_outsides)
            else np.nan
        )

    @functools.cached_property
    def iminops_outside(self):
        """Mean of ``z_min_ops`` outside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.iminops_outsides.mean()
            if np.sum(np.isnan(self.iminops_outsides)) < 0.5 * len(self.iminops_outsides)
            else np.nan
        )

    @functools.cached_property
    def imaxops_outside(self):
        """Mean of ``z_max_ops`` outside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.imaxops_outsides.mean()
            if np.sum(np.isnan(self.imaxops_outsides)) < 0.5 * len(self.imaxops_outsides)
            else np.nan
        )

    @functools.cached_property
    def mcp_outside(self):
        """Mean of ``z_max_global`` outside the eddy, NaN if half of the values or more are NaN"""
        return (
            self.mcp_outsides.mean()
            if np.sum(np.isnan(self.mcp_outsides)) < 0.5 * len(self.mcp_outsides)
            else np.nan
        )

    @staticmethod
    def _distance(e1, e2):
        """Relative difference between two values

        Returns 0 if both values are NaN or both are zero,
        1 if only one is NaN (the feature appears or disappears),
        and ``|e1 - e2| / |(e1 + e2) / 2|`` otherwise.
        """
        if np.isnan(e1) and np.isnan(e2):  # point doesn exists at all
            return 0
        elif np.isnan(e1) or np.isnan(e2):  # creation/destruction point
            return 1
        elif e1 == 0 and e2 == 0:
            return 0
        else:
            return np.abs(e1 - e2) / np.abs(0.5 * (e1 + e2))

    @functools.cached_property
    def acoustic_impact(self):
        r"""Acoustic impact of the eddy

        Sum of the relative differences :math:`d` between the means inside
        and outside the eddy of three features:

        .. math::

            I = d(\mathrm{ecs}) + d(\mathrm{iminops}) + d(\mathrm{imaxops})

        with, for a feature of means :math:`e_{in}` and :math:`e_{out}`:

        - :math:`d = |e_{in} - e_{out}| \,/\, |(e_{in} + e_{out})/2|`
          when both are defined;
        - :math:`d = 1` when only one is NaN: the feature exists only
          inside or only outside the eddy;
        - :math:`d = 0` when both are NaN or both are zero.

        Each term is between 0 and 2 for values of the same sign,
        so the impact is between 0 and 6. It is 0 when the eddy does not
        change these features.
        """
        ecs_in = self.ecs_inside
        iminops_in = self.iminops_inside
        imaxops_in = self.imaxops_inside
        ecs_out = self.ecs_outside
        iminops_out = self.iminops_outside
        imaxops_out = self.imaxops_outside

        d = 0
        d += SOFAREddy._distance(iminops_in, iminops_out)
        d += SOFAREddy._distance(imaxops_in, imaxops_out)
        d += SOFAREddy._distance(ecs_in, ecs_out)

        return d


def acoustic_points_sofar(eddies, sofar, r_factor=1.2, only_missing=False):
    """Compute the acoustic impact of all the eddies from SOFAR features

    For each eddy, a :class:`SOFAREddy` compares the SOFAR features inside
    and outside the eddy, and the results are stored as attributes of the eddy.

    Parameters
    ----------
    eddies : shoot.eddies.eddies2d.Eddies2D
        Eddies detected or reconstructed at a single date. They are used to
        locate each eddy and to exclude all eddies from the outside points.
    sofar : xarray.Dataset
        SOFAR features on a horizontal grid, without time dimension,
        with longitude and latitude coordinates. The grid may differ from the
        one used for the detection. Variables of :data:`SOFAR_VARIABLES`
        that are missing are ignored, but ``z_sld``, ``z_min_ops`` and
        ``z_max_ops`` are needed for the acoustic impact.
    r_factor : float, default 1.2
        Half size of the search box, as a factor of the radius of the
        eddy boundary contour. It is doubled until outside points are found.
    only_missing : bool, default False
        Skip the eddies that already have an acoustic impact
        (:func:`shoot.hydrology.has_acoustic_impact`), such as eddies read
        from a PV file with a ``Tendance``. They keep it, and still exclude
        their area from the outside points of the other eddies.

    Notes
    -----
    The eddies are modified in place, with the following attributes:

    - ``ecs_insides``, ``ecs_outsides``: ``z_sld`` at the inside and
      outside points;
    - ``iminops_insides``, ``iminops_outsides``: same for ``z_min_ops``;
    - ``imaxops_insides``, ``imaxops_outsides``: same for ``z_max_ops``;
    - ``acoustic_impact``: see :attr:`SOFAREddy.acoustic_impact`.

    The SOFAR variables are loaded in memory and the grid is read
    once with :class:`shoot.grid.Grid2D`, then shared by all the eddies.

    See Also
    --------
    SOFAREddy
    shoot.hydrology.Field2D
    shoot.grid.Grid2D
    """
    # Load the variables used by SOFAREddy once: with a lazy or dask dataset,
    # each per-eddy mean would otherwise read the file again
    variables = [name for name in SOFAR_VARIABLES if name in sofar]
    sofar = sofar[variables].load()

    # Grid coordinates and resolution read once for all eddies
    grid = sgrid.Grid2D(sofar)

    for i, eddy in enumerate(eddies.eddies):
        if only_missing and has_acoustic_impact(eddy):
            continue
        acous = SOFAREddy(Field2D(eddy, eddies, sofar, r_factor=r_factor, grid=grid))
        eddy.ecs_insides = acous.ecs_insides
        eddy.ecs_outsides = acous.ecs_outsides
        eddy.iminops_insides = acous.iminops_insides
        eddy.iminops_outsides = acous.iminops_outsides
        eddy.imaxops_insides = acous.imaxops_insides
        eddy.imaxops_outsides = acous.imaxops_outsides
        eddy.acoustic_impact = acous.acoustic_impact
