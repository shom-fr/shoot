.. _cli:

Commandline interface
#####################

The :command:`shoot` command detects, tracks and diagnoses eddies from netcdf files, without
writing Python code. It wraps the library functions described in :ref:`indepth_eddies`.

.. toctree::
    :maxdepth: 1

    cli.shoot
    cli.shoot.eddies
    cli.shoot.eddies.detect
    cli.shoot.eddies.track
    cli.shoot.eddies.track-detected
    cli.shoot.eddies.diags


Commands
========

.. list-table::
    :header-rows: 1
    :widths: 25 35 40

    * - Command
      - Input
      - Output
    * - :ref:`shoot eddies detect <cli_shoot_eddies_detect>`
      - currents, and optionally the SSH, at one or several dates
      - detected eddies (netcdf), map (png)
    * - :ref:`shoot eddies track <cli_shoot_eddies_track>`
      - time series of currents, and optionally the SSH
      - tracked eddies (netcdf), map of the tracks (png)
    * - :ref:`shoot eddies track-detected <cli_shoot_eddies_track-detected>`
      - detection files written by :command:`shoot eddies detect`
      - tracked eddies (netcdf)
    * - :ref:`shoot eddies diags <cli_shoot_eddies_diags>`
      - 3D data or SOFAR features, and a detection or tracking file, or a plan vecteur file
      - eddies of one date (netcdf), map of their acoustic impact (png)


Typical workflows
=================

Detect, then track
------------------

Detect the eddies of each date separately, for instance in parallel jobs, then track them:

.. code-block:: bash

    for file in currents_2024-01-*.nc; do
        shoot eddies detect $file --to-netcdf detect_$(basename $file)
    done
    shoot eddies track-detected detect_currents_2024-01-*.nc --to-netcdf tracks.nc

The detection files must be given in chronological order, which the shell globbing does when the
dates are in the file names as ``YYYY-MM-DD``.

Detect and track in one go
--------------------------

.. code-block:: bash

    shoot eddies track currents_2024.nc --to-netcdf tracks.nc --plot

Operational daily tracking
--------------------------

Initialize a current state file once, then update it every day with the file of the day. With
``--prune``, the state file only keeps the running tracks and stays small:

.. code-block:: bash

    # Once
    shoot eddies track duacs_20240101-20240110.nc --nbackward 10 --prune --to-netcdf state.nc

    # Every day
    shoot eddies track duacs_$(date +%Y%m%d).nc --update state.nc --nbackward 10 \
        --to-netcdf state_new.nc && mv state_new.nc state.nc

See :ref:`cli_shoot_eddies_track_operational` for the content of the state file and the rules to
follow.

Acoustic impact of the eddies of a CROCO simulation
---------------------------------------------------

.. code-block:: bash

    # Detection at the surface of the 3D CROCO currents
    shoot eddies detect croco.nc --meta-file croco --level -1 --to-netcdf eddies.nc

    # Acoustic impact from the SOFAR features computed from the same simulation
    shoot eddies diags sofar.croco.features.nc eddies.nc --acoustic-sofar --meta-file croco

Acoustic impact of the eddies of a plan vecteur
-----------------------------------------------

The eddies of a "plan vecteur" (PV) file, written by SHOOT or by another tool, are read with
``--pv``. Only the eddies without acoustic impact class (``Tendance``) are computed:

.. code-block:: bash

    shoot eddies diags sofar.croco.features.nc structures.pv --pv --acoustic-sofar \
        --meta-file croco --to-netcdf structures.diags.nc

See :ref:`indepth_eddies_pv` for what is read from a PV file and how the missing boundary
contour is replaced.


Input files
===========

The inputs are netcdf files read with :mod:`xarray`. When several files are given to
:command:`shoot eddies detect` or :command:`shoot eddies track`, they are opened as one dataset
with :func:`xarray.open_mfdataset`.

Dimensions, coordinates and variables are not found by their names, but from their attributes,
as described in :ref:`indepth_metadata`:

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Quantity
      - How it is found
    * - Longitude, latitude
      - ``standard_name`` ``longitude`` and ``latitude``, or usual names (``lon``, ``lat``,
        ``lon_rho``...). Coordinates can be 1D or 2D (curvilinear grids).
    * - Time
      - ``standard_name`` ``time`` or usual names. A scalar time coordinate (file of a single date)
        is accepted.
    * - Zonal and meridional currents
      - ``standard_name`` such as ``eastward_sea_water_velocity``,
        ``surface_geostrophic_eastward_sea_water_velocity`` or ``sea_water_x_velocity`` (and their
        northward or y counterparts), or the ``--u-name`` and ``--v-name`` options.
    * - SSH
      - first variable among ``adt``, ``sla``, ``ssh`` and ``mdt``, or the ``--ssh-name`` option.
        Without SSH, or with ``--without-ssh``, the eddy contours are computed on a streamfunction
        derived from the currents.

When the names of a dataset are not recognized, give them with the ``--*-name`` options, or give
xoa.meta specifications with ``--meta-file``: either the name of registered specifications
(``croco`` for CROCO outputs) or the path to a ``.cfg`` file, see :ref:`metaspec`.


Output files
============

Detected eddies
---------------

:command:`shoot eddies detect` and :command:`shoot eddies diags` write a netcdf file with one
observation per eddy along the ``obs`` dimension. The contours are sampled along the
``nb_sample`` dimension.

.. list-table::
    :header-rows: 1
    :widths: 30 55 15

    * - Variable
      - Description
      - Units
    * - ``time`` (coordinate)
      - date of the detection
      -
    * - ``x_cen``, ``y_cen``
      - longitude and latitude of the eddy center
      - degrees
    * - ``i_cen``, ``j_cen``
      - grid indices of the eddy center
      -
    * - ``eddy_type``
      - ``cyclone`` or ``anticyclone``
      -
    * - ``ro``
      - Rossby number
      - 1
    * - ``vmax``
      - mean speed along the maximal speed contour
      - m s-1
    * - ``vmax_radius``, ``vmax_length``
      - mean radius and length of the maximal speed contour
      - m
    * - ``eff_radius``, ``eff_length``
      - mean radius and length of the boundary contour
      - m
    * - ``x_vmax_contour``, ``y_vmax_contour``
      - longitudes and latitudes of the maximal speed contour
      - degrees
    * - ``x_eff_contour``, ``y_eff_contour``
      - longitudes and latitudes of the boundary contour
      - degrees
    * - ``x_ell``, ``y_ell``, ``a_ell``, ``b_ell``, ``angle_ell``
      - center, semi-major and semi-minor axes, and orientation of the ellipse fitted to the
        maximal speed contour
      - degrees, km, degrees
    * - ``radius``, ``length``
      - radius and perimeter of the fitted ellipse
      - km
    * - ``track_id``, ``is_parent``
      - track number and parent flag, filled by the tracking
      -
    * - ``acoustic_impact``
      - acoustic impact, written by :command:`shoot eddies diags`
      - 1

The global attributes give the detection parameters (``window_center``, ``window_fit``,
``min_radius``), when they are known. For eddies read from a plan vecteur file, ``source``,
``pv_file``, ``eff_factor`` and ``eff_contour`` give their origin (:ref:`indepth_eddies_pv`). With ``--all``, the eddies of all the dates are concatenated along ``obs``.

Tracked eddies
--------------

:command:`shoot eddies track` and :command:`shoot eddies track-detected` write the eddies of all
the dates along the ``obs`` dimension, with the variables above and ``track_id`` set, plus one
entry per track along the ``eddies`` dimension:

.. list-table::
    :header-rows: 1
    :widths: 40 45 15

    * - Variable
      - Description
      - Units
    * - ``eddies`` (coordinate)
      - track number, the ``track_id`` of its eddies
      -
    * - ``date_first_detection``, ``date_last_detection``
      - first and last dates of the track
      -
    * - ``life_time``
      - duration of the track
      - day
    * - ``x_start``, ``y_start``, ``x_end``, ``y_end``
      - first and last positions of the track
      - degrees
    * - ``track_type``
      - ``cyclone`` or ``anticyclone``
      -

The tracks are sorted by number. Select the variables of a track by its number,
``ds.sel(eddies=track_id)``, not by position: with ``--prune``, the numbers are not contiguous.
Files written before the ``eddies`` coordinate are still read by position.

The global attributes also give the parameters needed to update the tracking with ``--update``:

.. list-table::
    :header-rows: 1
    :widths: 20 65 15

    * - Attribute
      - Description
      - Units
    * - ``tracking_dt``
      - time step of the tracking, absent when the tracking has a single date
      - s
    * - ``nbackward``
      - number of backward time steps of the tracking
      -
    * - ``pruned``
      - 1 if the file only holds the current state (``--prune``), 0 otherwise
      -

With ``--prune``, only the tracks that can still be continued and their last
``max(nbackward, 5)`` eddies are written, see :ref:`cli_shoot_eddies_track_operational`.

See :ref:`indepth_eddies_tracking` for the tracking algorithm.


Common options
==============

These options of :command:`shoot` come before the command name:

.. code-block:: bash

    shoot --log-level debug --log-file detect.log eddies detect currents.nc

- ``--log-level``: ``debug``, ``info`` (default), ``warning``, ``error`` or ``critical``;
- ``--log-file``: log file, ``shoot.log`` by default;
- ``--log-no-color``: no colors in the console.

The other options are specific to each command. Run :command:`shoot eddies <command> --help` to
list them.
