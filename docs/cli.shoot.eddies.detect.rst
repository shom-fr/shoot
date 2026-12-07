.. _cli_shoot_eddies_detect:

:command:`shoot eddies detect`
==============================

Detect eddies from the currents, and from the SSH if available, with the algorithm described in
:ref:`algos.eddies`.

Inputs
------

One or several netcdf files, opened as one dataset, with:

- the zonal and meridional currents ``u`` and ``v`` on a horizontal grid;
- optionally the SSH, used to compute the eddy contours. Without SSH, or with ``--without-ssh``,
  the contours are computed on a streamfunction derived from the currents.

See :ref:`cli` for how the variables are found.

**Time.** With a time dimension, the first time step is used, or all of them with ``--all``.
A scalar time coordinate (file of a single date) needs no option. ``--all`` is refused without a
time dimension.

**Vertical level.** 3D currents, such as CROCO outputs on ``s_rho`` levels, need ``--level`` to
select a level of their vertical dimension. Negative values count from the end: ``--level -1`` is
the surface of CROCO files, where the last level is the upper one. Without ``--level``, currents
that are not 2D stop the command with an explicit error.

Outputs
-------

- ``--to-netcdf`` (``eddies.detect.nc``): the detected eddies, one observation per eddy, see
  :ref:`cli` for the variables;
- ``--to-figure`` (``eddies.detect.png``), with ``--plot``: map of the eddies, with their
  maximal speed and boundary contours, over the SSH and the currents. With ``--all``, the first
  time step is plotted.

Examples
--------

.. code-block:: bash

    # Satellite altimetry: first date of the file
    shoot eddies detect duacs.nc --plot

    # All the dates, in parallel, with smaller windows
    shoot eddies detect duacs.nc --all --parallel --window-center 40 --window-fit 100

    # Surface of a 3D CROCO file of a single date
    shoot eddies detect croco.nc --meta-file croco --level -1 --to-netcdf eddies.nc

    # Currents only, the SSH being ignored
    shoot eddies detect currents.nc --without-ssh --u-name uo --v-name vo

Options
-------

.. argparse::
    :module: shoot.cli
    :func: get_parser
    :prog: shoot
    :path: eddies detect
    :nodescription:
