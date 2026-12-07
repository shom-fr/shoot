.. _cli_shoot_eddies_diags:

:command:`shoot eddies diags`
=============================

Diagnostics of eddies already detected or tracked, at one date. The available diagnostic is the
acoustic impact of the eddies, computed in one of two ways:

- ``--acoustic-shoot``: SHOOT computes the sound speed from the 3D temperature and salinity, and
  compares the sound speed ducts inside and outside each eddy (:mod:`shoot.acoustic`);
- ``--acoustic-sofar``: SHOOT compares the acoustic features computed by SOFAR (Shom Oceans
  Features for Acoustic Representation) inside and outside each eddy (:mod:`shoot.sofar`).

Inputs
------

Two netcdf files, in this order:

1. The data file:

   - with ``--acoustic-shoot``: 3D temperature, salinity and depth, or a sound speed variable
     ``cs``;
   - with ``--acoustic-sofar``: SOFAR features on a horizontal grid, with at least ``z_sld``
     (surface duct thickness), ``z_min_ops`` and ``z_max_ops`` (operational minimum and maximum
     of sound speed).

2. A detection or tracking file written by another :command:`shoot eddies` command, on the same
   area.

**Date.** When the data file has a time dimension, the nearest date to ``--date`` is used, or the
last date by default. With a scalar time coordinate (file of a single date), this date is used
and ``--date`` is ignored. The eddies of the same day are then selected in the eddies file, and
the command stops if there is none.

**Inside and outside profiles.** For each eddy, the inside values are taken at the grid points
within its maximal speed contour. The outside values are taken at the grid points within
``--rfactor`` times its boundary radius from its center, but outside the boundary contours of all
the eddies. The search area grows when no such point is found.

**Acoustic impact.** Three acoustic parameters are compared inside and outside the eddy. For
each of them, the relative difference \|in - out\| / ((in + out) / 2) is computed: it is 1 when
the parameter exists only inside or only outside, and 0 when it exists nowhere. The acoustic
impact is the sum of the three differences.

- With ``--acoustic-shoot``, the parameters are the surface duct thickness, the depth of the
  intermediate sound speed minimum and the depth of the deep sound speed minimum. They are
  computed on the mean sound speed profiles inside and outside the eddy.
- With ``--acoustic-sofar``, the parameters are the surface duct thickness (``z_sld``) and the
  depths of the operational minimum and maximum of sound speed (``z_min_ops``, ``z_max_ops``).
  They are averaged over the inside and outside points. A mean is undefined, so the parameter is
  considered absent, when half or more of the values are missing.

Outputs
-------

- ``--to-netcdf`` (``eddies.diags.nc``): the eddies of the selected date, see :ref:`cli` for the
  variables, with their acoustic impact in the ``acoustic_impact`` variable.
- ``--to-figure`` (``diags.png``): map of the eddies coloured by acoustic impact: low below 1,
  significant from 1 to 2, strong above 2. The background is the SSH with ``--acoustic-shoot``,
  and the surface duct thickness ``z_sld`` with ``--acoustic-sofar``.

Examples
--------

.. code-block:: bash

    # Eddies detected at the surface of a CROCO file, acoustic impact from SOFAR features
    shoot eddies detect croco.nc --meta-file croco --level -1 --to-netcdf eddies.nc
    shoot eddies diags sofar.croco.features.nc eddies.nc --acoustic-sofar --meta-file croco

    # Acoustic impact computed by SHOOT, at a given date of a tracking file
    shoot eddies diags glorys_3d.nc tracks.nc --acoustic-shoot -d 2024-04-10 --rfactor 1.5

Options
-------

.. argparse::
    :module: shoot.cli
    :func: get_parser
    :prog: shoot
    :path: eddies diags
    :nodescription:
