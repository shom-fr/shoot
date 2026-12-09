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
   area, or with ``--pv``, a "plan vecteur" (PV) file of the eddies of a single date, see
   :ref:`indepth_eddies_pv`.

**Date.** When the data file has a time dimension, the nearest date to ``--date`` is used, or the
last date by default. With a scalar time coordinate (file of a single date), this date is used
and ``--date`` is ignored. The eddies of the same day are then selected in the eddies file, and
the command stops if there is none.

**Plan vecteur.** With ``--pv``, the eddies are read from the PV file with
:meth:`Eddies2D.from_pv <shoot.eddies.eddies2d.Eddies2D.from_pv>`. A PV file has a single date:
no date is selected in it, and a warning is issued if its date is not the day of the data file.
A PV file has no boundary contour: it is replaced by the maximal speed contour scaled by
``--eff-factor`` (1.3 by default) around the center. The eddies whose acoustic impact class
(``Tendance``) is in the PV file keep it, as the center of the class (0.5, 1.5 or 2.5), and only
the other eddies are computed; ``--recompute-impact`` computes all of them. They all exclude
their area from the outside points of the others.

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
  variables, with their acoustic impact in the ``acoustic_impact`` variable. With ``--pv``, the
  global attributes ``source``, ``pv_file``, ``eff_factor`` and ``eff_contour`` give the origin of
  the eddies and of their boundary contour.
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

    # Eddies of a plan vecteur: impact of the eddies without Tendance, from SOFAR features
    shoot eddies diags sofar.croco.features.nc structures.pv --pv --acoustic-sofar \
        --meta-file croco --to-netcdf structures.diags.nc --to-figure structures.diags.png

    # Same, with all the impacts computed and the boundary contour scaled by 1.2
    shoot eddies diags sofar.croco.features.nc structures.pv --pv --acoustic-sofar \
        --meta-file croco --recompute-impact --eff-factor 1.2

The impacts written to ``structures.diags.nc`` can be written back to a PV file, with their
class, from Python:

.. code-block:: python

    import xarray as xr

    from shoot.eddies.eddies2d import Eddies2D

    with xr.open_dataset("structures.diags.nc") as ds:
        Eddies2D.reconstruct(ds).to_pv("structures_with_impact.pv")

Options
-------

.. argparse::
    :module: shoot.cli
    :func: get_parser
    :prog: shoot
    :path: eddies diags
    :nodescription:
