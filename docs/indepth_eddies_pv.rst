.. _indepth_eddies_pv:

Plan vecteur files
==================

A "plan vecteur" (PV) is a text file that describes ocean structures: eddies, fronts and other
zones. SHOOT writes the eddies of a date to a PV file with
:meth:`~shoot.eddies.eddies2d.Eddies2D.to_pv`, and reads back the eddies of a PV file, written by
SHOOT or by another tool, as :class:`~shoot.eddies.eddies2d.Eddies2D` objects. The eddies read
from a PV file can then be used like detected eddies: acoustic impact or other diagnostics,
tracking with the eddies of the next files, export to netcdf.

A PV file does not contain everything a detection gives. This page lists what is read, what is
deduced, and what is missing, and how the missing information is replaced.

The format
----------

A PV file starts with a header, followed by one block per structure:

.. code-block:: text

    NomPV       TOTO
    TypePV      PVT
    Nb_Tourb       2
    Nb_Front       1
    Nb_ZE          0


    Nom                                   A00
    Reference                             0
    Commentaire                           -
    Gisements                             toto.gisement
    Origines                              MODELsea_surface_elevation
    Date                                  2024-01-31/00:00
    Suivi                                 /A0/-
    Liste_Points(lon/lat)
    14.2675/33.0625
    14.2845/33.0039
    ...
    14.2675/33.0625
    Surface(km2)                          4798
    Longueur(km)                          87.9
    Largeur(km)                           69.5
    Tendance                              1
    Module_de_vitesse(m/s)                0.133
    Orientation/E(deg)                    59.1
    Centre(lon/lat)                       14.5582/33.3503
    Sens_de_rotation                      Anticyclonique
    ...

The header gives the number of eddies (``Nb_Tourb``), fronts (``Nb_Front``) and other zones
(``Nb_ZE``). Each block starts with a ``Nom`` line and is made of ``key value`` lines and of a
list of points.

Reading a PV file
-----------------

:func:`shoot.pv.read_pv` reads a PV file into a :class:`shoot.pv.PV` object, without building
eddies:

.. code-block:: python

    from shoot.pv import read_pv

    pv = read_pv("structures.pv")
    print(pv.header)       # {'NomPV': 'TOTO', 'TypePV': 'PVT', 'Nb_Tourb': 2, ...}
    print(pv.dates)        # dates of the eddies, or of the fronts if there is no eddy
    for block in pv.eddies:
        print(block.name, block.date, block.eddy_type, block.center, len(block.points))
        print(block.get_float("Module_de_vitesse(m/s)"))

The blocks are sorted by kind:

1. **front** if the name contains ``GT``, such as ``GTA05``: kept in ``pv.fronts``, not used;
2. **eddy** if the block has a rotation (``Sens_de_rotation``) and a list of points: in
   ``pv.eddies``;
3. **other** otherwise: in ``pv.others``, with a warning.

The reader is tolerant, as the files may come from other tools:

- keys and values are separated by spaces, whatever the width of the key column;
- a block ends at the next ``Nom`` line, and blank lines are ignored;
- the list of points ends at the first line that is not a ``lon/lat`` pair;
- ``-`` is a missing value;
- a file that is not UTF-8 is read as Latin-1, and a binary file, such as a netcdf file, is
  rejected.

The values are kept as strings, and only the fields that are used are converted. A
:class:`shoot.pv.PVError` is raised, with the name and line of the block, when an eddy misses
its date, center, rotation or points, or when one of them cannot be read. A warning is issued
when the counts of the header do not match the blocks.

From a PV file to eddies
------------------------

:meth:`Eddies2D.from_pv <shoot.eddies.eddies2d.Eddies2D.from_pv>` reads the eddies of a PV file
at a single date. Each eddy block gives an :class:`~shoot.eddies.eddies2d.Eddy`, built by
:meth:`Eddy.from_pv <shoot.eddies.eddies2d.Eddy.from_pv>`:

.. code-block:: python

    from shoot.eddies.eddies2d import Eddies2D

    eddies = Eddies2D.from_pv("structures.pv")
    eddies.to_netcdf("eddies.nc")

The detection parameters (``window_center``, ``window_fit``, ``min_radius``) are not in a PV file:
they may be given as arguments, and are not written to netcdf otherwise.

Read from the file
~~~~~~~~~~~~~~~~~

These attributes are those of the detection, to the precision of the file:

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Attribute
      - PV field
      - Precision
    * - ``time``
      - ``Date``
      - minute
    * - ``lon``, ``lat``
      - ``Centre(lon/lat)``, which is also the center of the ellipse
      - 1e-4°
    * - ``eddy_type``
      - ``Sens_de_rotation``: ``Cyclonique`` or ``Anticyclonique``
      - exact
    * - ``x_vmax``, ``y_vmax``
      - ``Liste_Points(lon/lat)``: the maximal speed contour
      - 1e-4°
    * - ``vmax``
      - ``Module_de_vitesse(m/s)``
      - 1 mm/s
    * - ellipse ``a``, ``b``, ``angle``
      - ``Longueur(km)`` / 2, ``Largeur(km)`` / 2, ``Orientation/E(deg)``
      - 0.05 km, 0.1°
    * - ``radius``, ``length``
      - computed from the ellipse, as at the detection
      -

The maximal speed contour is closed if it is not, and resampled to 50 points, the size of the
contours in the netcdf files. A contour of 50 points written by SHOOT is unchanged. When the
ellipse axes or orientation are missing, the ellipse is fitted to the contour. When the speed is
missing, ``vmax`` and the Rossby number are NaN.

Deduced from the contour
~~~~~~~~~~~~~~~~~~~~~~~~

These attributes are approximations:

- ``vmax_radius``: mean distance of the contour points to the center;
- ``vmax_length``: length of the contour;
- ``ro``: Rossby number, ``vmax / (f vmax_radius)``, with the Coriolis parameter ``f`` at the
  center.

At the detection, they are computed on the raw contour, around the grid point of the center,
while a PV file only gives the smoothed contour and the center of the ellipse. On the DUACS
eddies of the Ionian Sea (January 2024), ``vmax_radius`` and ``ro`` differ from the detection by
about 4 % (median), and up to 35 % and 50 % for a few eddies.

Missing from the file
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Attribute
      - Value
    * - ``x_eff``, ``y_eff``, ``eff_radius``, ``eff_length``
      - boundary contour: the maximal speed contour scaled by ``eff_factor`` around the center,
        see below
    * - ``acoustic_impact``
      - center of the class ``Tendance``, see below
    * - ``track_id``, ``is_parent``
      - ``None`` and ``False``: an eddy read from a PV file is not tracked
    * - ``i``, ``j``
      - -1: the grid indices are unknown

The boundary contour
~~~~~~~~~~~~~~~~~~~~

The boundary contour, the outermost closed contour around the eddy, is not in a PV file. It is
used by the acoustic diagnostics, through :class:`shoot.hydrology.Field2D`, in two ways:

1. **search area**: the outside points are searched within ``r_factor`` times the boundary
   radius from the center;
2. **exclusion**: a point is outside if it is outside the boundary contours of all the eddies.

It is replaced by the maximal speed contour scaled by ``eff_factor`` around the center, 1.3 by
default. With the maximal speed contour itself (``eff_factor=1``), the points between the
maximal speed and the true boundary contours would be taken as outside points, while they are
in the eddy: ``r_factor`` only changes the search area, not the exclusion.

The default value comes from the comparison of the acoustic impact (SOFAR features) of 90 eddies
of a CROCO simulation of the Ionian Sea, computed from the netcdf file of the detection and from
a PV file written from it, with ``r_factor = 1.2``:

.. list-table::
    :header-rows: 1

    * - ``eff_factor``
      - Same impact class
      - Outside points inside a true boundary contour
    * - 1.0
      - 92 %
      - 28 %
    * - 1.2
      - 92 %
      - 15 %
    * - **1.3**
      - **94 %**
      - 11 %
    * - 1.5
      - 89 %
      - 6 %

Above 1.3, the search area becomes too large and the agreement decreases. The median difference
of the impact value is about 10 %.

The scaling factor is set with ``eff_factor``, and stored in the global attributes of the
netcdf files, with the origin of the eddies:

.. code-block:: python

    eddies = Eddies2D.from_pv("structures.pv", eff_factor=1.2)
    eddies.ds.attrs
    # {..., 'source': 'plan vecteur', 'pv_file': 'structures.pv', 'eff_factor': 1.2,
    #  'eff_contour': 'maximum velocity contour scaled by 1.2 around the center'}

The acoustic impact class
~~~~~~~~~~~~~~~~~~~~~~~~~

A PV file does not give the acoustic impact, but its class, ``Tendance``. SHOOT writes and reads
it as follows:

.. list-table::
    :header-rows: 1

    * - Acoustic impact
      - ``Tendance``
      - Impact read back
    * - below 1 (low)
      - 1
      - 0.5
    * - from 1 to 2 (significant)
      - 2
      - 1.5
    * - 2 or more (strong)
      - 3
      - 2.5
    * - missing or NaN
      - ``-``
      - no ``acoustic_impact``

The value read back is the center of the class: it is not the exact impact, but it keeps the
class through a round trip to a PV file. See :func:`~shoot.eddies.eddies2d.impact_to_tendance`
and :func:`~shoot.eddies.eddies2d.tendance_to_impact`.

.. note::

    Before this encoding, SHOOT wrote ``Tendance`` as 2 for an impact below 1 and 3 otherwise.
    Such files are read with the new encoding: 2 gives 1.5.

Acoustic impact of the eddies of a PV file
------------------------------------------

The acoustic diagnostics apply to the eddies of a PV file as to detected eddies. With
``only_missing=True``, only the eddies without acoustic impact are computed: the eddies that have
one, from ``Tendance``, keep it, and still exclude their area from the outside points of the
other eddies.

.. code-block:: python

    import xarray as xr

    from shoot.eddies.eddies2d import Eddies2D
    from shoot.sofar import acoustic_points_sofar

    eddies = Eddies2D.from_pv("structures.pv")
    sofar = xr.open_dataset("sofar.features.nc")
    acoustic_points_sofar(eddies, sofar, only_missing=True)
    eddies.to_pv("structures_with_impact.pv")

The same option exists for the diagnostics computed by SHOOT from 3D data,
:func:`~shoot.hydrology.compute_anomalies` and :func:`~shoot.acoustic.acoustic_points`. From the
command line, see :ref:`cli_shoot_eddies_diags` and its ``--pv`` option.

Tracking the eddies of PV files
-------------------------------

:meth:`EvolEddies2D.from_pv <shoot.eddies.eddies2d.EvolEddies2D.from_pv>` reads a series of PV
files, one per date, in any order, and sorts them by date for the tracking:

.. code-block:: python

    from glob import glob

    from shoot.eddies.eddies2d import EvolEddies2D
    from shoot.eddies.track import track_eddies

    evol = EvolEddies2D.from_pv(glob("pv/*.pv"))
    tracks = track_eddies(evol, nback=10)
    tracks.ds.to_netcdf("tracks.nc")

A PV file can also update a tracking file, as the detection of the day:

.. code-block:: python

    import xarray as xr

    from shoot.eddies.eddies2d import Eddies2D
    from shoot.eddies.track import update_tracks

    with xr.open_dataset("state.nc") as ds:
        ds = ds.load()
    tracks = update_tracks(ds, Eddies2D.from_pv("today.pv"), nback=10, prune=True)
    tracks.ds.to_netcdf("state_new.nc")

The tracking uses the Rossby number and the radius of the maximal speed contour, which are
approximations for eddies read from a PV file. On the DUACS eddies of the Ionian Sea (January
2024, 31 daily PV files, ``nback = 10``), the tracking of the PV files finds 1249 of the 1253
links of the tracking of the netcdf files.

Writing a PV file
-----------------

:meth:`Eddies2D.to_pv <shoot.eddies.eddies2d.Eddies2D.to_pv>` writes the eddies of a date,
detected or read from a netcdf or PV file:

.. code-block:: python

    eddies.to_pv("structures.pv", name_pv="IONIAN")

It writes the maximal speed contour, the center, the ellipse, the speed, the rotation and the
acoustic impact class. A PV file written by SHOOT and read back gives the same file when written
again.
