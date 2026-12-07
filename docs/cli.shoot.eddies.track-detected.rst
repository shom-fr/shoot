.. _cli_shoot_eddies_track-detected:

:command:`shoot eddies track-detected`
======================================

Track eddies already detected by :ref:`shoot eddies detect <cli_shoot_eddies_detect>`, with
the algorithm described in :ref:`algos.track`. This separates the detection, which can be run for
each date in parallel jobs, from the tracking.

Inputs
------

Detection netcdf files, typically one per date. They are merged **in the order given**, which
must be the chronological order. The track numbers of the input files are reset.

The ``--begin-date``, ``--end-date``, ``--max-ellipse-error`` and ``--without-ssh`` options are
accepted but not used: select the files of the date range to track instead.

Outputs
-------

- ``--to-netcdf`` (``eddies.track.nc``): the eddies of all the dates along ``obs``, with their
  ``track_id``, and one entry per track along ``eddies``, see :ref:`cli` for the variables.

Examples
--------

.. code-block:: bash

    shoot eddies track-detected detect_2024-01-*.nc --to-netcdf tracks_2024-01.nc

    # Explicit chronological order
    shoot eddies track-detected $(ls detect_*.nc | sort) --drift-speed 4

Options
-------

.. argparse::
    :module: shoot.cli
    :func: get_parser
    :prog: shoot
    :path: eddies track-detected
    :nodescription:
