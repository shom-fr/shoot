.. _cli_shoot_eddies_track:

:command:`shoot eddies track`
=============================

Detect eddies at all the time steps of a time series, as
:ref:`shoot eddies detect --all <cli_shoot_eddies_detect>`, then track them with the algorithm
described in :ref:`algos.track`.

Inputs
------

One or several netcdf files, opened as one dataset, with the currents ``u`` and ``v``, and
optionally the SSH, along a time dimension. See :ref:`cli` for how the variables are found.

- ``--begin-date`` and ``--end-date`` restrict the tracking to a date range.
- With ``--update``, only the last time step is detected, and its eddies are appended to the
  tracks of an existing tracking file. This is meant for operational runs, where a new date is
  added every day.

Outputs
-------

- ``--to-netcdf`` (``eddies.track.nc``): the eddies of all the dates along ``obs``, with their
  ``track_id``, and one entry per track along ``eddies``, see :ref:`cli` for the variables;
- ``--to-figure`` (``eddies.track.png``), with ``--plot``: map of the eddies of the last time
  step, labelled with their track number, and of their tracks. The background is the ``adt``
  variable, which must exist.

Examples
--------

.. code-block:: bash

    # Tracking over one year
    shoot eddies track duacs_2024.nc --to-netcdf tracks_2024.nc

    # Restricted date range, slower drift and more time steps to recover missed eddies
    shoot eddies track duacs_2024.nc -b 2024-03-01 -e 2024-06-30 --drift-speed 4 --nbackward 15

    # Daily update of existing tracks with the last date of the file
    shoot eddies track duacs_last_days.nc --update tracks.nc --to-netcdf tracks.nc

Options
-------

.. argparse::
    :module: shoot.cli
    :func: get_parser
    :prog: shoot
    :path: eddies track
    :nodescription:
