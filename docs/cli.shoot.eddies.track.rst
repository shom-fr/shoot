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
  added every day. The input file must have a time dimension, and its last date is the new one:
  a daily file with a single date along its time dimension is fine.
- With ``--prune``, the output file only holds the current state needed for the next update,
  see :ref:`cli_shoot_eddies_track_operational`.

Outputs
-------

- ``--to-netcdf`` (``eddies.track.nc``): the eddies of all the dates along ``obs``, with their
  ``track_id``, and one entry per track along ``eddies``, see :ref:`cli` for the variables.
  With ``--prune``, only the tracks that can still be continued and their last eddies;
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

.. _cli_shoot_eddies_track_operational:

Operational use: current state file
------------------------------------

In operational runs, the tracking file is updated every day with ``--update``. Without
``--prune``, it keeps the whole history and grows every day. With ``--prune``, it only keeps the
**current state** needed to continue the tracking, and its size stays bounded:

- the tracks that can still be continued: a track whose last eddy is more than
  ``--nbackward - 1`` time steps old can no longer get a new eddy, it has ended and is removed;
- for each of these tracks, its last ``max(nbackward, 5)`` eddies: the last ``--nbackward`` time
  steps give the candidate parents of the new eddies, and the last 5 eddies of a track give its
  mean radius and Rossby number used by the association;
- the start of each track (``date_first_detection``, ``x_start``, ``y_start``, ``track_type``)
  and its ``life_time``, even when its first eddies have been removed.

The associations are the same as without ``--prune``: a pruned file updated every day gives the
same tracks as a pruned tracking of the whole period in one go, and the same as the full tracking
for the tracks that are still running.

**Initialization**, once, on the last days available, at least ``--nbackward`` days so that the
tracks are already running:

.. code-block:: bash

    shoot eddies track duacs_20240101-20240110.nc --nbackward 10 --min-radius 5 \
        --prune --to-netcdf state.nc

**Daily update**, for instance from a cron job, once the file of the day is available:

.. code-block:: bash

    #!/bin/bash
    set -e
    day=$(date +%Y%m%d)

    # Detect the eddies of the day and append them to the current state.
    # The state file stays pruned: --prune is not needed.
    shoot --log-file track_${day}.log eddies track duacs_${day}.nc \
        --update state.nc --nbackward 10 --min-radius 5 \
        --to-netcdf state_new.nc

    # Replace the state only once the update has succeeded
    mv state_new.nc state.nc

    # Optional: keep the state of each day
    cp state.nc archive/state_${day}.nc

``--update`` only detects the **last date** of the input file. With a file holding several dates,
such as a yearly file, ``--end-date`` selects the date to add, and only this date is read:

.. code-block:: bash

    # Initialization on the first 10 days of the yearly file
    shoot eddies track duacs_2024.nc -b 2024-01-01 -e 2024-01-10 --nbackward 10 \
        --prune --to-netcdf state.nc

    # Updates with the following days of the same file
    for day in $(seq -w 11 31); do
        shoot eddies track duacs_2024.nc -e 2024-01-${day} --update state.nc --nbackward 10 \
            --to-netcdf state.nc
    done

Size of the tracking file on the Ionian Sea DUACS data of January 2024, with
``--nbackward 10`` and ``--min-radius 5``: the state file stops growing after about
``--nbackward`` days, whereas the full file grows every day.

.. list-table::
    :header-rows: 1

    * - Days tracked
      - 5
      - 10
      - 15
      - 20
      - 25
      - 31
    * - Full file
      - 0.50 MB
      - 0.93 MB
      - 1.32 MB
      - 1.72 MB
      - 2.09 MB
      - 2.55 MB
    * - State file (``--prune``)
      - 0.50 MB
      - 0.93 MB
      - 1.04 MB
      - 1.05 MB
      - 0.97 MB
      - 0.99 MB
    * - Tracks in the state file
      - 67
      - 75
      - 72
      - 69
      - 68
      - 69

Rules to follow:

- **Use the same options every day**, those of the detection (``--min-radius``,
  ``--window-center``...) and of the tracking (``--nbackward``, ``--drift-speed``). The time
  step of the tracking and ``--nbackward`` are stored in the state file (``tracking_dt``,
  ``nbackward`` attributes). A pruned file cannot be updated with a larger ``--nbackward``,
  since it does not hold the eddies of the older time steps: the command then stops with an
  error.
- **A missing day** is not a problem: the time steps are located by their date, so the eddies of
  the next day are associated with those of the last days, as if the eddies of the missing day
  had not been detected. After more than ``--nbackward - 1`` missing days, all the tracks have
  ended and new ones start.
- **Track numbers are reused**: a new track takes the smallest number not used by a running track,
  so the numbers stay small. A number can thus designate an ended track, then a new one: compare
  ``date_first_detection`` to tell them apart. Read the variables of a track with
  ``ds.sel(eddies=track_id)``, not by position.
- ``--prune`` with ``--update`` turns a full tracking file into a state file.
- Write to a new file then move it, as above, so that a failed update does not damage the state.
  The input state file is read in memory first, so ``--to-netcdf state.nc`` also works.
- The figure of ``--plot`` only shows the last ``max(nbackward, 5)`` positions of each track.

Options
-------

.. argparse::
    :module: shoot.cli
    :func: get_parser
    :prog: shoot
    :path: eddies track
    :nodescription:
