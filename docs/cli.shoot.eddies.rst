.. _cli_shoot_eddies:

:command:`shoot eddies`
=======================

Detection, tracking and diagnostics of eddies, with the commands:

- :ref:`detect <cli_shoot_eddies_detect>`: detect eddies;
- :ref:`track <cli_shoot_eddies_track>`: detect and track eddies;
- :ref:`track-detected <cli_shoot_eddies_track-detected>`: track already detected eddies;
- :ref:`diags <cli_shoot_eddies_diags>`: diagnostics of already detected or tracked eddies.

See :ref:`cli` for the typical workflows, the input files and the output files.

.. argparse::
    :module: shoot.cli
    :func: get_parser
    :prog: shoot
    :path: eddies
    :nosubcommands:
    :nodescription:
