.. _cli_shoot:


:command:`shoot`
================

Main command. It only takes the logging options, followed by a command group: currently
:ref:`shoot eddies <cli_shoot_eddies>`. See :ref:`cli` for an overview.

.. argparse::
    :module: shoot.cli
    :func: get_parser
    :prog: shoot
    :nosubcommands:
