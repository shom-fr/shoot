#!/usr/bin/env python3
"""
Command-line interface
"""

import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap

from . import acoustic as sacoustic
from . import hydrology as shydrology
from . import log as slog
from . import meta as smeta
from . import plot as splot
from . import sofar as ssofar
from .eddies import eddies2d as seddies
from .eddies import track as strack

# %% Main


def get_parser():
    """Create and configure the main argument parser

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser with all subcommands.
    """
    parser = argparse.ArgumentParser(
        description="shoot interface",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    slog.add_logging_parser_arguments(parser)

    subparsers = parser.add_subparsers(help="sub-command help")

    add_parser_eddies(subparsers)

    return parser


def main():
    """Main entry point for the shoot command-line interface

    Parses command-line arguments, sets up logging, and dispatches
    to the appropriate subcommand function.
    """
    # Get the parser
    parser = get_parser()

    # Parse args
    args = parser.parse_args()
    slog.main_setup_logging(args)

    # Call subparser function
    if hasattr(args, "func"):
        args.func(parser, args)
    elif hasattr(args, "subcommands"):
        parser.exit(0, f"please use one of the subcommands: {args.subcommands}\n")
    else:
        parser.print_usage()


# %% eddies


def add_parser_eddies(subparsers):
    """Add eddies subparser with detection, tracking, and diagnostics commands

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Subparsers object to add eddies parser to.

    Returns
    -------
    argparse.ArgumentParser
        Configured eddies subparser.
    """
    # Setup argument parser
    parser_eddies = subparsers.add_parser(
        "eddies",
        help="eddies detection and tracking",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    subparsers_eddies = parser_eddies.add_subparsers(help="sub-command help")
    add_parser_eddies_detect(subparsers_eddies)
    add_parser_eddies_track(subparsers_eddies)
    add_parser_eddies_track_detected(subparsers_eddies)
    add_parser_eddies_diags(subparsers_eddies)

    return parser_eddies


# %% eddies shared helpers


def _add_detection_args(parser):
    """Add detection-related arguments to a parser"""
    parser.add_argument(
        "--window-center",
        help="window size in km to find eddy centers",
        default=50,
        type=float,
    )
    parser.add_argument(
        "--window-fit",
        help="window size in km to fit streamfunction and find contours",
        default=120,
        type=float,
    )
    parser.add_argument(
        "--min-radius",
        help="minimal eddy radius in km",
        default=20,
        type=float,
    )
    parser.add_argument(
        "--max-ellipse-error",
        help="maximal ellipse relative error (<1)",
        default=0.05,
        type=float,
    )
    parser.add_argument(
        "--without-ssh",
        help="do not use dataset ssh to compute contours",
        action="store_true",
    )
    parser.add_argument("--u-name", help="name of the U variable")
    parser.add_argument("--v-name", help="name of the V variable")
    parser.add_argument("--ssh-name", help="name of the SSH or streamfunction variable")
    parser.add_argument("--parallel", help="use parallel mode", action="store_true")
    parser.add_argument("--nb-procs", help="number of procs to use in parallel mode", type=int)


def _add_output_args(parser, netcdf_default, figure_default=None):
    """Add output file arguments to a parser"""
    parser.add_argument(
        "--to-netcdf",
        help="save results to this netcdf file",
        default=netcdf_default,
    )
    if figure_default is not None:
        parser.add_argument(
            "--to-figure",
            help="save results to this figure file",
            default=figure_default,
        )


def _add_meta_args(parser):
    """Add meta config file argument to a parser"""
    parser.add_argument(
        "--meta-file",
        help="xoa.meta config file to help reading input datasets",
        type=str,
    )


def _add_tracking_args(parser):
    """Add tracking-related arguments to a parser"""
    parser.add_argument(
        "--nbackward",
        help="number of backward steps possible for tracking",
        default=10,
        type=int,
    )
    parser.add_argument(
        "--drift-speed",
        help="characteristic eddy drift speed in km/day used for the tracking search distance",
        default=6.5,
        type=float,
    )
    parser.add_argument(
        "-b",
        "--begin-date",
        help="Start date for tracking",
        type=pd.to_datetime,
    )
    parser.add_argument(
        "-e",
        "--end-date",
        help="End date for tracking",
        type=pd.to_datetime,
    )


def _load_meta(args, logger):
    """Load custom meta config file if provided"""
    if args.meta_file:
        logger.info(f"Loading meta config from: {args.meta_file}")
        smeta.set_meta_specs(args.meta_file)


def _open_datasets(args, logger):
    """Open input netcdf dataset(s) from args.nc_data_file"""
    if len(args.nc_data_file) == 1:
        ds = xr.open_dataset(args.nc_data_file[0])
    else:
        ds = xr.open_mfdataset(args.nc_data_file)
    return ds


def _get_uv_ssh(args, ds):
    """Extract u, v, ssh variables from dataset"""
    u = ds[args.u_name] if args.u_name else smeta.get_u(ds)
    v = ds[args.v_name] if args.v_name else smeta.get_v(ds)
    if not args.without_ssh:
        ssh = ds[args.ssh_name] if args.ssh_name else smeta.get_ssh(ds, errors="warn")
    else:
        ssh = None
    return u, v, ssh


# %% eddies detect


def add_parser_eddies_detect(subparsers):
    parser_eddies_detect = subparsers.add_parser(
        "detect",
        help="detect eddies",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_arguments_eddies_detect(parser_eddies_detect)
    parser_eddies_detect.set_defaults(func=main_eddies_detect)
    return parser_eddies_detect


def add_arguments_eddies_detect(parser):
    parser.add_argument("nc_data_file", help="input netcdf data file", nargs="+")
    _add_detection_args(parser)
    _add_output_args(parser, "eddies.detect.nc", "eddies.detect.png")
    _add_meta_args(parser)
    parser.add_argument("--all", help="Detect on all time steps", action="store_true")
    parser.add_argument("--plot", help="Plot first time detection", action="store_true")
    parser.add_argument(
        "--level",
        help="index of the vertical level to use with 3D currents, negative values "
        "count from the end (e.g. -1 for the surface of CROCO files)",
        type=int,
    )


def main_eddies_detect(parser, args):
    logger = logging.getLogger(__name__)
    _load_meta(args, logger)
    ds = _open_datasets(args, logger)

    # A scalar time coordinate (single date file) is not a time dimension
    time = smeta.get_time(ds)
    has_time_dim = time is not None and time.name in ds.dims
    if args.all and not has_time_dim:
        parser.error("--all requires a time dimension in the input file")
    if has_time_dim:
        if not args.all:
            logger.warning("Selecting the first time step")
            ds = ds.isel({time.name: 0})
        else:
            logger.warning("Performs detection at all times")

    # Get variables
    u, v, ssh = _get_uv_ssh(args, ds)

    # Select a vertical level: currents must be 2D (3D with time for --all)
    ndim = 3 if args.all else 2
    if args.level is not None and u.ndim > ndim:
        zdim = smeta.get_zdim(u)
        ds = ds.isel({zdim: args.level})
        logger.info(f"Using the vertical level {zdim}={args.level}")
        u, v, ssh = _get_uv_ssh(args, ds)
    elif args.level is not None:
        logger.warning("Currents have no vertical dimension: --level ignored")
    if u.ndim != ndim:
        parser.error(
            f"currents must have {ndim} dimensions, but {u.name} has dimensions {u.dims}: "
            "use --level to select a vertical level"
        )

    # Detect
    logger.debug("Starting detections")
    if args.all:
        eddies = seddies.EvolEddies2D.detect_eddies(
            ds,
            window_center=args.window_center,
            window_fit=args.window_fit,
            u=args.u_name if args.u_name else None,
            v=args.v_name if args.v_name else None,
            ssh=args.ssh_name if args.ssh_name else None,
            min_radius=args.min_radius,
            paral=args.parallel,
            nb_procs=args.nb_procs,
            ellipse_error=args.max_ellipse_error,
        )

    else:
        eddies = seddies.Eddies2D.detect_eddies(
            u,
            v,
            window_center=args.window_center,
            window_fit=args.window_fit,
            ssh=ssh,
            min_radius=args.min_radius,
            paral=args.parallel,
            nb_procs=args.nb_procs,
            ellipse_error=args.max_ellipse_error,
        )

    logger.info("Detections finished")

    # Save
    logger.debug("Saving detections to netcdf")
    eddies.to_netcdf(args.to_netcdf)
    logger.info(f"Detections saved to: {args.to_netcdf}")

    # Plot
    if args.plot:
        logger.debug("Plotting detections")
        fig, ax = splot.create_map(smeta.get_lon(u), smeta.get_lat(u), figsize=(8, 5))
        if ssh is not None:
            ssh_plot = ssh.isel({time.name: 0}) if args.all else ssh
            ssh_plot.plot(
                x=smeta.get_lon(ssh_plot).name,
                y=smeta.get_lat(ssh_plot).name,
                ax=ax,
                transform=splot.pcarr,
                add_colorbar=False,
                cmap="Spectral_r",
                alpha=0.6,
            )

        if args.all:
            plt.quiver(
                smeta.get_lon(u),
                smeta.get_lat(u),
                u[0].values,
                v[0].values,
                transform=splot.pcarr,
            )
            for eddy in eddies.eddies[0].eddies:
                eddy.plot(transform=splot.pcarr, lw=1)
        else:
            plt.quiver(
                smeta.get_lon(u).values,
                smeta.get_lat(u).values,
                u.values,
                v.values,
                transform=splot.pcarr,
            )
            for eddy in eddies.eddies:
                eddy.plot(transform=splot.pcarr, lw=1)
        plt.title(f"w_center {args.window_center} km, w_fit {args.window_fit}km, min_rad {args.min_radius}km")
        plt.tight_layout()
        plt.savefig(args.to_figure)
        logger.info(f"Detections plot saved to: {args.to_figure}")


# %% eddies track


def add_parser_eddies_track(subparsers):
    parser_eddies_track = subparsers.add_parser(
        "track",
        help="detect and track eddies",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_arguments_eddies_track(parser_eddies_track)
    parser_eddies_track.set_defaults(func=main_eddies_track)
    return parser_eddies_track


def add_arguments_eddies_track(parser):
    parser.add_argument("nc_data_file", help="input netcdf data file", nargs="+")
    _add_detection_args(parser)
    _add_output_args(parser, "eddies.track.nc", "eddies.track.png")
    _add_meta_args(parser)
    _add_tracking_args(parser)
    parser.add_argument(
        "--update",
        help="Update tracking based on the already tracked file",
        nargs=1,
        type=str,
    )
    parser.add_argument("--plot", help="Plot first time detection", action="store_true")


def _eddies_track(parser, args, logger, ds):
    # Detect
    logger.debug("Starting detections")
    eddies = seddies.EvolEddies2D.detect_eddies(
        ds,
        window_center=args.window_center,
        window_fit=args.window_fit,
        u=args.u_name if args.u_name else None,
        v=args.v_name if args.v_name else None,
        ssh=args.ssh_name if args.ssh_name else None,
        min_radius=args.min_radius,
        paral=args.parallel,
        nb_procs=args.nb_procs,
        ellipse_error=args.max_ellipse_error,
    )
    logger.info("Detections finished")

    # track
    logger.debug("Starting tracking")
    tracks = strack.track_eddies(eddies, args.nbackward, C=args.drift_speed)
    logger.info("tracking finished")

    # Save
    logger.debug("Saving tracking to netcdf")
    tracks.to_netcdf(args.to_netcdf)
    logger.info(f"Detections saved to: {args.to_netcdf}")
    return eddies, tracks


def _eddies_update(parser, args, logger, ds):
    time = smeta.get_time(ds)
    if time is not None:
        logger.warning("Selecting the last time step")

    ds_last = ds.isel({time.name: -1})
    u, v, ssh = _get_uv_ssh(args, ds_last)

    logger.debug("Starting detection at last day")
    logger.debug(f"U velocity shape: {u.shape}, range: [{u.min().values:.3f}, {u.max().values:.3f}]")
    new_eddies = seddies.Eddies2D.detect_eddies(
        u,
        v,
        window_center=args.window_center,
        window_fit=args.window_fit,
        ssh=ssh,
        min_radius=args.min_radius,
        paral=args.parallel,
        nb_procs=args.nb_procs,
        ellipse_error=args.max_ellipse_error,
    )
    logger.info("Detections finished")

    # load past tracks
    logger.debug("Loading already tracked file")
    ds_track = xr.open_dataset(args.update[0])
    # update
    tracks_refresh = strack.update_tracks(ds_track, new_eddies, args.nbackward, C=args.drift_speed)
    logger.debug("Update the track finished")

    # Save
    logger.debug("Saving tracking to netcdf")
    tracks_refresh.to_netcdf(args.to_netcdf)
    logger.info(f"Detections saved to: {args.to_netcdf}")
    return new_eddies, tracks_refresh


def main_eddies_track(parser, args):
    logger = logging.getLogger(__name__)
    _load_meta(args, logger)
    ds = _open_datasets(args, logger)

    # time range
    time = smeta.get_time(ds)
    if args.begin_date or args.end_date:
        begin = args.begin_date if args.begin_date else time.values[0]
        end = args.end_date if args.end_date else time.values[-1]
        logger.info(f"Time range: {begin} to {end}")
        ds = ds.sel({time.name: slice(begin, end)})

    if args.update:
        eddies, tracks = _eddies_update(parser, args, logger, ds)
    else:
        eddies, tracks = _eddies_track(parser, args, logger, ds)

    # Plot
    if args.plot:
        logger.debug("Plotting detections")
        ds = ds.isel({time.name: -1})
        u, v, _ = _get_uv_ssh(args, ds)
        fig, ax = splot.create_map(smeta.get_lon(u), smeta.get_lat(u), figsize=(8, 5))
        ds.adt.plot(
            ax=ax,
            transform=splot.pcarr,
            add_colorbar=False,
            cmap="Spectral_r",
            alpha=0.6,
        )
        plt.quiver(
            smeta.get_lon(u),
            smeta.get_lat(u),
            u.values,
            v.values,
            transform=splot.pcarr,
        )

        if args.update:
            for eddy in eddies.eddies:
                eddy.plot(transform=splot.pcarr, lw=1)
                plt.text(
                    eddy.glon,
                    eddy.glat,
                    eddy.track_id,
                    c="w",
                    transform=splot.pcarr,
                )
                track = tracks.track_eddies[eddy.track_id]
                lon, lat = [], []
                for e in track.eddies:
                    lon.append(e.lon)
                    lat.append(e.lat)
                plt.plot(lon, lat, transform=splot.pcarr, c="gray", linewidth=2)

        else:
            for eddy in eddies.eddies[-1].eddies:
                eddy.plot(transform=splot.pcarr, lw=1)
                plt.text(
                    eddy.glon,
                    eddy.glat,
                    eddy.track_id,
                    c="w",
                    transform=splot.pcarr,
                )
                track = tracks.track_eddies[eddy.track_id]
                lon, lat = [], []
                for e in track.eddies:
                    lon.append(e.lon)
                    lat.append(e.lat)
                plt.plot(lon, lat, transform=splot.pcarr, c="gray", linewidth=2)

        plt.title(f"w_center {args.window_center} km, w_fit {args.window_fit}km, min_rad {args.min_radius}km")
        plt.tight_layout()
        plt.savefig(args.to_figure)
        logger.info(f"Detections plot saved to: {args.to_figure}")


# %% eddies track-detected


def add_parser_eddies_track_detected(subparsers):
    parser_eddies_track_detected = subparsers.add_parser(
        "track-detected",
        help="track already detected eddies",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_arguments_eddies_track_detected(parser_eddies_track_detected)
    parser_eddies_track_detected.set_defaults(func=main_eddies_track_detected)
    return parser_eddies_track_detected


def add_arguments_eddies_track_detected(parser):
    parser.add_argument("nc_data_files", help="list of detected netcdf file", nargs="+")
    parser.add_argument(
        "--max-ellipse-error",
        help="maximal ellipse relative error (<1)",
        default=0.05,
        type=float,
    )
    parser.add_argument(
        "--without-ssh",
        help="do not use dataset ssh to compute contours",
        action="store_true",
    )
    _add_output_args(parser, "eddies.track.nc")
    _add_tracking_args(parser)


def _eddies_track_detected(parser, args, logger, dss):
    # Detect
    logger.debug("Merge detected files")
    eddies = seddies.EvolEddies2D.merge_ds(dss)
    logger.info("Merge finished")

    # track
    logger.debug("Starting tracking")
    tracks = strack.track_eddies(eddies, args.nbackward, C=args.drift_speed)
    logger.info("tracking finished")

    # Save
    logger.debug("Saving tracking to netcdf")
    tracks.to_netcdf(args.to_netcdf)
    logger.info(f"Detections saved to: {args.to_netcdf}")
    return eddies, tracks


def main_eddies_track_detected(parser, args):
    logger = logging.getLogger(__name__)

    # Open files
    dss = [xr.open_dataset(f) for f in args.nc_data_files]
    eddies, tracks = _eddies_track_detected(parser, args, logger, dss)


# %% Eddies diags


def add_parser_eddies_diags(subparsers):
    parser_eddies_diags = subparsers.add_parser(
        "diags",
        help="makes diags on already tracked/detected files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_arguments_eddies_diags(parser_eddies_diags)
    parser_eddies_diags.set_defaults(func=main_eddies_diags)
    return parser_eddies_diags


def add_arguments_eddies_diags(parser):
    parser.add_argument(
        "nc_data_files",
        help="input netcdf 3d data and already tracked eddies files",
        nargs=2,
        type=str,
    )
    parser.add_argument(
        "--rfactor",
        help="distance in radius to search outside profiles (>1)",
        default=1.2,
        type=float,
    )
    _add_output_args(parser, "eddies.diags.nc", "diags.png")
    parser.add_argument(
        "-d",
        "--date",
        help="date (yyyy-mm-dd), the nearest date of the data file is used. "
        "Default: last date of the data file",
        type=str,
    )
    acoustic = parser.add_mutually_exclusive_group()
    acoustic.add_argument(
        "--acoustic-shoot",
        help="Acoustic impact diag from shoot duct computation",
        action="store_true",
    )
    acoustic.add_argument(
        "--acoustic-sofar",
        help="Acoustic impact diag from sofar outputs. "
        "Sofar features output is expected as input netcdf 3d data",
        action="store_true",
    )
    parser.add_argument("--density", help="Density anomaly diag", action="store_true")
    _add_meta_args(parser)


def _sel_eddies(eddies, date):
    ind_time = np.where(
        (eddies.time.values >= np.datetime64(date))
        & (eddies.time.values < np.datetime64(date) + np.timedelta64(1, "D"))
    )[0]
    eddies = eddies.isel(obs=ind_time)
    return eddies


def main_eddies_diags(parser, args):
    import cmocean  # noqa: F401, optional dependency registering the "cmo." colormaps
    import gsw  # optional dependency

    logger = logging.getLogger(__name__)
    _load_meta(args, logger)

    # Open files
    ds_eddies = xr.open_dataset(args.nc_data_files[1])
    ds_3d = xr.open_mfdataset(args.nc_data_files[0])

    # Compute the sound celerity
    if not hasattr(ds_3d, "cs") and args.acoustic_shoot:
        ct = gsw.conversions.CT_from_pt(smeta.get_salt(ds_3d), smeta.get_temp(ds_3d))
        pres = gsw.conversions.p_from_z(smeta.get_depth(ds_3d), smeta.get_lat(ds_3d))
        ds_3d["cs"] = gsw.density.sound_speed(ds_3d.salt, ct, pres)

    # Select the date in the data file: a scalar time coordinate (single date file)
    # is not a time dimension and needs no selection
    time = smeta.get_time(ds_3d, errors="ignore")
    date = None
    if time is not None and time.name in ds_3d.dims:
        if args.date:
            ds_3d = ds_3d.sel({time.name: np.datetime64(args.date)}, method="nearest")
        else:
            logger.info("Selecting the last date")
            ds_3d = ds_3d.isel({time.name: -1})
        date = ds_3d[time.name].values
    elif time is not None:
        date = time.values
        if args.date:
            logger.warning(f"Single date data file: --date ignored, using {date}")
    elif args.date:
        logger.warning("No time in the data file: --date only selects the eddies")
        date = np.datetime64(args.date)

    # Select the same day in the eddies file
    if date is not None and "time" in ds_eddies:
        date = np.datetime64(date, "D")
        logger.info(f"Selecting the eddies of {date}")
        ds_eddies = _sel_eddies(ds_eddies, date)
        if ds_eddies.sizes.get("obs", 0) == 0:
            parser.error(f"No eddies found at {date} in {args.nc_data_files[1]}")

    # eddies reconstruction
    eddies_r = seddies.Eddies2D.reconstruct(ds_eddies)

    if args.density:
        logger.warning("Density diagnostics not yet implemented")

    if args.acoustic_shoot or args.acoustic_sofar:
        if args.acoustic_shoot:
            # anomaly construction
            shydrology.compute_anomalies(eddies_r, ds_3d.cs, r_factor=args.rfactor)

            # acoustic points
            sacoustic.acoustic_points(eddies_r)
            background = smeta.get_ssh(ds_3d, errors="ignore")
            title = "SSH"

        else:
            ssofar.acoustic_points_sofar(eddies_r, ds_3d, r_factor=args.rfactor)
            background = ds_3d["z_sld"] if "z_sld" in ds_3d else None
            title = "Surface duct thickness"

        # Save
        logger.debug("Saving diagnostics to netcdf")
        eddies_r.to_netcdf(args.to_netcdf)
        logger.info(f"Diagnostics saved to: {args.to_netcdf}")

        # plot
        fig, ax = splot.create_map(smeta.get_lon(ds_3d), smeta.get_lat(ds_3d), figsize=(8, 5))
        if background is not None:
            background.plot(
                x=smeta.get_lon(background).name,
                y=smeta.get_lat(background).name,
                cmap="cmo.dense",
                ax=ax,
                add_colorbar=False,
                transform=splot.pcarr,
            )

        colors = ["k", "#009E73", "#E69F00"]
        labels = ["peu impactant", "impactant", "très impactant"]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm([0, 1, 2, 3], cmap.N)

        for eddy in eddies_r.eddies:

            eddy.plot_previ(transform=splot.pcarr, lw=1)
            cmb = ax.scatter(
                eddy.ellipse.lon,
                eddy.ellipse.lat,
                s=50,
                marker="o",
                c=eddy.acoustic_impact,
                cmap=cmap,
                norm=norm,
                transform=splot.pcarr,
            )

        cbar = plt.colorbar(cmb, ticks=[0.5, 1.5, 2.5])
        cbar.ax.set_yticklabels(labels)
        for label in cbar.ax.get_yticklabels():
            label.set_rotation(-90)
            label.set_va("center")
        plt.title(title)
        plt.tight_layout()

        plt.savefig(args.to_figure)
        logger.info(f"Diagnostics plot saved to: {args.to_figure}")
