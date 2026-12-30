"""Entry point for building a syntehtic model."""

import argparse
import datetime
import os
import shutil
import sys
import numpy as np
from numpy.random import default_rng
import matplotlib.pyplot as plt

from datagenerator._fsutil import chmod_recursive
from datagenerator.Closures import Closures
from datagenerator.Faults import Faults
from datagenerator.Geomodels import Geomodel
from datagenerator.Horizons import build_unfaulted_depth_maps, create_facies_array
from datagenerator.Parameters import Parameters
from datagenerator.Seismic import SeismicVolume
from datagenerator.log import setup_logging
from datagenerator.output_writer import (
    build_run_metadata,
    stamp_run_metadata,
    write_volume_to_zarr,
)
from datagenerator.util import plot_3D_closure_plot


def build_model(user_json: str, run_id, test_mode: int = None, rpm_factors=None, seed=None):
    """Build model from config file."""
    # Set up model parameters
    p = Parameters(user_json, runid=run_id, test_mode=test_mode)
    p.setup_model(rpm_factors=rpm_factors, seed=seed)

    p.setup_model_store()
    # Build un-faulted depth maps and facies array
    depth_maps, onlap_list, fan_list, fan_thicknesses = build_unfaulted_depth_maps(p)
    facies = create_facies_array(p, depth_maps, onlap_list, fan_list)

    # Build un-faulted geological models
    geo_models = Geomodel(p, depth_maps, onlap_list, facies)
    geo_models.build_unfaulted_geomodels()

    # Build Faults
    f = Faults(p, depth_maps, onlap_list, geo_models, fan_list, fan_thicknesses)
    # Apply faults to depth maps and age volume, and output faulted files
    f.apply_faulting_to_geomodels_and_depth_maps()
    # Build faulted lithology, net_to_gross and depth and randomised models
    f.build_faulted_property_geomodels(facies)

    # Write final geology outputs as zarr stores
    geology_dir = os.path.join(p.work_subfolder, "geology")
    os.makedirs(geology_dir, exist_ok=True)
    write_volume_to_zarr(
        f.faulted_age_volume[:],
        os.path.join(geology_dir, "geologic_age.zarr"),
        name="age",
        dims=("inline", "crossline", "time"),
    )
    write_volume_to_zarr(
        f.faulted_lithology[:],
        os.path.join(geology_dir, "faulted_lithology.zarr"),
        name="lithology",
        dims=("inline", "crossline", "time"),
    )
    horizons_dir = os.path.join(p.work_subfolder, "horizons")
    os.makedirs(horizons_dir, exist_ok=True)
    write_volume_to_zarr(
        f.faulted_depth_maps,
        os.path.join(horizons_dir, "depth_maps.zarr"),
        name="depth",
        dims=("inline", "crossline", "horizon"),
    )

    # Create closures, remove false closures and and output closures
    closures = Closures(p, f, facies, onlap_list)
    closures.create_closures()
    closures.write_closure_volumes_to_zarr()

    # Create 3D qc plot
    if p.qc_plots:
        try:
            plot_3D_closure_plot(p, closures)
        except ValueError:
            p.write_to_logfile("3D Closure Plotting Failed")

    # Create Rho, Vp, Vs volumes, apply Zoeppritz and write seismic volumes to disk
    seismic = SeismicVolume(p, f, closures)
    seismic.build_elastic_properties("inv_vel")
    seismic.build_seismic_volumes()
    seismic.join_gather_write()

    if seismic.d2t is not None:
        # Labels and geology written before the seismic step are still on the depth axis.
        from datagenerator.depth_to_time import convert_stores_to_time

        conversion = convert_stores_to_time(p.work_subfolder, seismic.d2t)
        write_volume_to_zarr(
            seismic.horizon_samples(), os.path.join(p.work_subfolder, "horizons", "twt_maps.zarr"),
            name="twt_samples", dims=("inline", "crossline", "horizon"),
            attrs={"vertical_domain": "twt", "sample_rate_ms": p.digi, "units": "samples of sample_rate_ms"},
        )
        write_volume_to_zarr(
            seismic.d2t.bottom_twt_ms, os.path.join(p.work_subfolder, "seismic", "model_bottom_twt_ms.zarr"),
            name="twt_ms", dims=("inline", "crossline"),
            attrs={"vertical_domain": "twt",
                   "description": "TWT of the base of the depth model; deeper time samples hold no geology"},
        )
        p.write_to_logfile(
            f"depth-to-time: {len(conversion['converted'])} stores converted, "
            f"left in depth: {conversion['left_in_depth']}",
            mainkey="model_parameters", subkey="model_bottom_twt_ms_min",
            val=float(seismic.d2t.bottom_twt_ms.min()),
        )

    elapsed_time = datetime.datetime.now() - p.start_time
    print("\n\n\n...elapsed time is {}".format(elapsed_time))
    p.write_to_logfile(
        f"elapsed_time: {elapsed_time}\n",
        mainkey="model_parameters",
        subkey="elapsed_time",
        val=elapsed_time,
    )
    p.write_sqldict_to_logfile(f"{p.work_subfolder}/sql_log.txt")
    p.write_sqldict_to_db()

    # Record the seed, config and versions in every output store's attrs
    # (attrs only; array data is untouched).
    stamp_run_metadata(
        p.work_subfolder,
        build_run_metadata(
            p,
            run_args={
                "config_file": user_json,
                "run_id": run_id,
                "test_mode": test_mode,
                "seed": seed,
                "rpm_factors": rpm_factors,
            },
        ),
        extra_stores=[getattr(p, "gather_store_path", None)],
    )

    # Cleanup
    if getattr(p, 'cleanup_intermediates', True):
        shutil.rmtree(p.temp_folder, ignore_errors=True)
    # Make the run folder usable by collaborators (was `chmod -R 777` via a shell)
    chmod_recursive(p.work_subfolder)

    # Change back to original directory for next run
    os.chdir(p.current_dir)

    plt.close("all")

    return p.work_subfolder


def default_rpm_factors(seed=None) -> dict:
    """RPM factors for one run (the draws ``main.py`` has always made).

    The layer/RP shift draws are seeded from ``seed`` so that ``--seed N``
    always produces the same layershiftsamples / RPshiftsamples.
    """
    _run_rng = default_rng(seed if seed is not None else None)
    # Apply randomisation to the rock properties
    factor_dict = dict()
    factor_dict["layershiftsamples"] = int(_run_rng.triangular(35, 75, 125))
    factor_dict["RPshiftsamples"] = int(_run_rng.triangular(5, 11, 20))
    factor_dict["shalerho_factor"] = 1.0
    factor_dict["shalevp_factor"] = 1.0
    factor_dict["shalevs_factor"] = 1.0
    factor_dict["sandrho_factor"] = 1.0
    factor_dict["sandvp_factor"] = 1.0
    factor_dict["sandvs_factor"] = 1.0
    # Amplitude scaling factors for n, m ,f volumes
    factor_dict["nearfactor"] = 1.0
    factor_dict["midfactor"] = 1.0
    factor_dict["farfactor"] = 1.0
    return factor_dict


def run_builds(config_file, num_runs=1, run_id=None, test_mode=None, seed=None):
    """Build ``num_runs`` models from ``config_file`` (fresh RPM factors per run)."""
    for _ in range(num_runs):
        build_model(
            config_file, run_id, test_mode, rpm_factors=default_rpm_factors(seed), seed=seed
        )


_RECIPE_ARGS = ("recipe", "preview_only", "yes")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-t",
        "--test_mode",
        help="Run in testing mode, number will g",
        default=None,
        type=int,
    )
    parser.add_argument(
        "-c", "--config_file",
        help="Provide model parameter file (required unless --recipe is given)",
    )
    parser.add_argument(
        "-n", "--num_runs", help="Number of models to create", default=1, type=int
    )
    # ``--r`` was the unique prefix of ``--run_id`` before ``--recipe`` was
    # added; register it explicitly (exact matches win over prefixes) so
    # existing ``--r X`` invocations keep working instead of being ambiguous.
    parser.add_argument("-r", "--run_id", "--r", help="Run ID", default=None)
    parser.add_argument("-s", "--seed", help="Random seed for reproducibility", default=None, type=int)
    # Opt-in recipe entry point (datagenerator/recipe). Without --recipe these
    # do nothing and the -c path is exactly the legacy one.
    parser.add_argument(
        "--recipe", default=None,
        help="Recipe YAML (alternative to -c): resolved onto its reference config, "
             "plan printed, then built after confirmation. -s overrides the recipe seed.",
    )
    parser.add_argument(
        "--preview_only", action="store_true", default=False,
        help="With --recipe: print the plan and exit without building.",
    )
    parser.add_argument(
        "--yes", action="store_true", default=False,
        help="With --recipe: skip the confirmation prompt (or set SYNTHOSEIS_ASSUME_YES=1).",
    )
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.recipe is None:
        if args.config_file is None:
            # Same message and exit status (2) as the former required=True.
            parser.error("the following arguments are required: -c/--config_file")
        if args.preview_only or args.yes:
            parser.error("--preview_only and --yes need --recipe")
    elif args.config_file is not None:
        parser.error("--recipe and -c/--config_file cannot be combined")
    return args


def main(argv=None) -> int:
    setup_logging()
    args = parse_args(argv)

    # Print args (the recipe arguments only when a recipe is used, so the
    # legacy -c output is unchanged)
    print("Input arguments used:")
    for arg in vars(args):
        if args.recipe is None and arg in _RECIPE_ARGS:
            continue
        print(f"\t* {arg}: {getattr(args, arg)}")

    if args.recipe is not None:
        from datagenerator.recipe.cli import run as run_recipe

        return run_recipe(args, run_builds)

    run_builds(args.config_file, args.num_runs, args.run_id, args.test_mode, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
