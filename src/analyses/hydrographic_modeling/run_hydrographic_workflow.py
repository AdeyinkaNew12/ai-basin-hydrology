"""Reproduce multivariable hydrographic associations."""

import argparse
import os
import subprocess
import sys

from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def run_script(filename, *arguments):
    print("\nRunning:", filename, flush=True)

    subprocess.run(
        [
            sys.executable,
            "-u",
            str(HERE / filename),
            *map(str, arguments)
        ],
        cwd=ROOT,
        check=True
    )


def main():

    parser = argparse.ArgumentParser(
        description="Run multivariable hydrographic modeling."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(
            os.environ.get(
                "AI_BASIN_DATA_ROOT",
                ROOT / "data/external"
            )
        )
    )

    parser.add_argument(
        "--proximity-dir",
        type=Path,
        default=ROOT / "data/processed/water_proximity_ord5"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "final_results/hydrographic_modeling"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument("--input-dir", type=Path)
    group.add_argument("--anthropogenic-file", type=Path)

    parser.add_argument("--random-dir", type=Path)

    args = parser.parse_args()

    data = args.data_root.resolve()
    proximity = args.proximity_dir.resolve()
    groundwater = data / "Groundwater"

    run_dir = (
        args.output_dir.resolve()
        / datetime.now().strftime("workflow_%Y%m%d_%H%M%S_%f")
    )

    run_dir.mkdir(parents=True, exist_ok=False)

    if args.input_dir is not None:

        model_inputs = args.input_dir.resolve()

    else:

        if args.anthropogenic_file is not None:

            anthropogenic = args.anthropogenic_file.resolve()

        else:

            if args.random_dir is not None:

                random_dir = args.random_dir.resolve()

            else:

                random_dir = run_dir / "matched_random_coordinates"

                run_script(
                    "recover_matched_random_coordinates.py",
                    "--proximity-dir", proximity,
                    "--output-dir", random_dir,
                    "--basin-file",
                    groundwater / "hybas_na_lev08_v1c.shp",
                    "--river-file",
                    groundwater / "HydroRIVERS_v10_na.shp",
                    "--lake-file",
                    groundwater / (
                        "HydroLAKES_polys_v10_shp/"
                        "HydroLAKES_polys_v10.shp"
                    ),
                    "--coast-file",
                    groundwater / "ne_10m_coastline.shp"
                )

            extraction_dir = run_dir / "anthropogenic_variables"

            run_script(
                "extract_anthropogenic_variables.py",
                "--proximity-dir", proximity,
                "--random-dir", random_dir,
                "--output-dir", extraction_dir,
                "--worldpop",
                data / "WorldPop/usa_ppp_2020.tif",
                "--nlcd",
                data / "NLCD/Annual_NLCD_LndCov_2020_CU_C1V1.tif",
                "--conus",
                data / "WaterProject/cb_2024_us_state_500k.shp",
                "--radius", 1000,
                "--batch-size", 2000
            )

            anthropogenic = (
                extraction_dir
                / "national_anthropogenic_variables_1000m.csv"
            )

        if not anthropogenic.is_file():
            raise FileNotFoundError(anthropogenic)

        model_inputs = run_dir / "analytical_inputs"

        run_script(
            "prepare_hydrographic_inputs.py",
            "--anthropogenic-file", anthropogenic,
            "--proximity-dir", proximity,
            "--level8-file",
            groundwater / "hybas_na_lev08_v1c.shp",
            "--level6-file",
            groundwater / (
                "hybas_na_lev01-12_v1c/"
                "hybas_na_lev06_v1c.shp"
            ),
            "--output-dir", model_inputs
        )

    run_script(
        "run_hydrographic_models.py",
        "--input-dir", model_inputs,
        "--output-dir", run_dir / "model_results"
    )

    print("\nHYDROGRAPHIC WORKFLOW COMPLETED")
    print("Results:", run_dir)


if __name__ == "__main__":
    main()
