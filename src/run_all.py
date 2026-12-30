#!/usr/bin/env python3
"""Run the primary and supporting research workflows."""

import argparse
import os
import subprocess
import sys

from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
ANALYSIS_DIR = SRC_DIR / "analyses"

ANALYSES = {
    "distance_analysis":
        "figure1_distance_analysis.py",
    "huc2_facility_distribution":
        "figure2_huc2_facility_distribution.py",

    "public_supply_source_composition":
        "figure3_public_supply_source_composition.py",

    "water_distance_ecdf":
        "figure4_water_distance_ecdf.py",

    "hydrographic_modeling":
        "figure5_hydrographic_associations.py",

    "hydrologic_regimes":
        "figure6_hydrologic_regimes.py",

    "water_stress_analysis":
        "figure7_water_stress_analysis.py"
}

SUPPORTING_ANALYSES = {
    "huc2_regional_comparisons":
        "huc2_regional_comparisons.py",

    "huc8_water_withdrawals":
        "huc8_water_withdrawals.py"
}

ALL_ANALYSES = {
    **ANALYSES,
    **SUPPORTING_ANALYSES
}


def run_analysis(name, args):

    script = ANALYSIS_DIR / ALL_ANALYSES[name]

    if not script.is_file():
        raise FileNotFoundError(script)

    command = [
        sys.executable,
        "-u",
        str(script)
    ]

    if name == "hydrographic_modeling":

        command.extend([
            "--data-root",
            str(args.data_root),

            "--output-dir",
            str(args.output_root / "hydrographic_modeling")
        ])

        if args.hydrographic_input_dir:

            command.extend([
                "--input-dir",
                str(args.hydrographic_input_dir.resolve())
            ])

        if args.hydrographic_anthropogenic_file:

            command.extend([
                "--anthropogenic-file",
                str(args.hydrographic_anthropogenic_file.resolve())
            ])

    env = os.environ.copy()

    env["AI_BASIN_DATA_ROOT"] = str(args.data_root)
    env["AI_BASIN_OUTPUT_ROOT"] = str(args.output_root)

    print("\n" + "=" * 70, flush=True)
    print("Running analysis:", name, flush=True)
    print("=" * 70, flush=True)

    subprocess.run(
        command,
        check=True,
        cwd=ROOT,
        env=env
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run hydrographic, hydrologic, "
            "and water resource analyses."
        )
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--analysis",
        choices=ALL_ANALYSES
    )

    group.add_argument(
        "--supporting",
        action="store_true"
    )

    group.add_argument(
        "--all",
        action="store_true"
    )

    group.add_argument(
        "--list",
        action="store_true"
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
        "--output-root",
        type=Path,
        default=Path(
            os.environ.get(
                "AI_BASIN_OUTPUT_ROOT",
                ROOT / "final_results"
            )
        )
    )

    inputs = parser.add_mutually_exclusive_group()

    inputs.add_argument(
        "--hydrographic-input-dir",
        type=Path
    )

    inputs.add_argument(
        "--hydrographic-anthropogenic-file",
        type=Path
    )

    from local_config import parse_configured_args

    args = parse_configured_args(parser)

    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()

    if args.list:

        print("PRIMARY MANUSCRIPT ANALYSES")

        for number, (name, script) in enumerate(
            ANALYSES.items(), start=1
        ):
            print(f"Figure {number}: {name}")
            print(f"  {script}")

        print("\nSUPPORTING ANALYSES")

        for name in SUPPORTING_ANALYSES:
            print(name)

        return

    if args.analysis:
        selected = [args.analysis]

    elif args.supporting:
        selected = SUPPORTING_ANALYSES

    elif args.all:
        selected = ALL_ANALYSES

    else:
        selected = ANALYSES

    for name in selected:
        run_analysis(name, args)

    print("\nAll selected analyses completed successfully.")


if __name__ == "__main__":
    main()
