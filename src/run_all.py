#!/usr/bin/env python3

import argparse
import subprocess
import sys
from pathlib import Path


SRC_DIR = Path(__file__).parent
ANALYSIS_DIR = SRC_DIR / "analyses"


ANALYSES = {
    "huc2_facility_distribution":
        "figure1_huc2_facility_distribution.py",

    "water_distance_ecdf":
        "figure2_water_distance_ecdf.py",

    "hydrologic_regimes":
        "figure3_hydrologic_regimes.py",

    "water_stress_analysis": "figure4_water_stress_analysis.py",

    "public_supply_source_composition":
        "figure5_public_supply_source_composition.py",
}


SUPPORTING_ANALYSES = {
    "huc8_water_withdrawals":
        "huc8_water_withdrawals.py",

    "huc2_regional_comparisons":
        "huc2_regional_comparisons.py",
}


ALL_ANALYSES = {
    **ANALYSES,
    **SUPPORTING_ANALYSES,
}


def run_analysis(name):

    scripts = ALL_ANALYSES[name]

    if isinstance(scripts, str):
        scripts = (scripts,)

    print("\n" + "=" * 70, flush=True)
    print(f"Running analysis: {name}", flush=True)
    print("=" * 70, flush=True)

    for filename in scripts:

        script = ANALYSIS_DIR / filename

        if not script.exists():
            raise FileNotFoundError(
                f"Missing analysis script: {script}"
            )

        print(f"Executing: {filename}", flush=True)

        subprocess.run(
            [sys.executable, str(script)],
            check=True
        )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run reproducible hydrographic and "
            "hydrologic analyses."
        )
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--analysis",
        choices=ALL_ANALYSES.keys(),
        help="Run a single analysis."
    )

    group.add_argument(
        "--supporting",
        action="store_true",
        help="Run supporting analyses only."
    )

    group.add_argument(
        "--all",
        action="store_true",
        help="Run primary and supporting analyses."
    )

    args = parser.parse_args()

    if args.analysis:
        run_analysis(args.analysis)

    elif args.supporting:
        for name in SUPPORTING_ANALYSES:
            run_analysis(name)

    elif args.all:
        for name in ALL_ANALYSES:
            run_analysis(name)

    else:
        for name in ANALYSES:
            run_analysis(name)

    print("\nAll selected analyses completed successfully.")


if __name__ == "__main__":
    main()
