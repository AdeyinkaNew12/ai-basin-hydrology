#!/usr/bin/env python3
"""Shared input and output paths for the research workflows."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BASE_DATA_ROOT = os.environ.get(
    "AI_BASIN_DATA_ROOT",
    str(ROOT / "data/external")
)

DEFAULT_BASE_OUTPUT_ROOT = os.environ.get(
    "AI_BASIN_OUTPUT_ROOT",
    str(ROOT / "final_results")
)

DATA_FOLDERS = {
    "groundwater": os.path.join(
        DEFAULT_BASE_DATA_ROOT, "Groundwater"
    ),

    "water_project": os.path.join(
        DEFAULT_BASE_DATA_ROOT, "WaterProject"
    ),

    "aqueduct_stress": os.path.join(
        DEFAULT_BASE_DATA_ROOT, "AqueductStress"
    ),

    "nwm_hydroregime": os.path.join(
        DEFAULT_BASE_DATA_ROOT, "NWM_HydroRegime"
    ),

    "stalling_nearest_water": os.path.join(
        DEFAULT_BASE_DATA_ROOT, "StallingNearestWater"
    ),

    "worldpop": os.path.join(
        DEFAULT_BASE_DATA_ROOT, "WorldPop"
    ),

    "nlcd": os.path.join(
        DEFAULT_BASE_DATA_ROOT, "NLCD"
    )
}


def output_folder(name: str) -> str:

    return os.path.join(
        DEFAULT_BASE_OUTPUT_ROOT,
        name
    )
