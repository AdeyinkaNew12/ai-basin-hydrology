
import sys as _workflow_sys
from pathlib import Path as _WorkflowPath

_workflow_sys.path.insert(
    0, str(_WorkflowPath(__file__).resolve().parents[1])
)

from common_paths import (
    DEFAULT_BASE_DATA_ROOT as _DATA_ROOT,
    DEFAULT_BASE_OUTPUT_ROOT as _OUTPUT_ROOT,
    DEFAULT_CACHE_ROOT as _CACHE_ROOT,
    SUPPLY_ASSIGNMENTS_FILE as _SUPPLY_FILE,
)

_REPO_ROOT = _WorkflowPath(__file__).resolve().parents[2]

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

ROOT = _WorkflowPath(_DATA_ROOT)

AI_FILE = ROOT / "WaterProject/DC_CONUS_STRICT.csv"
USGS_FILE = ROOT / "Groundwater/usco2015v2.0.csv"
HUC_FILE = ROOT / "WaterProject/WBD_National_GPKG/WBD_National_GPKG.gpkg"
COUNTY_FILE = ROOT / "Groundwater/tl_2019_us_county.shp"

OUT = _WorkflowPath(_OUTPUT_ROOT) / "huc8_water_withdrawals"
OUT.mkdir(parents=True, exist_ok=True)

SECTORS = {
    "Public supply": "PS-WFrTo",
    "Domestic": "DO-WFrTo",
    "Industrial": "IN-WFrTo",
    "Irrigation": "IR-WFrTo",
}

COLORS = {
    "Public supply": "#2166AC",
    "Domestic": "#67A9CF",
    "Industrial": "#F4A582",
    "Irrigation": "#B2182B",
}

print("Loading AI inventory...")
ai = pd.read_csv(AI_FILE)

assert len(ai) == 1383
assert ai[["Latitude", "Longitude"]].notna().all().all()
assert not ai.duplicated(["Latitude", "Longitude"]).any()

ai_gdf = gpd.GeoDataFrame(
    ai,
    geometry=gpd.points_from_xy(ai.Longitude, ai.Latitude),
    crs="EPSG:4326",
).to_crs("EPSG:5070")

print("Loading HUC8 boundaries...")
huc = gpd.read_file(
    HUC_FILE,
    layer="WBDHU8",
)[["huc8", "name", "geometry"]]

huc["huc8"] = huc["huc8"].astype(str).str.zfill(8)
huc = huc.to_crs("EPSG:5070")

print("Assigning AI locations to HUC8...")
matched = gpd.sjoin(
    ai_gdf,
    huc,
    how="left",
    predicate="within",
)

matched = matched.drop_duplicates(subset="site_id")

print("AI sites:", len(ai))
print("Matched:", matched["huc8"].notna().sum())
print("Unmatched:", matched["huc8"].isna().sum())

if matched["huc8"].isna().any():
    raise RuntimeError(
        "Some AI sites were not assigned to HUC8. "
        "Inspect unmatched locations before continuing."
    )

counts = (
    matched.groupby(["huc8", "name"])
    .size()
    .reset_index(name="ai_count")
)

counts.to_csv(OUT / "current_ai_huc8_counts.csv", index=False)

print("Loading USGS 2015 county withdrawals...")
usgs = pd.read_csv(
    USGS_FILE,
    header=1,
    dtype=str,
    low_memory=False,
)

usgs = usgs[usgs["YEAR"].eq("2015")].copy()
usgs["FIPS"] = usgs["FIPS"].str.zfill(5)

for col in SECTORS.values():
    usgs[col] = pd.to_numeric(
        usgs[col].replace({"--": np.nan, "": np.nan}),
        errors="coerce",
    )

print("Missing USGS values by sector:")
print(usgs[list(SECTORS.values())].isna().sum())

if usgs["FIPS"].duplicated().any():
    raise RuntimeError("Duplicate county FIPS in USGS file.")

print("Loading county boundaries...")
counties = gpd.read_file(
    COUNTY_FILE,
)[["GEOID", "geometry"]]

counties["GEOID"] = counties["GEOID"].astype(str).str.zfill(5)
counties = counties.to_crs("EPSG:5070")

counties = counties.merge(
    usgs[["FIPS"] + list(SECTORS.values())],
    left_on="GEOID",
    right_on="FIPS",
    how="left",
    validate="one_to_one",
)

print("Counties with matched USGS data:",
      counties["FIPS"].notna().sum())

# Restrict overlay to counties intersecting the HUC8 basins
# that contain AI data centers.
target_huc = huc[huc["huc8"].isin(counts["huc8"])].copy()

counties["county_area"] = counties.geometry.area

print("Calculating county-HUC8 intersections...")
overlay = gpd.overlay(
    counties,
    target_huc,
    how="intersection",
    keep_geom_type=False,
)

overlay["weight"] = (
    overlay.geometry.area / overlay["county_area"]
)

# Preserve missing values as missing rather than treating them
# as confirmed zero withdrawals.
for col in SECTORS.values():
    overlay[col + "_weighted"] = overlay[col] * overlay["weight"]

weighted_cols = [c + "_weighted" for c in SECTORS.values()]

water = (
    overlay.groupby(["huc8", "name"])[weighted_cols]
    .sum(min_count=1)
    .reset_index()
)

water = water.rename(
    columns={c + "_weighted": c for c in SECTORS.values()}
)

result = counts.merge(
    water,
    on=["huc8", "name"],
    how="left",
    validate="one_to_one",
)

# Exclude incomplete withdrawal profiles from the plotted subset.
result["complete_withdrawal_data"] = result[
    list(SECTORS.values())
].notna().all(axis=1)

result["selected_total_mgd"] = result[
    list(SECTORS.values())
].sum(axis=1, min_count=len(SECTORS))

for label, col in SECTORS.items():
    result[label + "_pct"] = (
        100 * result[col] / result["selected_total_mgd"]
    )

result = result.sort_values(
    ["ai_count", "huc8"],
    ascending=[False, True],
)

result.to_csv(
    OUT / "all_ai_huc8_sector_composition.csv",
    index=False,
)

top = result.head(15).copy()

if (
    not top["complete_withdrawal_data"].all()
    or (top["selected_total_mgd"] <= 0).any()
):
    raise RuntimeError(
        "Top 15 include incomplete or zero withdrawal profiles. "
        "Inspect the output table before plotting."
    )

top.to_csv(
    OUT / "top15_ai_huc8_sector_composition.csv",
    index=False,
)

print("\nTOP 15 CURRENT AI HUC8 WATERSHEDS")
print(
    top[["huc8", "name", "ai_count", "selected_total_mgd"]]
    .to_string(index=False)
)

print("\nGenerating Figure 6...")

plot = top.iloc[::-1].copy()
labels = [
    f"{name} ({count})"
    for name, count in zip(plot["name"], plot["ai_count"])
]

fig, ax = plt.subplots(figsize=(10, 7.5))
left = np.zeros(len(plot))

for label in SECTORS:
    values = plot[label + "_pct"].to_numpy()

    ax.barh(
        labels,
        values,
        left=left,
        label=label,
        color=COLORS[label],
        height=0.72,
    )

    left += values

ax.set_xlim(0, 100)
ax.set_xlabel("Share of selected freshwater withdrawals, 2015 (%)")
ax.set_ylabel("HUC8 watershed (AI site count)")
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.10),
    ncol=4,
    frameon=False,
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    OUT / "Figure_7_Freshwater_Withdrawal_Composition.png",
    dpi=600,
    bbox_inches="tight",
)

fig.savefig(
    OUT / "Figure_7_Freshwater_Withdrawal_Composition.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("\nFIGURE 6 COMPLETE")
print("Results saved to:", OUT)
