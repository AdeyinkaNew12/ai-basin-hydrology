import os

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from shapely.ops import nearest_points

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("AI_BASIN_DATA_ROOT", str(ROOT / "data/external")))
OUT = Path(os.environ.get("AI_BASIN_OUTPUT_ROOT", str(ROOT / "final_results"))) / "distance_analysis"
OUT.mkdir(parents=True, exist_ok=True)

CRS = "EPSG:5070"

# ============================================================
# VERIFIED MATCHED PAIR
# ============================================================

df = pd.read_csv(ROOT / "data/figure1_matched_pair.csv", float_precision="round_trip")

pair = df.loc[
    (df["sector"] == "AI")
    & (df["pair_id"] == "AI_231")
].copy()

assert len(pair) == 2
assert set(pair["group"]) == {"observed", "random"}

pair = pair.set_index("group").loc[
    ["observed", "random"]
].reset_index()

points = gpd.GeoDataFrame(
    pair,
    geometry=gpd.points_from_xy(
        pair["Longitude"],
        pair["Latitude"]
    ),
    crs="EPSG:4326"
).to_crs(CRS)

ai = points.geometry.iloc[0]
random = points.geometry.iloc[1]

# ============================================================
# HYDROBASINS LEVEL 8
# ============================================================

basin_file = sorted(
    DATA.rglob("hybas_na_lev08_v1c.shp")
)[0]

basins = gpd.read_file(basin_file).to_crs(CRS)

basin = basins.loc[
    basins["HYBAS_ID"] == 7080697750
].copy()

assert len(basin) == 1

polygon = basin.geometry.iloc[0]

assert polygon.covers(ai)
assert polygon.covers(random)

# ============================================================
# MAJOR RIVERS
# ============================================================

river_file = DATA / "Groundwater/HydroRIVERS_v10_na.shp"

if not river_file.exists():
    river_file = sorted(
        DATA.rglob("HydroRIVERS_v10_na.shp")
    )[0]

river_crs = gpd.read_file(
    river_file,
    rows=1
).crs

bbox = gpd.GeoSeries(
    [polygon.buffer(30000)],
    crs=CRS
).to_crs(river_crs).total_bounds

rivers = gpd.read_file(
    river_file,
    bbox=tuple(bbox)
)

rivers = rivers.loc[
    pd.to_numeric(
        rivers["ORD_STRA"],
        errors="coerce"
    ) >= 5
].to_crs(CRS)

# ============================================================
# DISTANCE VALIDATION
# ============================================================

def nearest_river(point):

    idx = rivers.geometry.distance(point).idxmin()

    target = nearest_points(
        point,
        rivers.loc[idx, "geometry"]
    )[1]

    return target, point.distance(target) / 1000

ai_target, ai_dist = nearest_river(ai)
random_target, random_dist = nearest_river(random)

np.testing.assert_allclose(
    [ai_dist, random_dist],
    points["dist_river_km"].to_numpy(),
    atol=1e-6,
    rtol=0
)

assert ai_dist < random_dist

# ============================================================
# FIGURE
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11
})

fig, ax = plt.subplots(
    figsize=(10, 7),
    facecolor="white"
)

basin.boundary.plot(
    ax=ax,
    color="#AAAAAA",
    linewidth=0.9,
    zorder=1
)

rivers.plot(
    ax=ax,
    color="#007F73",
    linewidth=1.8,
    zorder=2
)

ax.plot(
    [ai.x, ai_target.x],
    [ai.y, ai_target.y],
    color="#D7191C",
    linewidth=2.5,
    zorder=4
)

ax.plot(
    [random.x, random_target.x],
    [random.y, random_target.y],
    color="#444444",
    linewidth=2.5,
    zorder=4
)

ax.scatter(
    ai.x, ai.y,
    s=90,
    color="#1F78B4",
    edgecolor="white",
    linewidth=1,
    zorder=6
)

ax.scatter(
    random.x, random.y,
    s=80,
    marker="s",
    color="#777777",
    edgecolor="white",
    linewidth=1,
    zorder=6
)

for point, target, distance, color, offset, alignment in [

    (
        ai, ai_target, ai_dist,
        "#D7191C", (-10, 0), "right"
    ),

    (
        random, random_target, random_dist,
        "#444444", (10, 0), "left"
    )

]:

    ax.annotate(
        f"{distance:.2f} km",
        xy=(
            (point.x + target.x) / 2,
            (point.y + target.y) / 2
        ),
        xytext=offset,
        textcoords="offset points",
        ha=alignment,
        va="center",
        fontsize=12,
        fontweight="bold",
        color=color,
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            pad=1
        ),
        zorder=8
    )

# ============================================================
# MAP EXTENT
# ============================================================

xmin, ymin, xmax, ymax = polygon.bounds

xmin = min(xmin, ai_target.x, random_target.x)
xmax = max(xmax, ai_target.x, random_target.x)
ymin = min(ymin, ai_target.y, random_target.y)
ymax = max(ymax, ai_target.y, random_target.y)

padding = max(
    xmax - xmin,
    ymax - ymin
) * 0.12

ax.set_xlim(xmin - padding, xmax + padding)
ax.set_ylim(ymin - padding, ymax + padding)

ax.set_aspect("equal")
ax.set_axis_off()

# ============================================================
# STRAIGHT VERTICAL NORTH ARROW
# ============================================================

ax.annotate(
    "",
    xy=(0.08, 0.91),
    xytext=(0.08, 0.84),
    xycoords="axes fraction",
    arrowprops=dict(
        arrowstyle="-|>",
        color="black",
        linewidth=1.5
    ),
    zorder=10
)

ax.text(
    0.08,
    0.925,
    "N",
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=12,
    fontweight="bold",
    zorder=10
)

# ============================================================
# SCALE BAR
# ============================================================

xl, xr = ax.get_xlim()
yb, yt = ax.get_ylim()

width = xr - xl
height = yt - yb

scale_km = max(
    k for k in [2, 5, 10, 20, 50]
    if k * 1000 <= width * 0.22
)

length = scale_km * 1000

sx = xl + width * 0.09
sy = yb + height * 0.06
bar_height = height * 0.009

ax.add_patch(
    Rectangle(
        (sx - width * 0.02, sy - height * 0.02),
        length + width * 0.06,
        height * 0.075,
        facecolor="white",
        edgecolor="none",
        zorder=8
    )
)

for i, color in enumerate(["black", "white"]):

    ax.add_patch(
        Rectangle(
            (sx + i * length / 2, sy),
            length / 2,
            bar_height,
            facecolor=color,
            edgecolor="black",
            linewidth=0.8,
            zorder=9
        )
    )

for position, label in [

    (0, "0"),
    (length / 2, f"{scale_km / 2:g}"),
    (length, f"{scale_km:g} km")

]:

    ax.text(
        sx + position,
        sy + bar_height * 1.7,
        label,
        ha="center",
        fontsize=10,
        zorder=10
    )

# ============================================================
# ORIGINAL LEGEND
# ============================================================

handles = [

    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor="#1F78B4",
        markeredgecolor="white",
        markersize=9,
        label="AI data center"
    ),

    Line2D(
        [0], [0],
        marker="s",
        color="none",
        markerfacecolor="#777777",
        markeredgecolor="white",
        markersize=8,
        label="Basin-matched random"
    ),

    Line2D(
        [0], [0],
        color="#007F73",
        linewidth=2,
        label="Major river"
    ),

    Line2D(
        [0], [0],
        color="#D7191C",
        linewidth=2.5,
        label="AI-to-river distance"
    ),

    Line2D(
        [0], [0],
        color="#444444",
        linewidth=2.5,
        label="Random-to-river distance"
    ),

    Line2D(
        [0], [0],
        color="#AAAAAA",
        linewidth=1,
        label="HydroBASINS Level 8 boundary"
    )
]

fig.legend(
    handles=handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=10,
    bbox_to_anchor=(0.5, 0.025)
)

fig.subplots_adjust(
    left=0.02,
    right=0.98,
    top=0.98,
    bottom=0.14
)

# ============================================================
# SAVE
# ============================================================

for ext in ["png"]:

    fig.savefig(
        OUT / f"figure1_distance_analysis.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.close(fig)

print("===== FINAL FIGURE GENERATED =====")
print(f"AI distance: {ai_dist:.2f} km")
print(f"Random distance: {random_dist:.2f} km")
print("PASS: Stored distances reproduced.")
print("PASS: Straight vertical grid-north arrow.")
print("PASS: Both locations share the same watershed.")
print("No research results modified.")
print("No GitHub updates made.")
