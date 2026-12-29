"""
Extract population density and developed land fraction
for observed infrastructure and basin-matched random locations.

Datasets:
    WorldPop 2020 population counts
    Annual NLCD 2020 Collection 1.1

Primary spatial neighborhood:
    1000 m radius

All original location records are retained.
Eligibility screening is performed separately.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from exactextract import exact_extract
from exactextract.operation import Operation
from exactextract.raster import RasterioRasterSource










DEVELOPED_CLASSES = {21, 22, 23, 24}

SECTORS = {
    "AI": (
        "data_center",
        "Latitude",
        "Longitude",
        1383
    ),
    "Power": (
        "power_plant",
        "Latitude",
        "Longitude",
        15525
    ),
    "TRI": (
        "industry_TRI",
        "12. LATITUDE",
        "13. LONGITUDE",
        21024
    ),
}


def load_locations():

    records = []

    for sector, (prefix, lat, lon, expected) in SECTORS.items():

        obs = pd.read_csv(
            PROX / (
                f"{prefix}_sector_nearest_water_"
                "BASIN_FILTER_ORD5.csv"
            ),
            low_memory=False
        )

        rand = pd.read_csv(
            RAND / f"{prefix}_matched_random_coordinates.csv"
        )

        assert len(obs) == expected
        assert len(rand) == expected

        assert obs["facility_uid"].is_unique
        assert rand["facility_uid"].is_unique

        assert set(obs["facility_uid"]) == set(
            rand["facility_uid"]
        )

        basin_mapping = rand[
            ["facility_uid", "HYBAS_ID"]
        ].copy()

        for group, df, y, x in [
            ("observed", obs, lat, lon),
            ("random", rand, "Latitude", "Longitude")
        ]:

            subset = df[
                ["facility_uid", y, x]
            ].copy()

            subset = subset.rename(
                columns={
                    y: "Latitude",
                    x: "Longitude"
                }
            )

            subset = subset.merge(
                basin_mapping,
                on="facility_uid",
                validate="one_to_one"
            )

            subset["sector"] = sector
            subset["group"] = group

            records.append(subset)

    locations = pd.concat(
        records,
        ignore_index=True
    )

    locations["location_id"] = (
        locations["sector"] + "_" +
        locations["group"] + "_" +
        locations["facility_uid"].astype(str)
    )

    assert len(locations) == 75864
    assert locations["location_id"].is_unique

    assert np.isfinite(
        locations[["Latitude", "Longitude"]]
    ).all().all()

    assert locations["Latitude"].between(-90, 90).all()
    assert locations["Longitude"].between(-180, 180).all()

    pairs = locations.groupby(
        ["sector", "facility_uid"]
    )

    assert pairs.size().eq(2).all()
    assert pairs["group"].nunique().eq(2).all()
    assert pairs["HYBAS_ID"].nunique().eq(1).all()

    return locations


def load_conus():

    states = gpd.read_file(CONUS)

    states = states[
        ~states["STATEFP"].isin(
            ["02", "15", "60", "66", "69", "72", "78"]
        )
    ].to_crs("EPSG:5070")

    return states.geometry.make_valid().union_all()


def summarize_landcover(row):

    count = float(row["count"])

    if count <= 0:

        return pd.Series({
            "nlcd_valid_area_km2": 0.0,
            "nlcd_land_area_km2": 0.0,
            "nlcd_water_area_km2": 0.0,
            "developed_area_km2": np.nan,
            "developed_land_pct": np.nan
        })

    classes = row["unique"]
    fractions = row["frac"]

    assert len(classes) == len(fractions)

    assert np.isclose(
        sum(fractions),
        1.0,
        atol=1e-6
    )

    areas = {
        int(c): float(f) * count * 900 / 1e6
        for c, f in zip(classes, fractions)
    }

    valid = sum(areas.values())

    water = areas.get(11, 0.0)

    land = valid - water

    developed = sum(
        areas.get(c, 0.0)
        for c in DEVELOPED_CLASSES
    )

    return pd.Series({
        "nlcd_valid_area_km2": valid,
        "nlcd_land_area_km2": land,
        "nlcd_water_area_km2": water,
        "developed_area_km2": developed,
        "developed_land_pct":
            100 * developed / land
            if land > 0 else np.nan
    })


def extract_batch(batch, wp_src, lc_src, radius):

    buffers = batch.copy()

    buffers["geometry"] = batch.geometry.buffer(
        radius,
        resolution=64
    )

    buffers["buffer_area_km2"] = (
        buffers.geometry.area / 1e6
    )

    wp_raster = RasterioRasterSource(wp_src)

    wp_operations = [
        Operation(
            "sum",
            "wp_population",
            wp_raster
        ),
        Operation(
            "count",
            "wp_valid_pixel_count",
            wp_raster
        ),
        Operation(
            "count",
            "wp_valid_area_m2",
            wp_raster,
            options={
                "coverage_weight": "area_spherical_m2"
            }
        )
    ]

    wp = exact_extract(
        wp_raster,
        buffers.to_crs(wp_src.crs),
        wp_operations,
        include_cols=["location_id"],
        output="pandas"
    )

    lc = exact_extract(
        lc_src,
        buffers.to_crs(lc_src.crs),
        ["unique", "frac", "count"],
        include_cols=["location_id"],
        output="pandas"
    )

    lc_summary = pd.concat([
        lc[["location_id"]],
        lc.apply(summarize_landcover, axis=1)
    ], axis=1)

    result = pd.DataFrame(
        buffers.drop(columns="geometry")
    )

    result = result.merge(
        wp,
        on="location_id",
        validate="one_to_one"
    )

    result = result.merge(
        lc_summary,
        on="location_id",
        validate="one_to_one"
    )

    result["buffer_radius_m"] = radius

    result["wp_valid_area_km2"] = (
        result["wp_valid_area_m2"] / 1e6
    )

    result["population_count"] = (
        result["wp_population"].where(
            result["wp_valid_pixel_count"] > 0
        )
    )

    result["population_density_km2"] = (
        result["population_count"] /
        result["wp_valid_area_km2"].where(
            result["wp_valid_area_km2"] > 0
        )
    )

    result["wp_coverage_pct"] = (
        100 * result["wp_valid_area_km2"] /
        result["buffer_area_km2"]
    )

    for name in ["valid", "land", "water"]:

        result[f"nlcd_{name}_coverage_pct"] = (
            100 * result[f"nlcd_{name}_area_km2"] /
            result["buffer_area_km2"]
        )

    result["nlcd_coverage_pct"] = (
        result["nlcd_valid_coverage_pct"]
    )

    result["wp_land_area_ratio"] = (
        result["wp_valid_area_km2"] /
        result["nlcd_land_area_km2"].where(
            result["nlcd_land_area_km2"] > 0
        )
    )

    assert len(result) == len(batch)

    assert result["location_id"].is_unique

    assert np.allclose(
        result["nlcd_land_area_km2"] +
        result["nlcd_water_area_km2"],
        result["nlcd_valid_area_km2"],
        atol=1e-8
    )

    assert result[
        "developed_land_pct"
    ].dropna().between(0, 100.000001).all()

    assert result[
        "population_density_km2"
    ].dropna().ge(0).all()

    return result


def main():

    global PROX, RAND, OUT, WORLDPOP, NLCD, CONUS

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--radius",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000
    )

    parser.add_argument(
        "--pilot",
        action="store_true"
    )


    parser.add_argument("--proximity-dir", type=Path, required=True)
    parser.add_argument("--random-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worldpop", type=Path, required=True)
    parser.add_argument("--nlcd", type=Path, required=True)
    parser.add_argument("--conus", type=Path, required=True)

    args = parser.parse_args()


    PROX = args.proximity_dir.resolve()
    RAND = args.random_dir.resolve()
    OUT = args.output_dir.resolve()
    WORLDPOP = args.worldpop.resolve()
    NLCD = args.nlcd.resolve()
    CONUS = args.conus.resolve()


    assert args.radius > 0
    assert args.batch_size > 0

    OUT.mkdir(parents=True, exist_ok=True)

    start = time.time()

    print("===== LOADING LOCATIONS =====")

    locations = load_locations()

    if args.pilot:

        pilot = pd.read_csv(
            OUT / "pilot_extraction_1000m_validated.csv"
        )

        locations = locations[
            locations["location_id"].isin(
                pilot["location_id"]
            )
        ].copy()

        assert len(locations) == 120

    conus = load_conus()

    points = gpd.GeoDataFrame(
        locations,
        geometry=gpd.points_from_xy(
            locations["Longitude"],
            locations["Latitude"]
        ),
        crs="EPSG:4326"
    ).to_crs("EPSG:5070")

    points["inside_conus"] = (
        points.geometry.covered_by(conus)
    )

    points["distance_outside_conus_m"] = (
        points.geometry.distance(conus)
    )

    # Spatial ordering improves raster access locality.

    points["_tile_x"] = np.floor(
        points.geometry.x / 100000
    ).astype(int)

    points["_tile_y"] = np.floor(
        points.geometry.y / 100000
    ).astype(int)

    points = points.sort_values(
        ["_tile_x", "_tile_y", "Longitude", "Latitude"]
    ).drop(
        columns=["_tile_x", "_tile_y"]
    ).reset_index(drop=True)

    total = len(points)

    print("Location records:", total)
    print("Buffer radius:", args.radius)
    print("Batch size:", args.batch_size)
    print("Pilot mode:", args.pilot)

    results = []

    with rasterio.Env(GDAL_CACHEMAX=512 * 1024 * 1024):

        with rasterio.open(WORLDPOP) as wp_src, \
             rasterio.open(NLCD) as lc_src:

            assert wp_src.nodata == -99999
            assert lc_src.nodata == 250

            assert np.allclose(
                lc_src.res,
                [30, 30]
            )

            for first in range(
                0,
                total,
                args.batch_size
            ):

                last = min(
                    first + args.batch_size,
                    total
                )

                batch = points.iloc[
                    first:last
                ].copy()

                result = extract_batch(
                    batch,
                    wp_src,
                    lc_src,
                    args.radius
                )

                results.append(result)

                elapsed = time.time() - start

                print(
                    f"Processed {last:,}/{total:,} "
                    f"({100 * last / total:.1f}%) | "
                    f"Elapsed: {elapsed:.1f} seconds",
                    flush=True
                )

    final = pd.concat(
        results,
        ignore_index=True
    )

    assert len(final) == total

    assert final["location_id"].is_unique

    assert set(final["location_id"]) == set(
        locations["location_id"]
    )

    final = final.sort_values(
        ["sector", "facility_uid", "group"]
    ).reset_index(drop=True)

    prefix = "pilot" if args.pilot else "national"

    output = OUT / (
        f"{prefix}_anthropogenic_variables_"
        f"{args.radius}m.csv"
    )

    temporary = output.with_suffix(".csv.tmp")

    final.to_csv(
        temporary,
        index=False
    )

    temporary.replace(output)

    print("\n===== EXTRACTION SUMMARY =====")

    print(
        final.groupby(
            ["sector", "group"]
        ).size().to_string()
    )

    columns = [
        "population_density_km2",
        "developed_land_pct",
        "wp_coverage_pct",
        "nlcd_coverage_pct",
        "wp_land_area_ratio"
    ]

    print(
        final[columns].describe().to_string()
    )

    print("\nMissing values:")

    print(
        final[columns].isna().sum()
    )

    print("\nSaved:", output)

    print(
        f"Total runtime: "
        f"{time.time() - start:.1f} seconds"
    )

    print("\nANTHROPOGENIC EXTRACTION COMPLETED")


if __name__ == "__main__":
    main()
