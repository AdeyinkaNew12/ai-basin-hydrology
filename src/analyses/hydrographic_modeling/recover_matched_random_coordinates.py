#!/usr/bin/env python3

from pathlib import Path
import hashlib
import time

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# ============================================================
# PATHS AND PARAMETERS
# ============================================================









PROJ_CRS = "EPSG:5070"
RANDOM_SEED = 42
ORD_MIN = 5

# Distance agreement tolerance: 1 mm
ATOL_KM = 1e-6

SECTORS = {
    "AI": (
        "data_center",
        "Latitude",
        "Longitude",
        1383,
    ),
    "Power": (
        "power_plant",
        "Latitude",
        "Longitude",
        15525,
    ),
    "TRI": (
        "industry_TRI",
        "12. LATITUDE",
        "13. LONGITUDE",
        21024,
    ),
}

DIST_COLS = [
    "dist_river_km",
    "dist_lake_km",
    "dist_coast_km",
]


t0 = time.time()


def mark(message):
    print(
        f"[{time.time() - t0:8.1f}s] {message}",
        flush=True,
    )


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ============================================================
# LOAD SPATIAL DATA
# ============================================================

def read_projected(path, columns=None):

    if not path.exists():
        raise FileNotFoundError(path)

    gdf = gpd.read_file(path, columns=columns)

    if gdf.crs is None:
        if path == COAST_FILE:
            print(
                "Assigning verified EPSG:4326 to coastline",
                flush=True,
            )
            gdf = gdf.set_crs("EPSG:4326")
        else:
            raise ValueError(f"Missing CRS: {path}")

    return gdf.to_crs(PROJ_CRS)


# ============================================================
# ORIGINAL BASIN-MATCHED SAMPLING PROCEDURE
# ============================================================

def make_random_points_matched(facilities, basins):

    rng = np.random.default_rng(RANDOM_SEED)

    joined = gpd.sjoin(
        facilities[["facility_uid", "geometry"]],
        basins[["geometry"]],
        how="left",
        predicate="within",
    )

    joined = joined.drop_duplicates(
        subset="facility_uid",
        keep="first",
    )

    if joined["index_right"].isna().any():
        raise RuntimeError(
            "Some facilities have no basin assignment."
        )

    records = []

    for _, row in joined.iterrows():

        basin_index = row["index_right"]
        uid = row["facility_uid"]

        poly = basins.loc[basin_index, "geometry"]

        if poly is None or poly.is_empty:
            raise RuntimeError(f"Invalid basin for {uid}")

        minx, miny, maxx, maxy = poly.bounds

        for _ in range(10000):

            p = Point(
                rng.uniform(minx, maxx),
                rng.uniform(miny, maxy),
            )

            if poly.contains(p):

                records.append({
                    "facility_uid": uid,
                    "HYBAS_ID": basins.loc[
                        basin_index, "HYBAS_ID"
                    ],
                    "geometry": p,
                })

                break

        else:
            raise RuntimeError(
                f"Sampling failed for facility {uid}"
            )

    return gpd.GeoDataFrame(
        records,
        geometry="geometry",
        crs=facilities.crs,
    )


# ============================================================
# NEAREST WATER DISTANCE
# ============================================================

def add_nearest_distance(points, target, colname):

    joined = gpd.sjoin_nearest(
        points,
        target[["geometry"]],
        how="left",
        distance_col=colname + "_m",
    )

    joined[colname] = (
        joined[colname + "_m"] / 1000.0
    )

    joined = (
        joined.sort_values(colname)
        .drop_duplicates(
            subset="facility_uid",
            keep="first",
        )
    )

    joined = joined.drop(
        columns=[
            "index_right",
            colname + "_m",
        ],
        errors="ignore",
    )

    return joined.sort_values(
        "facility_uid"
    ).reset_index(drop=True)


# ============================================================
# DISTANCE VALIDATION
# ============================================================

def validate_distances(
    calculated,
    original,
    sector,
    group,
):

    merged = original[
        ["facility_uid"] + DIST_COLS
    ].merge(
        calculated[
            ["facility_uid"] + DIST_COLS
        ],
        on="facility_uid",
        suffixes=("_original", "_recovered"),
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise RuntimeError(
            f"{sector} {group}: ID mismatch"
        )

    rows = []

    for col in DIST_COLS:

        original_values = merged[
            col + "_original"
        ].to_numpy(dtype=float)

        recovered_values = merged[
            col + "_recovered"
        ].to_numpy(dtype=float)

        difference = np.abs(
            original_values - recovered_values
        )

        matches = np.isclose(
            original_values,
            recovered_values,
            atol=ATOL_KM,
            rtol=0,
            equal_nan=False,
        )

        passed = bool(matches.all())

        rows.append({
            "sector": sector,
            "group": group,
            "variable": col,
            "n": len(matches),
            "n_matched": int(matches.sum()),
            "match_percent": 100 * matches.mean(),
            "mean_absolute_difference_km":
                float(difference.mean()),
            "max_absolute_difference_km":
                float(difference.max()),
            "status": "PASS" if passed else "FAIL",
        })

        print(
            f"{sector:6s} | {group:8s} | "
            f"{col:20s} | "
            f"Matched: {matches.sum():,}/{len(matches):,} | "
            f"Max difference: {difference.max():.10f} km | "
            f"{'PASS' if passed else 'FAIL'}",
            flush=True,
        )

    return rows


# ============================================================
# MAIN
# ============================================================

def main():


    import argparse

    global PROX_DIR, OUT_DIR
    global BASIN_FILE, RIVER_FILE, LAKE_FILE, COAST_FILE

    parser = argparse.ArgumentParser(
        description="Recover basin-matched random coordinates."
    )

    parser.add_argument("--proximity-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--basin-file", type=Path, required=True)
    parser.add_argument("--river-file", type=Path, required=True)
    parser.add_argument("--lake-file", type=Path, required=True)
    parser.add_argument("--coast-file", type=Path, required=True)

    args = parser.parse_args()

    PROX_DIR = args.proximity_dir.resolve()
    OUT_DIR = args.output_dir.resolve()

    BASIN_FILE = args.basin_file.resolve()
    RIVER_FILE = args.river_file.resolve()
    LAKE_FILE = args.lake_file.resolve()
    COAST_FILE = args.coast_file.resolve()

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    input_files = sorted(PROX_DIR.glob("*.csv"))

    assert len(input_files) == 6

    before = {
        str(p): checksum(p)
        for p in input_files
    }

    mark("Loading HydroBASINS Level 8")

    basins = read_projected(
        BASIN_FILE,
        columns=["HYBAS_ID", "geometry"],
    )

    mark("Loading major rivers")

    rivers = read_projected(
        RIVER_FILE,
        columns=["ORD_STRA", "geometry"],
    )

    rivers = rivers[
        pd.to_numeric(
            rivers["ORD_STRA"],
            errors="coerce",
        ) >= ORD_MIN
    ].copy()

    mark("Loading lakes and reservoirs")

    lakes = read_projected(
        LAKE_FILE,
        columns=["geometry"],
    )

    mark("Loading coastline")

    coast = read_projected(
        COAST_FILE,
        columns=["geometry"],
    )

    print("\nSPATIAL LAYER COUNTS")
    print("Basins:", len(basins))
    print("Major rivers:", len(rivers))
    print("Lakes:", len(lakes))
    print("Coastlines:", len(coast))

    validation = []
    recovered_outputs = []

    for sector, (
        prefix, lat_col, lon_col, expected
    ) in SECTORS.items():

        print("\n" + "=" * 70)
        mark(f"Processing {sector}")
        print("=" * 70)

        observed_file = PROX_DIR / (
            f"{prefix}_sector_nearest_water_"
            "BASIN_FILTER_ORD5.csv"
        )

        random_file = PROX_DIR / (
            f"{prefix}_random_nearest_water_"
            "BASIN_FILTER_ORD5.csv"
        )

        observed = pd.read_csv(
            observed_file,
            low_memory=False,
        )

        original_random = pd.read_csv(
            random_file,
            low_memory=False,
        )

        assert len(observed) == expected
        assert len(original_random) == expected

        assert observed["facility_uid"].is_unique
        assert original_random["facility_uid"].is_unique

        assert observed["facility_uid"].notna().all()
        assert original_random["facility_uid"].notna().all()

        assert set(observed["facility_uid"]) == set(
            original_random["facility_uid"]
        )

        observed = observed.sort_values(
            "facility_uid"
        ).reset_index(drop=True)

        lat = pd.to_numeric(
            observed[lat_col],
            errors="raise",
        )

        lon = pd.to_numeric(
            observed[lon_col],
            errors="raise",
        )

        assert lat.between(-90, 90).all()
        assert lon.between(-180, 180).all()

        facilities = gpd.GeoDataFrame(
            observed[["facility_uid"]].copy(),
            geometry=gpd.points_from_xy(lon, lat),
            crs="EPSG:4326",
        ).to_crs(PROJ_CRS)

        # Validate the hydrographic layers using
        # the known observed facility coordinates.

        mark("Validating observed distances")

        real = facilities.copy()

        real = add_nearest_distance(
            real, rivers, "dist_river_km"
        )

        real = add_nearest_distance(
            real, lakes, "dist_lake_km"
        )

        real = add_nearest_distance(
            real, coast, "dist_coast_km"
        )

        validation.extend(
            validate_distances(
                real,
                observed,
                sector,
                "observed",
            )
        )

        # Reconstruct the original random locations.

        mark("Recovering basin-matched random points")

        rand = make_random_points_matched(
            facilities,
            basins,
        )

        assert len(rand) == expected
        assert rand["facility_uid"].is_unique

        # Independently verify basin containment.

        assert all(
            basins.loc[idx, "geometry"].contains(point)
            for idx, point in zip(
                gpd.sjoin(
                    rand[["geometry"]],
                    basins[["geometry"]],
                    how="left",
                    predicate="within",
                )
                .groupby(level=0)["index_right"]
                .first()
                .reindex(rand.index),
                rand.geometry,
            )
        )

        mark("Calculating recovered random distances")

        rand = add_nearest_distance(
            rand, rivers, "dist_river_km"
        )

        rand = add_nearest_distance(
            rand, lakes, "dist_lake_km"
        )

        rand = add_nearest_distance(
            rand, coast, "dist_coast_km"
        )

        validation.extend(
            validate_distances(
                rand,
                original_random,
                sector,
                "random",
            )
        )

        geographic = rand.to_crs("EPSG:4326")

        rand["Longitude"] = geographic.geometry.x
        rand["Latitude"] = geographic.geometry.y

        rand["sector"] = sector

        recovered_outputs.append((prefix, rand))

    # ========================================================
    # SAVE VALIDATION REPORT
    # ========================================================

    report = pd.DataFrame(validation)

    report.to_csv(
        OUT_DIR / "coordinate_recovery_validation.csv",
        index=False,
    )

    after = {
        str(p): checksum(p)
        for p in input_files
    }

    assert before == after, "Input files changed!"

    print("\n" + "=" * 70)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 70)

    print(report.to_string(index=False))

    print("\nOriginal Figure 2 CSV integrity: PASS")

    if not report["status"].eq("PASS").all():

        print(
            "\nRECOVERY NOT VERIFIED."
            "\nRecovered coordinates will not be exported."
            "\nInspect the validation report before proceeding."
        )

        raise SystemExit(1)

    # Export only after all distance checks pass.

    for prefix, rand in recovered_outputs:

        output = OUT_DIR / (
            f"{prefix}_matched_random_coordinates.csv"
        )

        rand.drop(columns="geometry").to_csv(
            output,
            index=False,
        )

        print("Saved:", output)

    print("\nALL COORDINATE RECOVERY CHECKS PASSED")


if __name__ == "__main__":
    main()
