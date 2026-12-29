"""Prepare analytical inputs for conditional logistic regression."""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


MODELS = {
    "M1_hydrographic": [
        "log_river_distance",
        "log_lake_distance"
    ],
    "M2_development": [
        "log_population_density",
        "developed_land_10pp"
    ],
    "M3_combined": [
        "log_river_distance",
        "log_lake_distance",
        "log_population_density",
        "developed_land_10pp"
    ]
}

SECTORS = {
    "AI": "data_center",
    "Power": "power_plant",
    "TRI": "industry_TRI"
}

EXPECTED = {
    "A_AI": (2722, 1361, 215),
    "A_Power": (30356, 15178, 767),
    "A_TRI": (40894, 20447, 713),
    "B_AI_vs_Power": (4786, 349, 196),
    "B_AI_vs_TRI": (9500, 385, 211)
}


def main():

    parser = argparse.ArgumentParser(
        description="Construct multivariable hydrographic analytical inputs."
    )

    parser.add_argument(
        "--anthropogenic-file", type=Path, required=True
    )

    parser.add_argument(
        "--proximity-dir", type=Path, required=True
    )

    parser.add_argument(
        "--level8-file", type=Path, required=True
    )

    parser.add_argument(
        "--level6-file", type=Path, required=True
    )

    parser.add_argument(
        "--output-dir", type=Path, required=True
    )

    args = parser.parse_args()

    output = args.output_dir.resolve()

    eda = output / "exploratory_analysis"
    reg = output / "regression_analysis"

    output.mkdir(parents=True, exist_ok=False)
    eda.mkdir()
    reg.mkdir()

    # -------------------------------------------------
    # Analytical eligibility
    # -------------------------------------------------

    df = pd.read_csv(
        args.anthropogenic_file,
        float_precision="round_trip"
    )

    assert len(df) == 75864
    assert df["location_id"].is_unique

    df["eligible_location_primary"] = (
        df["inside_conus"].eq(True)
        & np.isfinite(df["population_density_km2"])
        & df["population_density_km2"].ge(0)
        & df["developed_land_pct"].between(0, 100 + 1e-8)
        & df["nlcd_land_area_km2"].gt(0)
    )

    pair_keys = ["sector", "facility_uid"]

    assert df.groupby(pair_keys).size().eq(2).all()

    df["eligible_pair_primary"] = (
        df.groupby(pair_keys)["eligible_location_primary"]
        .transform("all")
    )

    assert df["eligible_location_primary"].sum() == 74913
    assert df["eligible_pair_primary"].sum() == 73972

    print("Analytical eligibility: PASS")

    # -------------------------------------------------
    # Link hydrographic distances
    # -------------------------------------------------

    distances = []

    distance_columns = [
        "dist_river_km",
        "dist_lake_km",
        "dist_coast_km"
    ]

    for sector, prefix in SECTORS.items():

        for group, source in [
            ("observed", "sector"),
            ("random", "random")
        ]:

            filename = (
                f"{prefix}_{source}_nearest_water_"
                "BASIN_FILTER_ORD5.csv"
            )

            data = pd.read_csv(
                args.proximity_dir / filename,
                usecols=["facility_uid"] + distance_columns,
                float_precision="round_trip"
            )

            assert data["facility_uid"].is_unique

            data["sector"] = sector
            data["group"] = group

            distances.append(data)

    distances = pd.concat(
        distances,
        ignore_index=True
    )

    assert len(distances) == 75864

    df = df.merge(
        distances,
        on=["sector", "facility_uid", "group"],
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert df["_merge"].eq("both").all()

    df = df.drop(columns="_merge")

    assert np.isfinite(df[distance_columns]).all().all()
    assert df[distance_columns].ge(0).all().all()

    # -------------------------------------------------
    # Model identifiers and transformations
    # -------------------------------------------------

    df["pair_id"] = (
        df["sector"].astype(str)
        + "_"
        + df["facility_uid"].astype(str)
    )

    df["is_observed"] = df["group"].eq("observed").astype(int)
    df["is_ai"] = df["sector"].eq("AI").astype(int)

    df["log_river_distance"] = np.log1p(
        df["dist_river_km"]
    )

    df["log_lake_distance"] = np.log1p(
        df["dist_lake_km"]
    )

    df["log_population_density"] = np.log1p(
        df["population_density_km2"]
    )

    df["developed_land_10pp"] = (
        df["developed_land_pct"] / 10
    )

    print("Predictor transformations: PASS")

    # -------------------------------------------------
    # Construct analytical samples
    # -------------------------------------------------

    datasets = {}

    matched = df.loc[
        df["eligible_pair_primary"]
    ]

    for sector in SECTORS:

        datasets[f"A_{sector}"] = matched.loc[
            matched["sector"].eq(sector)
        ].copy()

    observed = df.loc[
        df["is_observed"].eq(1)
        & df["eligible_location_primary"]
    ]

    for sector in ["Power", "TRI"]:

        data = observed.loc[
            observed["sector"].isin(["AI", sector])
        ].copy()

        shared = (
            data.groupby("HYBAS_ID")["is_ai"]
            .transform("nunique")
            .eq(2)
        )

        datasets[f"B_AI_vs_{sector}"] = (
            data.loc[shared].copy()
        )

    # -------------------------------------------------
    # Construct watershed hierarchy from HydroBASINS
    # -------------------------------------------------

    level8 = gpd.read_file(
        args.level8_file,
        columns=["HYBAS_ID", "PFAF_ID"],
        ignore_geometry=True
    ).rename(
        columns={"PFAF_ID": "pfaf_id_lev08"}
    )

    level6 = gpd.read_file(
        args.level6_file,
        columns=["HYBAS_ID", "PFAF_ID"],
        ignore_geometry=True
    ).rename(columns={
        "HYBAS_ID": "HYBAS_ID_lev06",
        "PFAF_ID": "pfaf_id_lev06"
    })

    assert level8["pfaf_id_lev08"].astype(str).str.len().eq(8).all()
    assert level6["pfaf_id_lev06"].astype(str).str.len().eq(6).all()

    level8["pfaf_id_lev06"] = (
        level8["pfaf_id_lev08"]
        .astype(str)
        .str[:6]
        .astype(int)
    )

    mapping = level8.merge(
        level6,
        on="pfaf_id_lev06",
        how="left",
        validate="many_to_one"
    )

    assert len(mapping) == 22533
    assert mapping["HYBAS_ID"].is_unique
    assert mapping["HYBAS_ID_lev06"].notna().all()
    assert mapping["HYBAS_ID_lev06"].nunique() == 2043

    mapping.to_csv(
        reg / "hydrobasins_level8_level6_mapping.csv",
        index=False
    )

    parents = mapping.set_index(
        "HYBAS_ID"
    )["HYBAS_ID_lev06"]

    linkage = df[
        ["location_id", "HYBAS_ID"]
    ].copy()

    linkage["HYBAS_ID_lev06"] = (
        linkage["HYBAS_ID"].map(parents)
    )

    assert linkage["HYBAS_ID_lev06"].notna().all()

    linkage.to_csv(
        reg / "national_watershed_cluster_linkage.csv",
        index=False
    )

    # -------------------------------------------------
    # Validate and save model-ready datasets
    # -------------------------------------------------

    structure = []

    for name, data in datasets.items():

        n, strata_count, expected_clusters = EXPECTED[name]

        stratum = (
            "pair_id"
            if name.startswith("A_")
            else "HYBAS_ID"
        )

        outcome = (
            "is_observed"
            if name.startswith("A_")
            else "is_ai"
        )

        assert len(data) == n
        assert data["location_id"].is_unique
        assert data[stratum].nunique() == strata_count

        assert data.groupby(stratum)[outcome].nunique().eq(2).all()

        assert np.isfinite(
            data[MODELS["M3_combined"]]
        ).all().all()

        level6 = data["HYBAS_ID"].map(parents)

        assert level6.notna().all()
        assert level6.nunique() == expected_clusters

        for level, clusters in [
            (6, level6.nunique()),
            (8, data["HYBAS_ID"].nunique())
        ]:

            structure.append({
                "analysis": name,
                "watershed_level": level,
                "clusters": clusters,
                "records": n,
                "conditioning_strata": strata_count,
                "validation": "PASS"
            })

        data.to_csv(
            eda / f"model_ready_{name}_1000m.csv",
            index=False
        )

        print(
            f"PASS: {name} | "
            f"{n} observations | "
            f"{strata_count} strata | "
            f"{expected_clusters} Level 6 clusters"
        )

    pd.DataFrame(structure).to_csv(
        reg / "regression_cluster_structure.csv",
        index=False
    )

    config = {
        "buffer_radius_m": 1000,
        "primary_model": "M3_combined",
        "baseline_model": "M1_hydrographic",
        "model_specifications": MODELS,
        "regression_fitted": False,
        "analysis_A": {
            "outcome": "is_observed",
            "conditioning_strata": "pair_id",
            "watershed_identifier": "HYBAS_ID"
        },
        "analysis_B": {
            "outcome": "is_ai",
            "conditioning_strata": "HYBAS_ID",
            "shared_watersheds_only": True
        },
        "uncertainty_strategy":
            "HydroBASINS Level 6 watershed-clustered inference only"
    }

    (eda / "model_specification.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    print("\nALL ANALYTICAL INPUTS PREPARED")
    print("Output:", output)


if __name__ == "__main__":
    main()
