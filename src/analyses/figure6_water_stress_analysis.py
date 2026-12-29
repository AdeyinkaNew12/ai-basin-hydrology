#!/usr/bin/env python3
"""
Figure 4: Basin-scale water stress analysis.

Evaluates Aqueduct 4.0 baseline water stress across
AI data centers, power plants, TRI facilities, and
a common CONUS equal-area reference.

Includes spatial preprocessing, Aqueduct category
classification, statistical comparisons, watershed-
clustered bootstrap, watershed-scale sensitivity,
and figure generation.
"""

from __future__ import annotations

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


import matplotlib
matplotlib.use("Agg")


# Spatial preprocessing

def prepare_water_stress_data():
    import os
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

    from common_paths import DATA_FOLDERS, output_folder

    DEFAULT_DATA_ROOT = DATA_FOLDERS["aqueduct_stress"]
    DEFAULT_OUTPUT_ROOT = str(_WorkflowPath(_OUTPUT_ROOT) / "water_stress_analysis")
    os.makedirs(DEFAULT_OUTPUT_ROOT, exist_ok=True)

    # Project-style variables retained for compatibility with notebook-derived code.
    PROJECT_DIR = DEFAULT_DATA_ROOT

    print("[INFO] Analysis: Water-Stress Siting Analysis for AI, Power, and TRI Facilities")
    print("[INFO] DEFAULT_DATA_ROOT =", DEFAULT_DATA_ROOT)
    print("[INFO] DEFAULT_OUTPUT_ROOT =", DEFAULT_OUTPUT_ROOT)

    # ============================================================
    #  STRESS SITING (AI / Power / TRI)
    # ALL-BASINS BASELINE ONLY

    # HOW TO RUN:
    # 1) Set PROJECT_DIR below to the folder that contains your input files.
    # 2) Ensure the files listed in INPUT FILENAMES exist in that folder.
    # 3) Run this cell. Outputs will be created in:
    #
    # ============================================================




    import warnings
    warnings.filterwarnings("ignore")

    from pathlib import Path
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from scipy.stats import chi2_contingency


    def format_p_value(p):
        return "p<0.001" if p < 0.001 else f"p={p:.3f}"


    # -------------------------
    # PATHS (EDIT IF NEEDED)
    # -------------------------
    PROJECT_DIR = Path(DATA_FOLDERS["water_project"])

    AI_FILE       = PROJECT_DIR / "DC_CONUS_STRICT.csv"
    POWER_FILE    = PROJECT_DIR / "Power_Unique_Site_CONUS_STRICT.xlsx"
    TRI_FILE      = PROJECT_DIR / "TRI_2024_Unique_Site_CONUS_STRICT.csv"
    BASINS_SHP    = PROJECT_DIR / "hybas_na_lev08_v1c.shp"
    AQUEDUCT_CSV  = Path(DATA_FOLDERS["aqueduct_stress"]) / "Aqueduct40_baseline_annual_y2023m07d05.csv"

    OUT_DIR = _WorkflowPath(_OUTPUT_ROOT) / "water_stress_analysis"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # PARAMS
    # -------------------------
    SECTORS    = ["AI","Power","TRI"]
    STRESS_COL = "bws_raw"

    BASE_SEED = 7
    SEED_MAP  = {"AI": 101, "Power": 202, "TRI": 303}
    MODE_SEED = {"ALL_BASINS": 10000}

    POOL_FACTOR = 5.0
    POOL_CAP    = 300000
    BATCH       = 70000
    MAX_TRIES   = 60

    SHOW_PERCENT_LABELS = True
    PCT_DECIMALS        = 1

    # -------------------------
    # STYLE (clean + professional)
    # -------------------------
    mpl.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 350,
        "font.size": 12,
        "axes.titleweight": "semibold",
        "axes.labelweight": "semibold",
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
    })

    SECTOR_COLOR = {
        "AI": "#1f78b4",
        "Power": "#d95f02",
        "TRI": "#1b9e77",
    }

    need = [AI_FILE, POWER_FILE, TRI_FILE, BASINS_SHP, AQUEDUCT_CSV]
    missing = [p for p in need if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(str(p) for p in missing))

    def pick_col(cols, keys):
        cols_l = {str(c).lower(): c for c in cols}
        for k in keys:
            if k in cols_l:
                return cols_l[k]
        for c in cols:
            cl = str(c).lower()
            if any(k in cl for k in keys):
                return c
        return None

    def safe_sjoin(left_gdf, right_gdf, how="left", predicate="within"):
        L = left_gdf.copy()
        R = right_gdf.copy()
        for c in ["index_right", "index_left"]:
            if c in L.columns: L = L.drop(columns=[c], errors="ignore")
            if c in R.columns: R = R.drop(columns=[c], errors="ignore")
        L = L.reset_index(drop=True)
        R = R.reset_index(drop=True)
        return gpd.sjoin(L, R, how=how, predicate=predicate)

    def load_points_any(path, sector_name, force_lat=None, force_lon=None, excel_header=0):
        path = Path(path)
        if str(path).lower().endswith((".xlsx",".xls")):
            df = pd.read_excel(path, header=excel_header)
        else:
            df = pd.read_csv(path, low_memory=False)

        df.columns = df.columns.astype(str).str.strip()

        if force_lat and force_lon:
            lat_col, lon_col = force_lat, force_lon
        else:
            lat_col = pick_col(df.columns, ["latitude","lat","y"])
            lon_col = pick_col(df.columns, ["longitude","lon","lng","long","x"])

        if lat_col is None or lon_col is None:
            raise RuntimeError(f"{sector_name}: could not detect lat/lon columns.")

        df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
        df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
        df = df.dropna(subset=[lon_col, lat_col]).copy()

        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon_col], df[lat_col]), crs="EPSG:4326")
        gdf["sector"] = sector_name
        return gdf

    def generate_random_points_in_polygonset(poly_gdf, n, seed, batch=BATCH, max_tries=MAX_TRIES):
        rng = np.random.default_rng(seed)
        minx, miny, maxx, maxy = poly_gdf.total_bounds
        kept = []
        total = 0
        tries = 0
        while total < n and tries < max_tries:
            tries += 1
            xs = rng.uniform(minx, maxx, batch)
            ys = rng.uniform(miny, maxy, batch)
            pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xs, ys), crs=poly_gdf.crs)
            j = safe_sjoin(pts, poly_gdf[["geometry"]], how="inner", predicate="within")
            if len(j) == 0:
                continue
            need_now = n - total
            kept.append(j.iloc[:need_now].copy())
            total += len(kept[-1])
        if total < n:
            raise RuntimeError(f"Random generation failed: got {total}/{n} points within polygons.")
        out = pd.concat(kept, ignore_index=True).iloc[:n].copy()
        return gpd.GeoDataFrame(out, geometry="geometry", crs=poly_gdf.crs)

    def stable_sort_for_repro(gdf):
        out = gdf.copy()
        out["_wkb"] = out.geometry.apply(lambda g: g.wkb_hex if g is not None else "")
        out = out.sort_values(["_wkb"], kind="mergesort").drop(columns=["_wkb"])
        return out

    # -------------------------
    # Load basins + Aqueduct stress
    # -------------------------
    bas = gpd.read_file(BASINS_SHP, engine="pyogrio")
    bas.columns = bas.columns.astype(str).str.strip()
    if bas.crs is None:
        bas = bas.set_crs("EPSG:4326")
    if "PFAF_ID" not in bas.columns:
        raise RuntimeError("Expected PFAF_ID in HydroBASINS shapefile.")

    bas["PFAF_ID"] = pd.to_numeric(bas["PFAF_ID"], errors="coerce").astype("Int64")
    bas["pfaf6"] = (bas["PFAF_ID"] // 100).astype("Int64")
    bas8 = bas[["HYBAS_ID","PFAF_ID","pfaf6","geometry"]].copy()

    from shapely.ops import unary_union

    def polygon_only(geom):
        if geom is None or geom.is_empty:
            return None

        if geom.geom_type in ("Polygon", "MultiPolygon"):
            return geom

        if hasattr(geom, "geoms"):
            parts = [
                polygon_only(part) for part in geom.geoms
            ]
            parts = [
                part for part in parts
                if part is not None and not part.is_empty
            ]
            return unary_union(parts) if parts else None

        return None

    bas8["geometry"] = bas8.geometry.make_valid().apply(polygon_only)

    assert bas8.geometry.notna().all()
    assert bas8.geometry.is_valid.all()
    assert bas8["HYBAS_ID"].is_unique

    print("Basin geometry repair complete.")

    aq = pd.read_csv(AQUEDUCT_CSV, low_memory=False)
    aq.columns = aq.columns.astype(str).str.strip()
    if ("pfaf_id" not in aq.columns) or (STRESS_COL not in aq.columns):
        raise RuntimeError(f"Aqueduct CSV must contain columns: pfaf_id and {STRESS_COL}.")

    aq_small = aq[["pfaf_id", STRESS_COL]].copy()
    aq_small["pfaf_id"] = pd.to_numeric(aq_small["pfaf_id"], errors="coerce").astype("Int64")
    aq_small[STRESS_COL] = pd.to_numeric(aq_small[STRESS_COL], errors="coerce")

    # Retain one annual Aqueduct stress value per Level-6 basin.
    # Duplicate pfaf_id records have identical bws_raw values.
    aq_small = (
        aq_small
        .dropna(subset=["pfaf_id"])
        .query("pfaf_id != -9999")
        .drop_duplicates(subset=["pfaf_id"])
        .copy()
    )

    bas_stress = bas8.merge(aq_small, left_on="pfaf6", right_on="pfaf_id", how="left")
    bas_stress = bas_stress.rename(columns={STRESS_COL:"stress_value"}).drop(columns=["pfaf_id"], errors="ignore")

    # Exclude missing-data codes, but retain 9999
    # as the highest-ranked Aqueduct stress value.

    bas_stress["stress_value"] = pd.to_numeric(
        bas_stress["stress_value"], errors="coerce"
    )

    bas_stress["stress_value"] = bas_stress["stress_value"].where(
        np.isfinite(bas_stress["stress_value"])
        & (bas_stress["stress_value"] >= 0)
    )

    # Load the validated CONUS state boundary.

    CONUS_FILE = _WorkflowPath(_DATA_ROOT) / "WaterProject/cb_2024_us_state_500k.shp"

    states = gpd.read_file(CONUS_FILE)

    excluded = ["02", "15", "60", "66", "69", "72", "78"]

    states = states.loc[
        ~states["STATEFP"].astype(str).str.zfill(2).isin(excluded)
    ].copy()

    assert len(states) == 49, "Expected 48 states and DC."

    states = states.to_crs("EPSG:5070")

    states["geometry"] = states.geometry.make_valid()

    conus = states[["geometry"]].dissolve()

    # Restrict basin polygons to the actual CONUS boundary.

    conus_basins = gpd.clip(
        bas_stress.to_crs("EPSG:5070"),
        conus
    )

    conus_basins["geometry"] = (
        conus_basins.geometry.make_valid().apply(polygon_only)
    )

    conus_basins = conus_basins.loc[
        conus_basins.geometry.notna()
    ].copy()

    conus_basins = conus_basins.loc[
        ~conus_basins.geometry.is_empty
        & (conus_basins.geometry.area > 0)
    ].copy()

    assert conus_basins["HYBAS_ID"].is_unique
    assert conus_basins.geometry.is_valid.all()

    valid_conus = conus_basins.dropna(
        subset=["stress_value"]
    ).copy()

    print(f"CONUS-intersecting basins: {len(conus_basins):,}")
    print(f"CONUS basins with valid stress: {len(valid_conus):,}")
    print(
        "CONUS basins with missing stress:",
        len(conus_basins) - len(valid_conus)
    )

    # -------------------------
    # Load sectors + attach basin + stress
    # -------------------------
    ai  = load_points_any(AI_FILE, "AI")

    tri_try = pd.read_csv(TRI_FILE, low_memory=False)
    tri_cols = [c.strip() for c in tri_try.columns.astype(str)]
    if ("12. LATITUDE" in tri_cols) and ("13. LONGITUDE" in tri_cols):
        tri = load_points_any(TRI_FILE, "TRI", force_lat="12. LATITUDE", force_lon="13. LONGITUDE")
    else:
        tri = load_points_any(TRI_FILE, "TRI")

    pwr = load_points_any(POWER_FILE, "Power", force_lat="Latitude", force_lon="Longitude")

    fac_all = []

    for gdf in [ai, pwr, tri]:
        sec = gdf["sector"].iloc[0]
        joined = safe_sjoin(
            gdf.to_crs(bas_stress.crs),
            bas_stress[["PFAF_ID","stress_value","geometry"]],
            how="left", predicate="within"
        ).rename(columns={"PFAF_ID":"pfaf_id_lev08"})

        joined = joined.dropna(subset=["pfaf_id_lev08","stress_value"]).copy()
        joined["sector"] = sec
        fac_all.append(joined)

    fac = pd.concat(fac_all, ignore_index=True)

    def run_mode(mode_name):
        mode = mode_name.upper()
        if mode != "ALL_BASINS":
            raise ValueError("mode must be 'ALL_BASINS'")

        OUT_JOINED = OUT_DIR / f"analysis4_facilities_with_stress_{mode}.csv"
        OUT_RANDOM = OUT_DIR / f"analysis4_random_with_stress_{mode}.csv"

        fac.drop(columns=["index_right"], errors="ignore").to_csv(OUT_JOINED, index=False)

        # ---------------------------------------------------------
        # Common CONUS equal-area reference distribution
        # ---------------------------------------------------------
        # Generate one common spatial reference for all sectors.
        # Random locations are generated in CONUS Albers Equal Area
        # (EPSG:5070) so that equal geographic area has equal
        # probability of being sampled.

        reference_n = POOL_CAP

        seed = (
            BASE_SEED
            + MODE_SEED[mode]
        )

        # Project Level-8 basin polygons to an equal-area CRS before
        # generating spatially uniform random reference locations.
        bas_stress_equal_area = valid_conus.copy()

        assert bas_stress_equal_area.geometry.is_valid.all()

        pool_equal_area = generate_random_points_in_polygonset(
            bas_stress_equal_area,
            n=reference_n,
            seed=seed,
        )

        # Attach the Level-8 basin and Aqueduct stress attributes
        # directly in the same equal-area CRS.
        rand = safe_sjoin(
            pool_equal_area,
            bas_stress_equal_area[
                [
                    "PFAF_ID",
                    "stress_value",
                    "geometry",
                ]
            ],
            how="left",
            predicate="within",
        ).rename(
            columns={"PFAF_ID": "pfaf_id_lev08"}
        )

        rand = rand.dropna(
            subset=[
                "stress_value",
            ]
        ).copy()

        assert len(rand) == reference_n, (
            f"Expected {reference_n:,} reference points; "
            f"received {len(rand):,}"
        )

        assert not rand.geometry.duplicated().any(), (
            "Duplicate reference coordinates detected."
        )

        assert rand.geometry.within(
            conus.geometry.iloc[0]
        ).all(), "Reference locations outside CONUS."

        assert (rand["stress_value"] >= 0).all()

        print("Reference validation passed.")
        print("Reference locations outside CONUS: 0")
        print("Duplicate reference coordinates: 0")
        print("Invalid reference stress values: 0")

        rand = stable_sort_for_repro(rand)
        rand["sector"] = "Reference"

        rand.drop(
            columns=["index_right"],
            errors="ignore"
        ).to_csv(
            OUT_RANDOM,
            index=False
        )

        print(
            f"{mode}: common CONUS equal-area reference "
            f"n={len(rand):,}, CRS={rand.crs}"
        )


        print("Facility and reference preparation completed.")

        return str(OUT_JOINED), str(OUT_RANDOM)

    run_mode("ALL_BASINS")
    return SECTOR_COLOR.copy()


# Statistical analysis and visualization

def analyze_water_stress(sector_colors):
    from pathlib import Path

    import numpy as np
    import pandas as pd

    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    from scipy.stats import chi2_contingency

    # ============================================================
    # CONFIGURATION
    # ============================================================

    ROOT = Path(__file__).resolve().parents[2]

    INPUT_DIR = (
        ROOT / "final_results/water_stress_analysis"
    )

    OUT_DIR = (
        _WorkflowPath(_OUTPUT_ROOT) / "water_stress_analysis"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    FAC_FILE = (
        _WorkflowPath(_OUTPUT_ROOT) / "water_stress_analysis" / "analysis4_facilities_with_stress_ALL_BASINS.csv"
    )

    REF_FILE = (
        _WorkflowPath(_OUTPUT_ROOT) / "water_stress_analysis" / "analysis4_random_with_stress_ALL_BASINS.csv"
    )

    AQ_FILE = _WorkflowPath(_DATA_ROOT) / "AqueductStress/Aqueduct40_baseline_annual_y2023m07d05.csv"

    SECTORS = ["AI", "Power", "TRI"]

    SECTOR_NAMES = {
        "AI": "AI data centers",
        "Power": "Power plants",
        "TRI": "TRI facilities"
    }

    CATEGORIES = [-1, 0, 1, 2, 3, 4]

    CATEGORY_NAMES = {
        -1: "Arid and low water use",
         0: "Low",
         1: "Low-medium",
         2: "Medium-high",
         3: "High",
         4: "Extremely high"
    }

    PLOT_LABELS = [
        "Arid and\nlow water use",
        "Low",
        "Medium",
        "High"
    ]

    N_BOOT = 10000
    SEED = 10007

    SECTOR_COLOR = sector_colors.copy()

    # LOAD VALIDATED INPUTS
    # ============================================================

    fac = pd.read_csv(FAC_FILE, low_memory=False)
    ref = pd.read_csv(REF_FILE, low_memory=False)
    aq = pd.read_csv(AQ_FILE, low_memory=False)

    aq.columns = aq.columns.str.strip()

    aq = aq[["pfaf_id", "bws_raw", "bws_cat"]].copy()

    for col in aq.columns:
        aq[col] = pd.to_numeric(aq[col], errors="coerce")

    aq = aq.dropna(subset=["pfaf_id"])
    aq = aq.loc[aq["pfaf_id"] != -9999].copy()

    conflicts = (
        aq.groupby("pfaf_id")[["bws_raw", "bws_cat"]]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )

    assert not conflicts.any()

    aq = aq.drop_duplicates(subset=["pfaf_id"])

    def attach_categories(df):

        df = df.copy()

        df["pfaf_id_lev06"] = (
            pd.to_numeric(
                df["pfaf_id_lev08"], errors="coerce"
            ).astype("Int64") // 100
        )

        out = df.merge(
            aq,
            left_on="pfaf_id_lev06",
            right_on="pfaf_id",
            how="left",
            validate="many_to_one"
        )

        assert len(out) == len(df)

        assert out["bws_cat"].isin(CATEGORIES).all()

        assert np.isclose(
            out["stress_value"],
            out["bws_raw"],
            rtol=1e-10,
            atol=1e-12
        ).all()

        out["bws_cat"] = out["bws_cat"].astype(int)

        out["stress_category"] = (
            out["bws_cat"].map(CATEGORY_NAMES)
        )

        out["high_stress"] = (
            out["bws_cat"].isin([3, 4]).astype(int)
        )

        return out

    fac = attach_categories(fac)
    ref = attach_categories(ref)

    assert len(fac) == 37931
    assert len(ref) == 300000

    assert (
        fac.groupby("pfaf_id_lev06")["bws_cat"]
        .nunique().max() == 1
    )

    print("\nValidated facilities:", len(fac))
    print("Validated reference locations:", len(ref))

    # ============================================================
    # OFFICIAL CATEGORY DISTRIBUTIONS
    # ============================================================

    counts = pd.crosstab(
        fac["sector"],
        fac["bws_cat"]
    ).reindex(
        index=SECTORS,
        columns=CATEGORIES,
        fill_value=0
    )

    counts.loc["Reference"] = (
        ref["bws_cat"]
        .value_counts()
        .reindex(CATEGORIES, fill_value=0)
    )

    expected_counts = np.array([
        [1, 359, 215, 313, 285, 210],
        [262, 3966, 2289, 3581, 2152, 3275],
        [76, 6030, 3289, 5451, 3574, 2603],
        [27215, 91421, 38109, 56284, 29518, 57453]
    ])

    assert np.array_equal(
        counts.to_numpy(), expected_counts
    )

    percent = counts.div(
        counts.sum(axis=1), axis=0
    ) * 100

    counts.rename(
        columns=CATEGORY_NAMES
    ).to_csv(
        OUT_DIR / "official_category_counts.csv"
    )

    percent.rename(
        columns=CATEGORY_NAMES
    ).to_csv(
        OUT_DIR / "official_category_percentages.csv"
    )

    print("\nOFFICIAL CATEGORY PERCENTAGES")
    print(percent.round(4).to_string())

    # ============================================================
    # FOUR-CATEGORY AGGREGATION
    # ============================================================

    counts4 = pd.DataFrame({
        "Arid and low water use": counts[-1],
        "Low": counts[0] + counts[1],
        "Medium": counts[2],
        "High": counts[3] + counts[4]
    })

    assert (
        counts4.sum(axis=1) == counts.sum(axis=1)
    ).all()

    percent4 = counts4.div(
        counts4.sum(axis=1), axis=0
    ) * 100

    counts4.to_csv(
        OUT_DIR / "aggregated_category_counts.csv"
    )

    percent4.to_csv(
        OUT_DIR / "aggregated_category_percentages.csv"
    )

    print("\nFOUR-CATEGORY WATER STRESS DISTRIBUTION")
    print(percent4.round(4).to_string())

    # ============================================================
    # JOINT LEVEL-6 WATERSHED-CLUSTERED BOOTSTRAP
    # ============================================================

    total = pd.crosstab(
        fac["pfaf_id_lev06"],
        fac["sector"]
    ).reindex(
        columns=SECTORS,
        fill_value=0
    )

    high_fac = fac.loc[fac["high_stress"] == 1]

    high = pd.crosstab(
        high_fac["pfaf_id_lev06"],
        high_fac["sector"]
    ).reindex(
        index=total.index,
        columns=SECTORS,
        fill_value=0
    )

    total_arr = total.to_numpy(dtype=np.int64)
    high_arr = high.to_numpy(dtype=np.int64)

    assert (high_arr <= total_arr).all()

    n_basins = len(total)

    assert n_basins == 834

    reference_p = ref["high_stress"].mean()

    observed_p = (
        high_arr.sum(axis=0)
        / total_arr.sum(axis=0)
    )

    rng = np.random.default_rng(SEED)

    boot_p = np.full((N_BOOT, len(SECTORS)), np.nan)

    for i in range(N_BOOT):

        idx = rng.integers(
            0, n_basins, size=n_basins
        )

        sampled_total = total_arr[idx].sum(axis=0)
        sampled_high = high_arr[idx].sum(axis=0)

        boot_p[i] = np.divide(
            sampled_high,
            sampled_total,
            out=np.full(len(SECTORS), np.nan),
            where=sampled_total > 0
        )

    valid = (
        np.isfinite(boot_p).all(axis=1)
        & (boot_p > 0).all(axis=1)
        & (boot_p < 1).all(axis=1)
    )

    boot_p = boot_p[valid]

    assert len(boot_p) == N_BOOT

    def odds(p):
        return p / (1 - p)

    def ci(x):
        return np.percentile(x, [2.5, 97.5])

    observed_or = (
        odds(observed_p) / odds(reference_p)
    )

    boot_or = (
        odds(boot_p) / odds(reference_p)
    )

    # ============================================================
    # FACILITY VS CONUS REFERENCE RESULTS
    # ============================================================

    reference_rows = []

    for j, sec in enumerate(SECTORS):

        p_lo, p_hi = ci(boot_p[:, j] * 100)

        or_lo, or_hi = ci(boot_or[:, j])

        diff_lo, diff_hi = ci(
            (boot_p[:, j] - reference_p) * 100
        )

        reference_rows.append({
            "Sector": sec,
            "Facilities": total_arr[:, j].sum(),
            "High_stress_facilities": high_arr[:, j].sum(),
            "Occupied_Level6_basins": int(
                (total_arr[:, j] > 0).sum()
            ),
            "High_percent": observed_p[j] * 100,
            "High_percent_CI_low": p_lo,
            "High_percent_CI_high": p_hi,
            "Reference_percent": reference_p * 100,
            "Difference_pp": (
                observed_p[j] - reference_p
            ) * 100,
            "Difference_CI_low": diff_lo,
            "Difference_CI_high": diff_hi,
            "Odds_ratio": observed_or[j],
            "OR_CI_low": or_lo,
            "OR_CI_high": or_hi,
            "Bootstrap_iterations": len(boot_p),
            "Bootstrap_seed": SEED,
            "Joint_Level6_clusters": n_basins
        })

    reference_stats = pd.DataFrame(reference_rows)

    reference_stats.to_csv(
        OUT_DIR / "clustered_reference_comparisons.csv",
        index=False
    )

    print("\nCLUSTERED REFERENCE COMPARISONS")

    print(
        reference_stats[
            [
                "Sector",
                "High_percent",
                "Odds_ratio",
                "OR_CI_low",
                "OR_CI_high"
            ]
        ].round(6).to_string(index=False)
    )

    # ============================================================
    # PAIRWISE SECTOR COMPARISONS
    # ============================================================

    pairwise_rows = []

    for a, b in [(0, 1), (0, 2), (1, 2)]:

        pair_or = (
            odds(observed_p[a])
            / odds(observed_p[b])
        )

        pair_boot_or = (
            odds(boot_p[:, a])
            / odds(boot_p[:, b])
        )

        or_lo, or_hi = ci(pair_boot_or)

        diff_lo, diff_hi = ci(
            (boot_p[:, a] - boot_p[:, b]) * 100
        )

        pairwise_rows.append({
            "Comparison": f"{SECTORS[a]} vs {SECTORS[b]}",
            "Difference_pp": (
                observed_p[a] - observed_p[b]
            ) * 100,
            "Difference_CI_low": diff_lo,
            "Difference_CI_high": diff_hi,
            "Odds_ratio": pair_or,
            "OR_CI_low": or_lo,
            "OR_CI_high": or_hi,
            "CI_excludes_one": bool(
                or_lo > 1 or or_hi < 1
            )
        })

    pairwise_stats = pd.DataFrame(pairwise_rows)

    pairwise_stats.to_csv(
        OUT_DIR / "clustered_pairwise_comparisons.csv",
        index=False
    )

    print("\nCLUSTERED PAIRWISE COMPARISONS")
    print(pairwise_stats.round(6).to_string(index=False))

    # ============================================================
    # CONVENTIONAL STATISTICS - SUPPLEMENTARY
    # ============================================================

    nominal_rows = []

    def nominal_test(label, scale, table):

        table = np.asarray(table)

        table = table[:, table.sum(axis=0) > 0]

        chi2, p, df, expected = chi2_contingency(
            table,
            correction=False
        )

        v = np.sqrt(
            chi2 / (
                table.sum()
                * min(table.shape[0]-1, table.shape[1]-1)
            )
        )

        nominal_rows.append({
            "Comparison": label,
            "Scale": scale,
            "Chi_square": chi2,
            "df": df,
            "Nominal_p_value": p,
            "Cramers_V": v,
            "Minimum_expected_count": expected.min(),
            "Cluster_adjusted": False
        })

    def binary_counts(tab):

        h = tab[[3, 4]].sum(axis=1)
        n = tab.sum(axis=1)

        return np.column_stack([h, n-h])

    for sec in SECTORS:

        tab = counts.loc[[sec, "Reference"]]

        nominal_test(
            f"{sec} vs Reference: four categories",
            "Facility",
            counts4.loc[[sec, "Reference"]].to_numpy()
        )

        nominal_test(
            f"{sec} vs Reference: high vs other",
            "Facility",
            binary_counts(tab)
        )

    nominal_test(
        "Three sectors: four categories",
        "Facility",
        counts4.loc[SECTORS].to_numpy()
    )

    nominal_test(
        "Three sectors: high vs other",
        "Facility",
        binary_counts(counts.loc[SECTORS])
    )

    for a, b in [(0, 1), (0, 2), (1, 2)]:

        tab = counts.loc[[SECTORS[a], SECTORS[b]]]

        nominal_test(
            f"{SECTORS[a]} vs {SECTORS[b]}: high vs other",
            "Facility",
            binary_counts(tab)
        )

    # ============================================================
    # WATERSHED SENSITIVITY
    # ============================================================

    sensitivity_rows = []

    for level, basin_col in [
        ("Level-8", "pfaf_id_lev08"),
        ("Level-6", "pfaf_id_lev06")
    ]:

        assert (
            fac.groupby(basin_col)["bws_cat"]
            .nunique().max() == 1
        )

        unique = fac.drop_duplicates(
            subset=["sector", basin_col]
        )

        tab = pd.crosstab(
            unique["sector"],
            unique["bws_cat"]
        ).reindex(
            index=SECTORS,
            columns=CATEGORIES,
            fill_value=0
        )

        tab.rename(
            columns=CATEGORY_NAMES
        ).to_csv(
            OUT_DIR / f"{level}_category_counts.csv"
        )

        tab.div(
            tab.sum(axis=1), axis=0
        ).mul(100).rename(
            columns=CATEGORY_NAMES
        ).to_csv(
            OUT_DIR / f"{level}_category_percentages.csv"
        )

        for j, sec in enumerate(SECTORS):

            n = int(tab.loc[sec].sum())
            h = int(tab.loc[sec, [3, 4]].sum())

            sensitivity_rows.append({
                "Scale": level,
                "Sector": sec,
                "Occupied_watersheds": n,
                "High_stress_watersheds": h,
                "Watershed_high_percent": h / n * 100,
                "Facility_high_percent": observed_p[j] * 100,
                "Difference_pp": (
                    h / n - observed_p[j]
                ) * 100
            })

        tab4 = pd.DataFrame({
            "Arid and low water use": tab[-1],
            "Low": tab[0] + tab[1],
            "Medium": tab[2],
            "High": tab[3] + tab[4]
        })

        tab4.to_csv(
            OUT_DIR / f"{level}_aggregated_counts.csv"
        )

        tab4.div(
            tab4.sum(axis=1), axis=0
        ).mul(100).to_csv(
            OUT_DIR / f"{level}_aggregated_percentages.csv"
        )

        nominal_test(
            "Three sectors: four categories",
            level,
            tab4.to_numpy()
        )

        nominal_test(
            "Three sectors: high vs other",
            level,
            binary_counts(tab)
        )

    pd.DataFrame(sensitivity_rows).to_csv(
        OUT_DIR / "watershed_sensitivity.csv",
        index=False
    )

    pd.DataFrame(nominal_rows).to_csv(
        OUT_DIR / "supplementary_nominal_statistics.csv",
        index=False
    )

    # ============================================================
    # SAVE VALIDATED OFFICIAL CATEGORY ASSIGNMENTS
    # ============================================================

    fac.to_csv(
        OUT_DIR / "facilities_with_water_stress.csv",
        index=False
    )

    ref.to_csv(
        OUT_DIR / "reference_with_water_stress.csv",
        index=False
    )

    pd.DataFrame(
        boot_p,
        columns=SECTORS
    ).to_csv(
        OUT_DIR / "bootstrap_exposure_replicates.csv",
        index=False
    )

    # ============================================================

    # PUBLICATION FIGURE 4
    # ============================================================

    from matplotlib.colors import to_rgb
    from matplotlib.ticker import FormatStrFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.linewidth": 1.0,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42
    })

    fig, axes = plt.subplots(
        3, 1,
        figsize=(9.5, 7.8),
        sharex=False,
        sharey=True
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.95,
        bottom=0.12,
        hspace=0.32
    )

    x = np.arange(4)

    width = 0.22
    offset = 0.18

    labels = [
        "Arid/low use",
        "Low",
        "Medium",
        "High"
    ]

    reference_values = (
        percent4.loc["Reference"].to_numpy() / 100
    )

    for i, sec in enumerate(SECTORS):

        ax = axes[i]

        observed_values = (
            percent4.loc[sec].to_numpy() / 100
        )

        sector_color = SECTOR_COLOR[sec]

        rgb = np.array(to_rgb(sector_color))

        reference_color = tuple(
            0.30 * rgb + 0.70 * np.ones(3)
        )

        ax.bar(
            x - offset,
            observed_values,
            width=width,
            color=sector_color,
            edgecolor="black",
            linewidth=0.9,
            zorder=3
        )

        ax.bar(
            x + offset,
            reference_values,
            width=width,
            color=reference_color,
            edgecolor="#999999",
            linewidth=0.9,
            hatch="//",
            zorder=3
        )

        for k in range(4):

            ax.text(
                x[k] - offset,
                observed_values[k] + 0.025,
                f"{observed_values[k]*100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10
            )

            ax.text(
                x[k] + offset,
                reference_values[k] + 0.025,
                f"{reference_values[k]*100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                color="dimgray"
            )

        stats = reference_stats.loc[
            reference_stats["Sector"] == sec
        ].iloc[0]

        nominal = pd.read_csv(
            OUT_DIR / "supplementary_nominal_statistics.csv"
        )

        chi = nominal.loc[
            (nominal["Comparison"] ==
             f"{sec} vs Reference: four categories")
            & (nominal["Scale"] == "Facility")
        ].iloc[0]

        p = chi["Nominal_p_value"]

        p_text = (
            "p < 0.001" if p < 0.001
            else f"p = {p:.3f}"
        )

        annotation = (
            f"$\\chi^2$ = {chi['Chi_square']:.1f}, "
            f"{p_text}\n"
            f"OR(high) = {stats['Odds_ratio']:.2f} "
            f"[{stats['OR_CI_low']:.2f}, "
            f"{stats['OR_CI_high']:.2f}]"
        )

        ax.text(
            0.015, 0.96,
            annotation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={
                "boxstyle": "round,pad=0.20",
                "facecolor": "white",
                "edgecolor": "black",
                "linewidth": 0.8
            }
        )

        ax.set_title(
            SECTOR_NAMES[sec],
            fontweight="bold",
            pad=5
        )

        ax.set_ylim(0, 1.0)

        ax.set_yticks([0.0, 0.5, 1.0])

        ax.yaxis.set_major_formatter(
            FormatStrFormatter("%.1f")
        )

        ax.set_xticks(x)

        ax.set_xticklabels(labels)

        ax.set_xlim(-0.5, 3.5)

        ax.grid(
            axis="y",
            color="#e6e6e6",
            linewidth=0.6,
            zorder=0
        )

        for spine in ax.spines.values():
            spine.set_visible(True)

        ax.tick_params(
            axis="both",
            length=4
        )

    fig.supylabel(
        "Proportion of locations",
        x=0.025,
        fontweight="bold",
        fontsize=12
    )

    legend_handles = [
        Patch(
            facecolor="#d9d9d9",
            edgecolor="black",
            label="Facilities"
        ),
        Patch(
            facecolor="#eeeeee",
            edgecolor="#999999",
            hatch="//",
            label="Common CONUS reference"
        )
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.015),
        ncol=2,
        frameon=False,
        fontsize=11
    )

    png_file = OUT_DIR / "Figure6_basin_scale_water_stress.png"

    pdf_file = OUT_DIR / "Figure6_basin_scale_water_stress.pdf"

    fig.savefig(
        png_file,
        dpi=600,
        facecolor="white"
    )

    fig.savefig(
        pdf_file,
        facecolor="white"
    )

    plt.close(fig)

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETE")
    print("=" * 75)

    print("Occupied Level-6 watersheds:", n_basins)
    print("Valid bootstrap iterations:", len(boot_p))
    print("Reference high stress:", reference_p * 100)

    print("\nSaved PNG:", png_file)
    print("Saved PDF:", pdf_file)

    print("\nOUTPUT FILES")

    for path in sorted(OUT_DIR.iterdir()):
        print(path.name)

    print("\nWater stress analysis completed successfully")


def main():
    sector_colors = prepare_water_stress_data()
    analyze_water_stress(sector_colors)


if __name__ == "__main__":
    main()
