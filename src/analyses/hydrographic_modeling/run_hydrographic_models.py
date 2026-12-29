from pathlib import Path
from datetime import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from scipy.stats import t
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter


# =========================================================
# 1. CONFIGURATION
# =========================================================

INPUT_DIR = None

DEST = None

SRC = Path(__file__).resolve().parent

H = [
    "log_river_distance",
    "log_lake_distance"
]

S = [
    "log_population_density",
    "developed_land_10pp"
]

MODELS = {
    "M1_hydrographic": H,
    "M2_development": S,
    "M3_combined": H + S
}

M1, M2, M3 = MODELS

ANALYSES = {
    "A_AI": (
        "AI_matched",
        "AI vs. random",
        2722,
        1361,
        215
    ),

    "A_Power": (
        "Power_matched",
        "Power vs. random",
        30356,
        15178,
        767
    ),

    "A_TRI": (
        "TRI_matched",
        "TRI vs. random",
        40894,
        20447,
        713
    ),

    "B_AI_vs_Power": (
        "AI_vs_Power",
        "AI vs. power",
        4786,
        349,
        196
    ),

    "B_AI_vs_TRI": (
        "AI_vs_TRI",
        "AI vs. TRI",
        9500,
        385,
        211
    )
}

FIT_FILES = [
    "matched_hydrographic_regression.py",
    "cross_sector_hydrographic_regression.py"
]

CLUSTER_FILE = "clustered_hydrographic_inference.py"

MAPPING_FILES = [
    "hydrobasins_level8_level6_mapping.csv",
    "national_watershed_cluster_linkage.csv",
    "regression_cluster_structure.csv"
]


# =========================================================
# 2. VALIDATION UTILITIES
# =========================================================

def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def replace_exact(source, old, new):

    check(
        source.count(old) == 1,
        f"Unexpected source code: {old}"
    )

    return source.replace(old, new, 1)


# =========================================================
# 3. ADAPT ORIGINAL REGRESSION SCRIPTS
# =========================================================



# =========================================================
# 4. ADAPT WATERSHED-CLUSTERED INFERENCE
# =========================================================



# =========================================================
# 5. EXECUTE SCRIPT WITH LOGGING
# =========================================================

def run_script(path, log, *args):

    command = [
        sys.executable,
        "-u",
        str(path),
        *args
    ]

    print(
        "\nRUNNING:",
        " ".join(command),
        flush=True
    )

    with log.open("w") as logfile:

        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        ) as process:

            for line in process.stdout:

                print(
                    line,
                    end="",
                    flush=True
                )

                logfile.write(line)

            status = process.wait()

    check(
        status == 0,
        f"Execution failed. Inspect {log}"
    )


# =========================================================
# 6. VALIDATE MODEL-READY DATASETS
# =========================================================

def validate_datasets(eda, reg):

    datasets = {}
    summary = []

    mapping = pd.read_csv(
        reg / MAPPING_FILES[0]
    )

    linkage = pd.read_csv(
        reg / MAPPING_FILES[1]
    )

    check(
        mapping["HYBAS_ID"].is_unique,
        "Duplicate watershed mapping"
    )

    check(
        linkage["location_id"].is_unique,
        "Duplicate location linkage"
    )

    parents = mapping.set_index(
        "HYBAS_ID"
    )["HYBAS_ID_lev06"]

    print("\n===== DATASET VALIDATION =====")

    for analysis, info in ANALYSES.items():

        prefix, label, n, strata_n, G = info

        path = eda / (
            f"model_ready_{analysis}_1000m.csv"
        )

        data = pd.read_csv(
            path,
            float_precision="round_trip"
        )

        matched = analysis.startswith("A_")

        stratum = (
            "pair_id" if matched else "HYBAS_ID"
        )

        outcome = (
            "is_observed" if matched else "is_ai"
        )

        check(
            len(data) == n,
            f"{analysis}: incorrect sample size"
        )

        check(
            data["location_id"].is_unique,
            f"{analysis}: duplicate locations"
        )

        check(
            data["buffer_radius_m"].eq(1000).all(),
            f"{analysis}: invalid buffer radius"
        )

        check(
            data["inside_conus"].eq(True).all(),
            f"{analysis}: non-CONUS observations"
        )

        check(
            np.isfinite(
                data[H + S].to_numpy(float)
            ).all(),
            f"{analysis}: invalid predictors"
        )

        check(
            data[outcome].isin([0, 1]).all(),
            f"{analysis}: invalid outcome"
        )

        check(
            data["HYBAS_ID"].notna().all(),
            f"{analysis}: missing watershed"
        )

        check(
            data[stratum].notna().all(),
            f"{analysis}: missing stratum"
        )

        check(
            data["population_density_km2"].ge(0).all(),
            f"{analysis}: negative population density"
        )

        check(
            data["developed_land_pct"]
            .between(0, 100 + 1e-8).all(),
            f"{analysis}: invalid developed land"
        )

        check(
            data["nlcd_land_area_km2"].gt(0).all(),
            f"{analysis}: invalid land area"
        )

        # Verify existing predictor transformations.

        transformations = {
            "log_river_distance":
                np.log1p(data["dist_river_km"]),

            "log_lake_distance":
                np.log1p(data["dist_lake_km"]),

            "log_population_density":
                np.log1p(data["population_density_km2"]),

            "developed_land_10pp":
                data["developed_land_pct"] / 10
        }

        for predictor, expected in transformations.items():

            np.testing.assert_allclose(
                data[predictor],
                expected,
                atol=1e-8,
                rtol=1e-8
            )

        grouped = data.groupby(
            stratum,
            sort=True
        )

        check(
            grouped.ngroups == strata_n,
            f"{analysis}: incorrect strata"
        )

        check(
            grouped[outcome].nunique().eq(2).all(),
            f"{analysis}: invalid conditioning groups"
        )

        check(
            grouped["HYBAS_ID"].nunique().eq(1).all(),
            f"{analysis}: mixed watersheds"
        )

        if matched:

            check(
                grouped.size().eq(2).all(),
                f"{analysis}: broken matched pairs"
            )

            check(
                grouped[outcome].sum().eq(1).all(),
                f"{analysis}: invalid matched outcomes"
            )

        linked = data[
            ["location_id", "HYBAS_ID"]
        ].merge(
            linkage[
                [
                    "location_id",
                    "HYBAS_ID",
                    "HYBAS_ID_lev06"
                ]
            ],
            on=["location_id", "HYBAS_ID"],
            how="left",
            validate="one_to_one"
        )

        check(
            linked["HYBAS_ID_lev06"].notna().all(),
            f"{analysis}: missing Level 6 linkage"
        )

        np.testing.assert_array_equal(
            data["HYBAS_ID"].map(parents),
            linked["HYBAS_ID_lev06"]
        )

        check(
            linked["HYBAS_ID_lev06"].nunique() == G,
            f"{analysis}: incorrect Level 6 clusters"
        )

        datasets[analysis] = data

        summary.append({
            "analysis": analysis,
            "comparison": label,
            "observations": n,
            "conditioning_strata": strata_n,
            "level6_clusters": G,
            "validation": "PASS"
        })

        print(
            f"{label}: "
            f"{n:,} observations | "
            f"{strata_n:,} strata | "
            f"{G} clusters | PASS"
        )

    pd.DataFrame(summary).to_csv(
        reg / "sample_validation.csv",
        index=False
    )

    return datasets


# =========================================================
# 7. MODEL COMPARISON AND TABLE 3
# =========================================================

def compare_models(run):

    reg = run / "regression_analysis"
    out = run / "manuscript_outputs"


    records = []
    all_diagnostics = []

    print("\n===== MODEL COMPARISON =====")

    for analysis, info in ANALYSES.items():

        prefix, label, n, strata_n, G = info

        diagnostics = pd.read_csv(
            reg / f"{prefix}_model_diagnostics.csv"
        )

        estimator_validation = pd.read_csv(
            reg / f"{prefix}_estimator_validation.csv"
        )


        check(
            len(diagnostics) == 3,
            f"{analysis}: expected three models"
        )

        check(
            set(diagnostics["model"]) == set(MODELS),
            f"{analysis}: incorrect models"
        )

        check(
            len(estimator_validation) == 3
            and estimator_validation["validation"]
            .eq("PASS").all(),
            f"{analysis}: estimator validation failed"
        )

        check(
            diagnostics["records"].eq(n).all(),
            f"{analysis}: sample inconsistency"
        )

        check(
            diagnostics["null_log_likelihood"]
            .nunique() == 1,
            f"{analysis}: inconsistent null likelihood"
        )

        stratum_column = (
            "matched_pairs"
            if analysis.startswith("A_")
            else "watersheds"
        )

        check(
            diagnostics[stratum_column]
            .eq(strata_n).all(),
            f"{analysis}: inconsistent strata"
        )

        parameter_counts = {
            M1: 2,
            M2: 2,
            M3: 4
        }

        check(
            diagnostics["predictors"].eq(
                diagnostics["model"].map(
                    parameter_counts
                )
            ).all(),
            f"{analysis}: incorrect parameter count"
        )

        # Independent AIC verification.

        recalculated_aic = (
            -2 * diagnostics["log_likelihood"]
            + 2 * diagnostics["predictors"]
        )

        np.testing.assert_allclose(
            diagnostics["conditional_AIC"],
            recalculated_aic,
            atol=1e-7,
            rtol=0
        )

        d = diagnostics.set_index("model")

        aic1 = float(
            d.loc[M1, "conditional_AIC"]
        )

        aic2 = float(
            d.loc[M2, "conditional_AIC"]
        )

        aic3 = float(
            d.loc[M3, "conditional_AIC"]
        )

        ll1 = float(
            d.loc[M1, "log_likelihood"]
        )

        ll2 = float(
            d.loc[M2, "log_likelihood"]
        )

        ll3 = float(
            d.loc[M3, "log_likelihood"]
        )

        check(
            ll3 >= max(ll1, ll2) - 1e-7,
            f"{analysis}: invalid nested likelihood"
        )

        # Additional hydrographic information:
        # improvement after adding H to S.

        additional_H = aic2 - aic3

        # Additional development information:
        # improvement after adding S to H.

        additional_S = aic1 - aic3

        records.append({
            "analysis": analysis,
            "comparison": label,
            "observations": n,
            "conditioning_strata": strata_n,
            "level6_clusters": G,

            "M1_AIC": aic1,
            "M2_AIC": aic2,
            "M3_AIC": aic3,

            "additional_H_AIC_improvement":
                additional_H,

            "additional_S_AIC_improvement":
                additional_S,

            "M1_minus_M2_AIC":
                aic1 - aic2,

            "lowest_AIC_model":
                min(
                    MODELS,
                    key=lambda m:
                        d.loc[m, "conditional_AIC"]
                )
        })

        all_diagnostics.append(diagnostics)




    table = pd.DataFrame(records)

    check(
        len(table) == 5,
        "Expected five analytical comparisons"
    )

    table.to_csv(
        out / "Table3_model_comparison.csv",
        index=False
    )

    pd.concat(
        all_diagnostics,
        ignore_index=True
    ).to_csv(
        reg / "all_model_diagnostics.csv",
        index=False
    )


    print("\n===== TABLE 3 =====")

    print(
        table.round(4).to_string(index=False)
    )


# =========================================================
# 8. HYDROGRAPHIC ODDS RATIOS
# =========================================================

def summarize_associations(run, datasets):

    reg = run / "regression_analysis"
    out = run / "manuscript_outputs"

    clustered = pd.read_csv(
        reg / "watershed_clustered_regression_results.csv"
    )


    check(
        len(clustered) == 40,
        "Expected 40 coefficient estimates"
    )

    check(
        clustered["watershed_level"].eq(6).all(),
        "Unexpected clustering level"
    )

    check(
        not clustered.duplicated(
            ["analysis", "model", "predictor"]
        ).any(),
        "Duplicate coefficient estimates"
    )

    check(
        np.isfinite(
            clustered[
                ["coefficient", "clustered_se", "p_value"]
            ]
        ).all().all(),
        "Invalid coefficient or uncertainty estimate"
    )

    check(
        clustered["clustered_se"].gt(0).all(),
        "Nonpositive standard error"
    )

    check(
        clustered["p_value"].between(0, 1).all(),
        "Invalid p-value"
    )




    records = []

    for analysis, data in datasets.items():

        for predictor in H:

            # Preserve the prior interquartile contrast
            # convention on the transformed scale.

            q25, q75 = np.quantile(
                data[predictor],
                [.25, .75]
            )

            delta = q75 - q25

            check(
                delta > 0,
                f"{analysis}: invalid IQR"
            )

            for model in [M1, M3]:

                row = clustered.loc[
                    clustered["analysis"].eq(analysis)
                    & clustered["model"].eq(model)
                    & clustered["predictor"].eq(
                        predictor
                    )
                ]

                check(
                    len(row) == 1,
                    "Missing hydrographic estimate"
                )

                row = row.iloc[0]

                beta = float(row["coefficient"])

                se = float(row["clustered_se"])

                G = int(row["clusters"])

                check(
                    G == ANALYSES[analysis][4],
                    "Incorrect cluster count"
                )

                df = G - 1

                critical = t.ppf(.975, df)

                log_or = beta * delta

                contrast_se = se * delta

                OR = np.exp(log_or)

                lower = np.exp(
                    log_or - critical * contrast_se
                )

                upper = np.exp(
                    log_or + critical * contrast_se
                )

                p_value = 2 * t.sf(
                    abs(log_or / contrast_se),
                    df
                )

                np.testing.assert_allclose(
                    p_value,
                    row["p_value"],
                    atol=1e-12,
                    rtol=1e-7
                )

                records.append({
                    "analysis": analysis,

                    "comparison":
                        ANALYSES[analysis][1],

                    "model": model,
                    "predictor": predictor,

                    "q25_km": np.expm1(q25),
                    "q75_km": np.expm1(q75),

                    "clusters": G,

                    "coefficient": beta,
                    "clustered_se": se,

                    "odds_ratio": OR,
                    "ci_lower": lower,
                    "ci_upper": upper,

                    "p_value": p_value
                })

    results = pd.DataFrame(records)

    check(
        len(results) == 20,
        "Expected 20 hydrographic contrasts"
    )

    # FDR correction separately within M1 and M3.
    # Five comparisons x two distances = ten tests.

    results["q_value"] = np.nan

    for model in [M1, M3]:

        mask = results["model"].eq(model)

        check(
            mask.sum() == 10,
            "Incorrect FDR testing family"
        )

        results.loc[mask, "q_value"] = multipletests(
            results.loc[mask, "p_value"],
            method="fdr_bh"
        )[1]

    results["fdr_significant"] = (
        results["q_value"] < .05
    )

    check(
        results["q_value"].notna().all(),
        "Missing adjusted p-values"
    )

    check(
        np.isfinite(
            results[
                ["odds_ratio", "ci_lower", "ci_upper"]
            ]
        ).all().all(),
        "Invalid odds ratio or confidence interval"
    )

    check(
        results["ci_lower"].gt(0).all(),
        "Nonpositive confidence limit"
    )

    check(
        (
            results["ci_lower"]
            <= results["odds_ratio"]
        ).all(),
        "Invalid lower confidence limit"
    )

    check(
        (
            results["ci_upper"]
            >= results["odds_ratio"]
        ).all(),
        "Invalid upper confidence limit"
    )

    results.to_csv(
        out / "Figure_hydrographic_associations_data.csv",
        index=False
    )

    print("\n===== HYDROGRAPHIC ASSOCIATIONS =====")

    print(
        results[
            [
                "comparison",
                "model",
                "predictor",
                "q25_km",
                "q75_km",
                "odds_ratio",
                "ci_lower",
                "ci_upper",
                "q_value"
            ]
        ].round(5).to_string(index=False)
    )

    return results


# =========================================================
# 9. GENERATE REVISED MANUSCRIPT FIGURE
# =========================================================



# =========================================================
# 10. MAIN WORKFLOW
# =========================================================

def main():


    import argparse

    global INPUT_DIR, DEST

    parser = argparse.ArgumentParser(
        description="Reproduce the three-model hydrographic analysis."
    )

    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory containing validated analytical inputs."
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for locally generated results."
    )

    args = parser.parse_args()

    INPUT_DIR = args.input_dir.expanduser().resolve()
    DEST = args.output_dir.expanduser().resolve()

    check(
        not sys.flags.optimize,
        "Do not execute Python using -O"
    )

    input_eda = INPUT_DIR / "exploratory_analysis"
    input_reg = INPUT_DIR / "regression_analysis"

    inputs = [
        input_eda / f"model_ready_{a}_1000m.csv"
        for a in ANALYSES
    ]

    inputs += [
        input_eda / "model_specification.json"
    ]

    inputs += [
        input_reg / name
        for name in MAPPING_FILES
    ]



    inputs += [
        SRC / name
        for name in FIT_FILES + [CLUSTER_FILE]
    ]

    for path in inputs:
        check(path.is_file(), f"Missing: {path}")

    input_hashes = {
        str(path): sha256(path)
        for path in inputs
    }

    # Create separate run directory.
    # Never overwrite the original analysis.

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run = DEST / f"run_{timestamp}"

    eda = run / "exploratory_analysis"
    reg = run / "regression_analysis"
    out = run / "manuscript_outputs"
    code = run / "scripts"
    logs = run / "logs"

    for directory in [
        eda, reg, out, code, logs
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=False
        )

    print("\n===== REVISED THREE-MODEL ANALYSIS =====")

    print("Output directory:", run)

    # Copy existing model-ready datasets.

    for analysis in ANALYSES:

        filename = (
            f"model_ready_{analysis}_1000m.csv"
        )

        shutil.copy2(
            input_eda / filename,
            eda / filename
        )

        check(
            sha256(input_eda / filename)
            == sha256(eda / filename),
            f"Dataset copy failed: {filename}"
        )

    # Copy existing watershed mapping files.

    for filename in MAPPING_FILES:

        shutil.copy2(
            input_reg / filename,
            reg / filename
        )

        check(
            sha256(input_reg / filename)
            == sha256(reg / filename),
            f"Mapping copy failed: {filename}"
        )

    # Define only M1, M2, and M3.

    config = json.loads(
        (
            input_eda / "model_specification.json"
        ).read_text()
    )

    config["primary_model"] = M3

    config["baseline_model"] = M1

    config["model_specifications"] = MODELS

    config["regression_fitted"] = False

    config["uncertainty_strategy"] = (
        "HydroBASINS Level 6 watershed-clustered "
        "inference only"
    )

    config.pop("extended_model", None)

    config.pop("sensitivity_model", None)

    (eda / "model_specification.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    # Prepare validated copies of original estimators.

    for name in FIT_FILES + [CLUSTER_FILE]:

        source = (SRC / name).read_text()

        revised_source = source

        # Verify source syntax before execution.

        compile(
            revised_source,
            str(code / name),
            "exec"
        )

        (code / name).write_text(revised_source)

    print("Revised models:")

    for name, predictors in MODELS.items():
        print(name, predictors)

    datasets = validate_datasets(
        eda,
        reg
    )

    # Fit the three facility-random comparisons.

    for sector in ["AI", "Power", "TRI"]:

        run_script(
            code / FIT_FILES[0],
            logs / f"matched_{sector}.log",
            "--sector",
            sector
        )

    # Fit the two cross-sector comparisons.

    for sector in ["Power", "TRI"]:

        run_script(
            code / FIT_FILES[1],
            logs / f"cross_sector_{sector}.log",
            "--comparison",
            sector
        )

    # Calculate Level 6 watershed-clustered inference.

    run_script(
        code / CLUSTER_FILE,
        logs / "clustered_inference.log"
    )

    # Generate Table 3.

    compare_models(run)

    # Calculate hydrographic odds ratios.

    associations = summarize_associations(
        run,
        datasets
    )

    # Generate revised manuscript figure.

    run_script(
        SRC / "plot_hydrographic_associations.py",
        logs / "publication_figure.log",
        "--run-dir",
        str(run)
    )

    # Confirm original input integrity.

    for path, digest in input_hashes.items():

        check(
            sha256(Path(path)) == digest,
            f"Original input changed: {path}"
        )

    config["regression_fitted"] = True

    (eda / "model_specification.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    (reg / "input_sha256.json").write_text(
        json.dumps(input_hashes, indent=2) + "\n"
    )

    (run / "SUCCESS.txt").write_text(
        "All 15 regression models validated.\n"
        "HydroBASINS Level 6 clustering completed.\n"
        "20 hydrographic contrasts generated.\n"
        "Original inputs unchanged.\n"
    )

    print("\n===== FINAL VALIDATION =====")

    print("Analytical comparisons: 5")
    print("Model specifications: 3")
    print("Regression models: 15")
    print("Clustered coefficient estimates: 40")
    print("Hydrographic contrasts: 20")
    print("Restricted cubic splines: NONE")
    print("Additional sensitivity models: NONE")
    print("Original research files modified: NO")

    print("\nALL VALIDATIONS PASSED")

    print("\nManuscript outputs:", out)


if __name__ == "__main__":
    main()
