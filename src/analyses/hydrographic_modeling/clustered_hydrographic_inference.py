"""
Watershed-clustered inference for conditional logistic regression.

Primary clustering: HydroBASINS Level 6.
Primary clustering: HydroBASINS Level 6 only.

Previously validated regression coefficients are retained.
No regression models are refitted.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.special import expit
from scipy.stats import t
from statsmodels.discrete.conditional_models import ConditionalLogit

ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT / "exploratory_analysis"
REG = ROOT / "regression_analysis"

print("\n=== STEP 17.4.3: WATERSHED-CLUSTERED INFERENCE ===", flush=True)

# ---------------------------------------------------------
# 1. Load previously validated model specifications
# ---------------------------------------------------------

with open(EDA / "model_specification.json") as f:
    config = json.load(f)

models = config["model_specifications"]
primary_model = config["primary_model"]

analyses = {
    "A_AI": "AI_matched",
    "A_Power": "Power_matched",
    "A_TRI": "TRI_matched",
    "B_AI_vs_Power": "AI_vs_Power",
    "B_AI_vs_TRI": "AI_vs_TRI",
}

mapping = pd.read_csv(
    REG / "hydrobasins_level8_level6_mapping.csv"
)

structure = pd.read_csv(
    REG / "regression_cluster_structure.csv"
)

linkage = pd.read_csv(
    REG / "national_watershed_cluster_linkage.csv"
)

assert mapping["HYBAS_ID"].is_unique
assert linkage["location_id"].is_unique
assert len(mapping) == 22533
assert len(linkage) == 75864
assert len(structure) == 10
assert structure["validation"].eq("PASS").all()

results = []
diagnostics = []
covariance_records = []
influence_records = []

# ---------------------------------------------------------
# 2. Process all five analytical comparisons
# ---------------------------------------------------------

for analysis, prefix in analyses.items():

    print(f"\n=== {analysis} ===", flush=True)

    df = pd.read_csv(
        EDA / f"model_ready_{analysis}_1000m.csv"
    )

    previous = pd.read_csv(
        REG / f"{prefix}_regression_preliminary.csv"
    )

    previous_diag = pd.read_csv(
        REG / f"{prefix}_model_diagnostics.csv"
    )

    previous_validation = pd.read_csv(
        REG / f"{prefix}_estimator_validation.csv"
    )

    assert len(previous_validation) == 3
    assert previous_validation["validation"].eq("PASS").all()
    assert df["location_id"].is_unique

    # Recover verified Level 6 watershed assignments.

    expected = df[["location_id", "HYBAS_ID"]].merge(
        linkage[
            ["location_id", "HYBAS_ID", "HYBAS_ID_lev06"]
        ],
        on=["location_id", "HYBAS_ID"],
        how="left",
        validate="one_to_one",
    )

    assert expected["HYBAS_ID_lev06"].notna().all()

    df["HYBAS_ID_lev06"] = (
        expected["HYBAS_ID_lev06"].to_numpy()
    )

    parent = df["HYBAS_ID"].map(
        mapping.set_index("HYBAS_ID")["HYBAS_ID_lev06"]
    )

    np.testing.assert_array_equal(
        parent.to_numpy(),
        df["HYBAS_ID_lev06"].to_numpy(),
    )

    matched = analysis.startswith("A_")

    strata = "pair_id" if matched else "HYBAS_ID"
    outcome = "is_observed" if matched else "is_ai"

    df = df.sort_values(
        [strata, outcome]
    ).reset_index(drop=True)

    assert df[outcome].isin([0, 1]).all()

    grouped = df.groupby(strata, sort=True)

    assert grouped["HYBAS_ID"].nunique().eq(1).all()
    assert grouped["HYBAS_ID_lev06"].nunique().eq(1).all()

    strata_clusters = grouped[
        ["HYBAS_ID", "HYBAS_ID_lev06"]
    ].first()

    n_strata = len(strata_clusters)

    if matched:
        assert grouped.size().eq(2).all()
        assert grouped[outcome].sum().eq(1).all()
    else:
        assert grouped[outcome].nunique().eq(2).all()

    # -----------------------------------------------------
    # 3. Recover coefficients and conditional score vectors
    # -----------------------------------------------------

    for model_name, predictors in models.items():

        print(f"\nModel: {model_name}", flush=True)

        old = (
            previous.loc[previous["model"] == model_name]
            .set_index("predictor")
            .loc[predictors]
        )

        beta = old["coefficient"].to_numpy(dtype=float)
        old_se = old["model_based_se"].to_numpy(dtype=float)
        old_or = old["odds_ratio"].to_numpy(dtype=float)

        old_ll = float(
            previous_diag.loc[
                previous_diag["model"] == model_name,
                "log_likelihood"
            ].iloc[0]
        )

        X = df[predictors].to_numpy(dtype=float)
        y = df[outcome].to_numpy(dtype=int)

        assert np.isfinite(X).all()
        assert np.isfinite(beta).all()

        if matched:

            # Observed minus matched random predictors.

            observed = df.loc[
                df[outcome] == 1, predictors
            ].to_numpy(dtype=float)

            random = df.loc[
                df[outcome] == 0, predictors
            ].to_numpy(dtype=float)

            D = observed - random
            eta = D @ beta

            scores = D * expit(-eta)[:, None]

            weights = expit(eta) * expit(-eta)

            information = D.T @ (
                weights[:, None] * D
            )

            ll = -np.logaddexp(0, -eta).sum()

            total_score = D.T @ expit(-eta)

        else:

            # Within-watershed centering and RMS scaling
            # improve numerical conditioning without
            # changing the conditional likelihood.

            centered = (
                df[predictors]
                - grouped[predictors].transform("mean")
            ).to_numpy(dtype=float)

            scale = np.sqrt(
                np.mean(centered ** 2, axis=0)
            )

            assert np.all(scale > 0)

            Z = centered / scale
            beta_scaled = beta * scale

            group_ids = df[strata].to_numpy()

            conditional = ConditionalLogit(
                y,
                Z,
                groups=group_ids,
            )

            ll = conditional.loglike(beta_scaled)

            total_score = (
                conditional.score(beta_scaled) * scale
            )

            hessian = conditional.hessian(beta_scaled)

            information = (
                -hessian * np.outer(scale, scale)
            )

            score_list = []

            for _, indices in grouped.indices.items():

                local = ConditionalLogit(
                    y[indices],
                    Z[indices],
                    groups=np.zeros(len(indices), dtype=int),
                )

                local_score = (
                    local.score(beta_scaled) * scale
                )

                score_list.append(local_score)

            scores = np.asarray(score_list)

        # -------------------------------------------------
        # 4. Validate recovered likelihood and information
        # -------------------------------------------------

        information = (
            information + information.T
        ) / 2

        assert scores.shape == (
            n_strata, len(predictors)
        )

        np.testing.assert_allclose(
            scores.sum(axis=0),
            total_score,
            atol=1e-7,
            rtol=1e-7,
        )

        likelihood_difference = abs(ll - old_ll)

        assert likelihood_difference < 1e-7

        maximum_score = np.max(np.abs(total_score))

        assert maximum_score < 1e-4

        information_eigen = np.linalg.eigvalsh(
            information
        )

        assert information_eigen.min() > 0

        bread = np.linalg.inv(information)

        recovered_se = np.sqrt(np.diag(bread))

        np.testing.assert_allclose(
            recovered_se,
            old_se,
            atol=1e-7,
            rtol=1e-5,
        )

        np.testing.assert_allclose(
            np.exp(beta),
            old_or,
            atol=1e-10,
            rtol=1e-10,
        )

        # -------------------------------------------------
        # 5. Estimate cluster-robust covariance
        # -------------------------------------------------

        for level, cluster_col in [
            (6, "HYBAS_ID_lev06"),
        ]:

            cluster_ids = (
                strata_clusters[cluster_col].to_numpy()
            )

            score_df = pd.DataFrame(
                scores,
                columns=predictors,
            )

            score_df["cluster_id"] = cluster_ids

            aggregated = score_df.groupby(
                "cluster_id",
                sort=True,
            )[predictors].sum()

            U = aggregated.to_numpy(dtype=float)
            G = len(U)

            expected_structure = structure.loc[
                (structure["analysis"] == analysis)
                & (structure["watershed_level"] == level)
            ]

            assert len(expected_structure) == 1

            assert G == int(
                expected_structure["clusters"].iloc[0]
            )

            assert len(df) == int(
                expected_structure["records"].iloc[0]
            )

            assert n_strata == int(
                expected_structure[
                    "conditioning_strata"
                ].iloc[0]
            )

            np.testing.assert_allclose(
                U.sum(axis=0),
                total_score,
                atol=1e-7,
                rtol=1e-7,
            )

            assert G > 1

            correction = G / (G - 1)

            meat = U.T @ U

            covariance = (
                correction * bread @ meat @ bread
            )

            covariance = (
                covariance + covariance.T
            ) / 2

            # Independent algebraic covariance check.

            contributions = U @ bread

            covariance_check = (
                correction
                * contributions.T
                @ contributions
            )

            np.testing.assert_allclose(
                covariance,
                covariance_check,
                atol=1e-10,
                rtol=1e-8,
            )

            covariance_eigen = np.linalg.eigvalsh(
                covariance
            )

            assert covariance_eigen.min() > 0

            clustered_se = np.sqrt(
                np.diag(covariance)
            )

            assert np.isfinite(clustered_se).all()
            assert np.all(clustered_se > 0)

            degrees_of_freedom = G - 1

            critical = t.ppf(
                0.975, degrees_of_freedom
            )

            ci_lower = np.exp(
                beta - critical * clustered_se
            )

            ci_upper = np.exp(
                beta + critical * clustered_se
            )

            p_values = 2 * t.sf(
                np.abs(beta / clustered_se),
                degrees_of_freedom,
            )

            assert np.isfinite(ci_lower).all()
            assert np.isfinite(ci_upper).all()
            assert np.all(ci_lower <= old_or)
            assert np.all(ci_upper >= old_or)
            assert np.all(
                (p_values >= 0) & (p_values <= 1)
            )

            # ---------------------------------------------
            # 6. Cluster influence diagnostics
            # ---------------------------------------------

            squared = contributions ** 2

            shares = squared / squared.sum(axis=0)

            effective_clusters = (
                1 / np.sum(shares ** 2, axis=0)
            )

            largest_shares = shares.max(axis=0)

            top10_shares = np.sort(
                shares, axis=0
            )[-10:].sum(axis=0)

            largest_indices = shares.argmax(axis=0)

            for j, predictor in enumerate(predictors):

                results.append({
                    "analysis": analysis,
                    "model": model_name,
                    "predictor": predictor,
                    "watershed_level": level,
                    "clusters": G,
                    "degrees_of_freedom": degrees_of_freedom,
                    "coefficient": beta[j],
                    "odds_ratio": old_or[j],
                    "model_based_se": old_se[j],
                    "clustered_se": clustered_se[j],
                    "se_ratio": clustered_se[j] / old_se[j],
                    "ci_lower": ci_lower[j],
                    "ci_upper": ci_upper[j],
                    "p_value": p_values[j],
                    "finite_cluster_correction": correction,
                    "inference_role": (
                        "primary" if level == 6
                        else "sensitivity"
                    ),
                })

                influence_records.append({
                    "analysis": analysis,
                    "model": model_name,
                    "watershed_level": level,
                    "predictor": predictor,
                    "clusters": G,
                    "largest_variance_cluster_id": (
                        aggregated.index[largest_indices[j]]
                    ),
                    "largest_variance_share_pct": (
                        100 * largest_shares[j]
                    ),
                    "top_10_variance_share_pct": (
                        100 * top10_shares[j]
                    ),
                    "variance_based_effective_clusters": (
                        effective_clusters[j]
                    ),
                })

                for k, predictor_k in enumerate(predictors):

                    covariance_records.append({
                        "analysis": analysis,
                        "model": model_name,
                        "watershed_level": level,
                        "predictor_i": predictor,
                        "predictor_j": predictor_k,
                        "covariance": covariance[j, k],
                    })

            diagnostics.append({
                "analysis": analysis,
                "model": model_name,
                "watershed_level": level,
                "clusters": G,
                "conditioning_strata": n_strata,
                "likelihood_difference": likelihood_difference,
                "model_based_se_difference": (
                    np.max(np.abs(recovered_se - old_se))
                ),
                "maximum_total_score": maximum_score,
                "minimum_information_eigenvalue": (
                    information_eigen.min()
                ),
                "minimum_covariance_eigenvalue": (
                    covariance_eigen.min()
                ),
                "maximum_cluster_variance_share_pct": (
                    100 * largest_shares.max()
                ),
                "minimum_variance_effective_clusters": (
                    effective_clusters.min()
                ),
                "covariance_validation": "PASS",
                "validation": "PASS",
            })

            print(
                f"Level {level}: "
                f"{G} clusters | "
                f"{n_strata} strata | PASS",
                flush=True,
            )

# ---------------------------------------------------------
# 7. Final structural validation
# ---------------------------------------------------------

results = pd.DataFrame(results)
diagnostics = pd.DataFrame(diagnostics)
covariances = pd.DataFrame(covariance_records)
influence = pd.DataFrame(influence_records)

assert len(results) == 40
assert len(diagnostics) == 15
assert len(covariances) == 120
assert len(influence) == 40

assert diagnostics["validation"].eq("PASS").all()


level6 = results.copy()

assert level6["watershed_level"].eq(6).all()

assert not level6.duplicated(
    ["analysis", "model", "predictor"]
).any()

primary = level6.loc[
    level6["model"] == primary_model
]

assert len(primary) == 20



# ---------------------------------------------------------
# 8. Save validated outputs
# ---------------------------------------------------------

outputs = {
    "watershed_clustered_regression_results.csv": results,
    "watershed_clustered_covariance_diagnostics.csv": diagnostics,
    "watershed_clustered_covariance_matrices.csv": covariances,
    "watershed_cluster_influence_diagnostics.csv": influence,
}

print("\n=== SAVED OUTPUTS ===")

for filename, table in outputs.items():

    table.to_csv(REG / filename, index=False)

    print(f"{filename}: {len(table)} records")

print("\n=== PRIMARY MODEL: LEVEL 6 CLUSTERING ===")

print(
    primary[
        [
            "analysis",
            "predictor",
            "clusters",
            "odds_ratio",
            "model_based_se",
            "clustered_se",
            "ci_lower",
            "ci_upper",
            "p_value",
        ]
    ].to_string(index=False)
)

print("\n=== PRIMARY MODEL: CLUSTER INFLUENCE ===")

print(
    influence.loc[
        (influence["model"] == primary_model)
        & (influence["watershed_level"] == 6)
    ].to_string(index=False)
)

print("\n=== FINAL VALIDATION ===")
print("Regression models: 15/15")
print("Clustered covariance estimations: 15/15")
print("Regression result records: 40")
print("Covariance matrix records: 120")
print("Cluster influence records: 40")
print("Original coefficients retained: PASS")
print("Original odds ratios retained: PASS")
print("STEP 17.4.3: PASS")
