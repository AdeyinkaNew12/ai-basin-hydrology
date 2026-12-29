from pathlib import Path
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.special import expit
from statsmodels.discrete.conditional_models import ConditionalLogit


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sector",
        choices=["AI", "Power", "TRI"],
        required=True
    )

    args = parser.parse_args()

    sector = args.sector
    analysis = f"A_{sector}"

    start = time.perf_counter()

    OUT = Path(__file__).resolve().parents[1]

    EDA = OUT / "exploratory_analysis"
    REG = OUT / "regression_analysis"

    REG.mkdir(parents=True, exist_ok=True)

    config = json.loads(
        (EDA / "model_specification.json").read_text()
    )

    models = config["model_specifications"]

    expected = {
        "AI": (1361, 397),
        "Power": (15178, 3847),
        "TRI": (20447, 3544)
    }

    expected_pairs, expected_basins = expected[sector]

    print("===== LOADING VALIDATED DATASET =====")

    data = pd.read_csv(
        EDA / f"model_ready_{analysis}_1000m.csv",
        float_precision="round_trip"
    )

    assert len(data) == expected_pairs * 2
    assert data["location_id"].is_unique
    assert data["sector"].eq(sector).all()

    assert data["pair_id"].nunique() == expected_pairs

    assert data["HYBAS_ID"].nunique() == expected_basins

    assert data["is_observed"].isin([0, 1]).all()

    assert data.groupby(
        "pair_id"
    ).size().eq(2).all()

    assert data.groupby(
        "pair_id"
    )["is_observed"].sum().eq(1).all()

    assert data.groupby(
        "pair_id"
    )["HYBAS_ID"].nunique().eq(1).all()

    cases = data[
        data["is_observed"].eq(1)
    ].set_index("pair_id").sort_index()

    controls = data[
        data["is_observed"].eq(0)
    ].set_index("pair_id").sort_index()

    assert cases.index.equals(controls.index)

    assert cases["HYBAS_ID"].equals(
        controls["HYBAS_ID"]
    )

    print("Sector:", sector)
    print("Records:", len(data))
    print("Matched pairs:", len(cases))
    print("Watersheds:", expected_basins)
    print("Dataset validation: PASS")

    coefficients = []
    diagnostics = []
    validations = []

    for model_name, predictors in models.items():

        model_start = time.perf_counter()

        print("\n===== " + model_name + " =====")

        X = data[predictors].to_numpy(dtype=float)

        y = data["is_observed"].to_numpy(dtype=int)

        groups = data["pair_id"].to_numpy()

        D = (
            cases[predictors] -
            controls[predictors]
        ).to_numpy(dtype=float)

        assert np.isfinite(X).all()
        assert np.isfinite(D).all()

        k = len(predictors)

        assert np.linalg.matrix_rank(D) == k

        # Implementation 1:
        # Conditional logistic regression using Newton.

        conditional = ConditionalLogit(
            endog=y,
            exog=X,
            groups=groups
        )

        print("Fitting conditional Newton model...")

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            newton = conditional.fit(
                method="newton",
                start_params=np.zeros(k),
                maxiter=200,
                tol=1e-10,
                disp=False
            )

        newton_warnings = [
            str(w.message) for w in caught
        ]

        # Implementation 2:
        # Equivalent matched-difference binomial GLM.
        #
        # Alternate pair orientation to avoid an
        # artificial all-positive response vector.
        # This preserves the conditional likelihood.

        orientation = np.where(
            np.arange(len(D)) % 2 == 0,
            1.0,
            -1.0
        )

        D_glm = D * orientation[:, None]

        y_glm = (
            orientation > 0
        ).astype(int)

        print("Fitting matched-difference GLM...")

        glm_model = sm.GLM(
            y_glm,
            D_glm,
            family=sm.families.Binomial()
        )

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            glm = glm_model.fit(
                maxiter=200,
                tol=1e-12
            )

        glm_warnings = [
            str(w.message) for w in caught
        ]

        beta_newton = np.asarray(newton.params)
        beta_glm = np.asarray(glm.params)

        assert np.isfinite(beta_newton).all()
        assert np.isfinite(beta_glm).all()

        # Independent likelihood and score.

        eta = D @ beta_glm

        probability = expit(eta)

        manual_ll = float(
            -np.logaddexp(0, -eta).sum()
        )

        manual_score = D.T @ expit(-eta)

        newton_score = conditional.score(
            beta_newton
        )

        glm_score = glm_model.score(
            beta_glm
        )

        ll_newton = float(newton.llf)
        ll_glm = float(glm.llf)

        beta_difference = float(
            np.abs(
                beta_newton - beta_glm
            ).max()
        )

        ll_difference = abs(
            ll_newton - ll_glm
        )

        gradient_newton = float(
            np.abs(newton_score).max()
        )

        gradient_glm = float(
            np.abs(glm_score).max()
        )

        gradient_manual = float(
            np.abs(manual_score).max()
        )

        # Independent information matrix.

        weights = expit(eta) * expit(-eta)

        information = D.T @ (
            weights[:, None] * D
        )

        eigenvalues = np.linalg.eigvalsh(
            information
        )

        print("\n===== ESTIMATOR DIAGNOSTICS =====")

        print("Newton coefficients:", beta_newton)
        print("GLM coefficients:", beta_glm)

        print(
            "Maximum coefficient difference:",
            f"{beta_difference:.12e}"
        )

        print(
            "Likelihood difference:",
            f"{ll_difference:.12e}"
        )

        print(
            "Newton gradient maximum:",
            f"{gradient_newton:.12e}"
        )

        print(
            "GLM gradient maximum:",
            f"{gradient_glm:.12e}"
        )

        print(
            "Independent gradient maximum:",
            f"{gradient_manual:.12e}"
        )

        print("Information eigenvalues:", eigenvalues)
        print("Newton warnings:", newton_warnings or "None")
        print("GLM warnings:", glm_warnings or "None")

        # Enforce validation after displaying diagnostics.

        assert glm.converged

        assert not newton_warnings
        assert not glm_warnings

        assert np.allclose(
            beta_newton,
            beta_glm,
            atol=1e-5,
            rtol=1e-5
        )

        assert ll_difference < 1e-6

        assert abs(
            manual_ll - ll_glm
        ) < 1e-8

        assert gradient_newton < 1e-5
        assert gradient_glm < 1e-5
        assert gradient_manual < 1e-5

        assert eigenvalues.min() > 0

        # Validate model-based covariance independently.

        manual_covariance = np.linalg.inv(
            information
        )

        glm_covariance = np.asarray(
            glm.cov_params()
        )

        assert np.allclose(
            manual_covariance,
            glm_covariance,
            atol=1e-8,
            rtol=1e-6
        )

        print("Coefficient agreement: PASS")
        print("Likelihood agreement: PASS")
        print("First-order optimality: PASS")
        print("Information matrix: PASS")
        print("Covariance verification: PASS")

        beta = beta_glm

        se = np.sqrt(
            np.diag(manual_covariance)
        )

        assert np.isfinite(se).all()
        assert (se > 0).all()

        ci = np.asarray(
            glm.conf_int(alpha=0.05)
        )

        table = pd.DataFrame({
            "analysis": analysis,
            "model": model_name,
            "predictor": predictors,
            "coefficient": beta,
            "model_based_se": se,
            "odds_ratio": np.exp(beta),
            "model_based_ci_lower": np.exp(ci[:, 0]),
            "model_based_ci_upper": np.exp(ci[:, 1]),
            "model_based_p_value": np.asarray(glm.pvalues),
            "inference_status": "preliminary_unclustered"
        })

        coefficients.extend(
            table.to_dict("records")
        )

        null_ll = -len(D) * np.log(2)

        diagnostics.append({
            "analysis": analysis,
            "model": model_name,
            "records": len(data),
            "matched_pairs": len(D),
            "watersheds": expected_basins,
            "predictors": k,
            "log_likelihood": ll_glm,
            "null_log_likelihood": null_ll,
            "conditional_AIC": -2 * ll_glm + 2 * k,
            "mcfadden_pseudo_R2": 1 - ll_glm / null_ll,
            "minimum_information_eigenvalue":
                float(eigenvalues.min()),
            "information_condition_number":
                float(np.linalg.cond(information)),
            "paired_model_converged": glm.converged,
            "conditional_score_max": gradient_newton,
            "paired_score_max": gradient_glm,
            "minimum_pair_probability":
                float(probability.min()),
            "maximum_pair_probability":
                float(probability.max()),
            "elapsed_seconds":
                time.perf_counter() - model_start,
            "conditional_warnings":
                " | ".join(newton_warnings),
            "glm_warnings":
                " | ".join(glm_warnings)
        })

        validations.append({
            "analysis": analysis,
            "model": model_name,
            "conditional_optimizer": "newton",
            "equivalent_estimator": "oriented_binomial_glm",
            "maximum_coefficient_difference":
                beta_difference,
            "conditional_log_likelihood": ll_newton,
            "paired_log_likelihood": ll_glm,
            "manual_log_likelihood": manual_ll,
            "likelihood_difference": ll_difference,
            "covariance_validation": "PASS",
            "validation": "PASS"
        })

        print("\n===== PRELIMINARY ESTIMATES =====")

        print(
            table[
                [
                    "predictor",
                    "coefficient",
                    "odds_ratio",
                    "model_based_se"
                ]
            ].round(6).to_string(index=False)
        )

        print("Log-likelihood:", round(ll_glm, 6))

        print(
            "Conditional AIC:",
            round(-2 * ll_glm + 2 * k, 6)
        )

        print(
            "Elapsed seconds:",
            round(time.perf_counter() - model_start, 2)
        )

    results = pd.DataFrame(coefficients)
    diagnostic_table = pd.DataFrame(diagnostics)
    validation_table = pd.DataFrame(validations)

    assert len(results) == 8
    assert len(diagnostic_table) == 3
    assert len(validation_table) == 3

    assert validation_table["validation"].eq("PASS").all()

    assert diagnostic_table[
        "paired_model_converged"
    ].all()

    print("\n===== MODEL COMPARISON =====")

    print(
        diagnostic_table[
            [
                "model",
                "matched_pairs",
                "log_likelihood",
                "conditional_AIC",
                "mcfadden_pseudo_R2"
            ]
        ].round(6).to_string(index=False)
    )

    print("\n===== ESTIMATOR VALIDATION =====")

    print(
        validation_table[
            [
                "model",
                "maximum_coefficient_difference",
                "likelihood_difference",
                "validation"
            ]
        ].to_string(index=False)
    )

    outputs = {
        f"{sector}_matched_regression_preliminary.csv":
            results,
        f"{sector}_matched_model_diagnostics.csv":
            diagnostic_table,
        f"{sector}_matched_estimator_validation.csv":
            validation_table
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            REG / filename,
            index=False
        )

        print("Saved:", filename)

    print("\n===== FINAL STATUS =====")

    print("Sector:", sector)
    print("Models fitted: 3")
    print("Estimator validations: 3")
    print("Matched pairs preserved:", len(cases))
    print("Original datasets modified: No")
    print("Additional exclusions applied: No")
    print("Predictors removed: No")
    print("Clustered inference completed: No")

    print(
        "Total elapsed seconds:",
        round(time.perf_counter() - start, 2)
    )

    print("\nMATCHED REGRESSION AND ESTIMATOR VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
