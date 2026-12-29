from pathlib import Path
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.special import gammaln

from statsmodels.discrete.conditional_models import (
    ConditionalLogit
)


OUT = Path(__file__).resolve().parents[1]

EDA = OUT / "exploratory_analysis"
REG = OUT / "regression_analysis"


def prepare_strata(X, y, groups):

    strata = []

    for group in np.unique(groups):

        mask = groups == group

        x = X[mask]
        outcome = y[mask]

        n = len(outcome)
        m = int(outcome.sum())

        assert 0 < m < n

        # Use the complementary conditional likelihood
        # when fewer controls than cases are present.

        if m > n - m:

            x = -x
            outcome = 1 - outcome
            m = n - m

        observed_sum = x[outcome == 1].sum(axis=0)

        strata.append(
            (x, m, observed_sum)
        )

    return strata


def conditional_objective(beta, strata):

    """
    Independent conditional negative log-likelihood
    and analytical gradient.

    Dynamic programming evaluates the denominator
    in log space to improve numerical stability.
    """

    k = len(beta)

    loglik = 0.0
    score = np.zeros(k)

    for x, m, observed_sum in strata:

        eta = x @ beta

        log_z = np.full(m + 1, -np.inf)
        log_z[0] = 0.0

        expected = np.zeros((m + 1, k))

        for i in range(len(x)):

            upper = min(i + 1, m)

            j = np.arange(1, upper + 1)

            exclude = log_z[j].copy()

            include = (
                log_z[j - 1] + eta[i]
            )

            updated = np.logaddexp(
                exclude,
                include
            )

            w_exclude = np.exp(
                exclude - updated
            )

            w_include = np.exp(
                include - updated
            )

            expected[j] = (
                w_exclude[:, None] * expected[j]
                +
                w_include[:, None] *
                (expected[j - 1] + x[i])
            )

            log_z[j] = updated

        loglik += (
            observed_sum @ beta - log_z[m]
        )

        score += (
            observed_sum - expected[m]
        )

    return -float(loglik), -score


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--comparison",
        choices=["Power", "TRI"],
        required=True
    )

    args = parser.parse_args()

    comparison = args.comparison

    analysis = f"B_AI_vs_{comparison}"

    start = time.perf_counter()

    REG.mkdir(parents=True, exist_ok=True)

    config = json.loads(
        (EDA / "model_specification.json").read_text()
    )

    models = config["model_specifications"]

    expected = {
        "Power": (4786, 1254, 3532, 349),
        "TRI": (9500, 1359, 8141, 385)
    }

    n, cases, controls, basins = expected[comparison]

    print("===== LOADING CROSS-SECTOR DATASET =====")

    data = pd.read_csv(
        EDA / f"model_ready_{analysis}_1000m.csv",
        float_precision="round_trip"
    )

    assert len(data) == n

    assert data["location_id"].is_unique

    assert set(data["sector"]) == {
        "AI", comparison
    }

    assert data["is_ai"].isin([0, 1]).all()

    assert np.array_equal(
        data["is_ai"].to_numpy(),
        data["sector"].eq("AI").astype(int).to_numpy()
    )

    assert data["is_ai"].sum() == cases

    assert data["is_ai"].eq(0).sum() == controls

    assert data["HYBAS_ID"].notna().all()

    assert data["HYBAS_ID"].nunique() == basins

    assert data.groupby(
        "HYBAS_ID"
    )["is_ai"].nunique().eq(2).all()

    print("Analysis:", analysis)
    print("Records:", n)
    print("AI facilities:", cases)
    print("Comparison facilities:", controls)
    print("Shared watersheds:", basins)
    print("Dataset validation: PASS")

    y = data["is_ai"].to_numpy(dtype=int)

    groups = data["HYBAS_ID"].to_numpy()

    composition = data.groupby(
        "HYBAS_ID"
    )["is_ai"].agg(["size", "sum"])

    # Exact conditional null log-likelihood.

    sizes = composition["size"].to_numpy()

    counts = composition["sum"].to_numpy()

    null_ll = -float(
        (
            gammaln(sizes + 1)
            - gammaln(counts + 1)
            - gammaln(sizes - counts + 1)
        ).sum()
    )

    coefficients = []
    diagnostics = []
    validations = []

    for model_name, predictors in models.items():

        model_start = time.perf_counter()

        print("\n===== " + model_name + " =====")

        raw_X = data[predictors].to_numpy(dtype=float)

        assert np.isfinite(raw_X).all()

        k = len(predictors)

        # Within-watershed centering does not change
        # the conditional likelihood or coefficients.

        X = (
            data[predictors]
            - data.groupby("HYBAS_ID")[
                predictors
            ].transform("mean")
        ).to_numpy(dtype=float)

        assert np.linalg.matrix_rank(X) == k

        # Scale predictors for numerical optimization.
        # Convert estimates back to original units.

        scale = np.sqrt(
            np.mean(X ** 2, axis=0)
        )

        assert (scale > 0).all()

        Z = X / scale

        strata = prepare_strata(
            Z, y, groups
        )

        conditional = ConditionalLogit(
            endog=y,
            exog=Z,
            groups=groups
        )

        # Validate the independent likelihood
        # before fitting either estimator.

        print("Validating likelihood functions...")

        test_points = [
            np.zeros(k),
            np.linspace(-0.1, 0.1, k)
        ]

        for beta_test in test_points:

            obj, grad = conditional_objective(
                beta_test,
                strata
            )

            ll_error = abs(
                conditional.loglike(beta_test)
                + obj
            )

            score_error = np.max(
                np.abs(
                    conditional.score(beta_test)
                    + grad
                )
            )

            print(
                "Likelihood error:",
                f"{ll_error:.6e}",
                "| Score error:",
                f"{score_error:.6e}"
            )

            assert ll_error < 1e-7
            assert score_error < 1e-6

        assert abs(
            conditional.loglike(np.zeros(k))
            - null_ll
        ) < 1e-7

        print("Likelihood equivalence: PASS")

        # Estimator 1: conditional Newton.

        print("Fitting conditional Newton model...")

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            result = conditional.fit(
                method="newton",
                start_params=np.zeros(k),
                maxiter=200,
                tol=1e-10,
                disp=False
            )

        fit_warnings = [
            str(w.message) for w in caught
        ]

        beta_newton = np.asarray(
            result.params
        )

        # Estimator 2: independent conditional likelihood.
        # Start independently from zero.

        print("Fitting independent conditional likelihood...")

        independent = minimize(
            conditional_objective,
            x0=np.zeros(k),
            args=(strata,),
            jac=True,
            method="BFGS",
            options={
                "gtol": 1e-7,
                "maxiter": 500
            }
        )

        beta_independent = independent.x

        assert np.isfinite(beta_newton).all()

        assert np.isfinite(beta_independent).all()

        beta = beta_newton / scale

        independent_original = (
            beta_independent / scale
        )

        coefficient_difference = float(
            np.max(
                np.abs(
                    beta - independent_original
                )
            )
        )

        ll_newton = float(result.llf)

        ll_independent = -float(
            independent.fun
        )

        likelihood_difference = abs(
            ll_newton - ll_independent
        )

        manual_obj, manual_grad = (
            conditional_objective(
                beta_newton,
                strata
            )
        )

        newton_gradient = float(
            np.max(
                np.abs(
                    conditional.score(beta_newton)
                )
            )
        )

        independent_gradient = float(
            np.max(
                np.abs(independent.jac)
            )
        )

        manual_gradient = float(
            np.max(np.abs(manual_grad))
        )

        # Model-based covariance.
        # Clustered uncertainty is deferred to Step 17.4.

        covariance_scaled = np.asarray(
            result.cov_params()
        )

        covariance = (
            covariance_scaled
            / np.outer(scale, scale)
        )

        information = -np.asarray(
            conditional.hessian(beta_newton)
        )

        information = (
            information + information.T
        ) / 2

        eigenvalues = np.linalg.eigvalsh(
            information
        )

        print("\n===== ESTIMATOR DIAGNOSTICS =====")

        print("Newton coefficients:", beta)

        print(
            "Independent coefficients:",
            independent_original
        )

        print(
            "Maximum coefficient difference:",
            f"{coefficient_difference:.12e}"
        )

        print(
            "Likelihood difference:",
            f"{likelihood_difference:.12e}"
        )

        print(
            "Newton gradient maximum:",
            f"{newton_gradient:.12e}"
        )

        print(
            "Independent gradient maximum:",
            f"{independent_gradient:.12e}"
        )

        print(
            "Manual gradient at Newton estimate:",
            f"{manual_gradient:.12e}"
        )

        print(
            "Independent optimizer success:",
            independent.success
        )

        print(
            "Independent optimizer message:",
            independent.message
        )

        print("Information eigenvalues:", eigenvalues)

        print("Newton warnings:", fit_warnings or "None")

        # Validation criteria.

        assert not fit_warnings

        assert np.allclose(
            beta,
            independent_original,
            atol=1e-5,
            rtol=1e-5
        )

        assert likelihood_difference < 1e-6

        assert abs(
            ll_newton + manual_obj
        ) < 1e-7

        assert newton_gradient < 1e-5

        assert independent_gradient < 1e-5

        assert manual_gradient < 1e-5

        assert eigenvalues.min() > 0

        assert np.allclose(
            covariance_scaled,
            np.linalg.inv(information),
            atol=1e-8,
            rtol=1e-5
        )

        se = np.sqrt(
            np.diag(covariance)
        )

        assert np.isfinite(se).all()

        assert (se > 0).all()

        print("Coefficient agreement: PASS")
        print("Likelihood agreement: PASS")
        print("First-order optimality: PASS")
        print("Information matrix: PASS")
        print("Covariance verification: PASS")

        from scipy.stats import norm

        z = beta / se

        table = pd.DataFrame({
            "analysis": analysis,
            "model": model_name,
            "predictor": predictors,
            "coefficient": beta,
            "model_based_se": se,
            "odds_ratio": np.exp(beta),
            "model_based_ci_lower":
                np.exp(beta - norm.ppf(0.975) * se),
            "model_based_ci_upper":
                np.exp(beta + norm.ppf(0.975) * se),
            "model_based_p_value":
                2 * norm.sf(np.abs(z)),
            "inference_status":
                "preliminary_unclustered"
        })

        coefficients.extend(
            table.to_dict("records")
        )

        diagnostics.append({
            "analysis": analysis,
            "model": model_name,
            "records": n,
            "cases": cases,
            "controls": controls,
            "watersheds": basins,
            "predictors": k,
            "log_likelihood": ll_newton,
            "null_log_likelihood": null_ll,
            "conditional_AIC":
                -2 * ll_newton + 2 * k,
            "mcfadden_pseudo_R2":
                1 - ll_newton / null_ll,
            "minimum_information_eigenvalue":
                float(eigenvalues.min()),
            "scaled_information_condition_number":
                float(np.linalg.cond(information)),
            "newton_gradient_max":
                newton_gradient,
            "independent_gradient_max":
                independent_gradient,
            "independent_optimizer_success":
                independent.success,
            "independent_optimizer_message":
                str(independent.message),
            "elapsed_seconds":
                time.perf_counter() - model_start
        })

        validations.append({
            "analysis": analysis,
            "model": model_name,
            "maximum_coefficient_difference":
                coefficient_difference,
            "conditional_log_likelihood":
                ll_newton,
            "independent_log_likelihood":
                ll_independent,
            "likelihood_difference":
                likelihood_difference,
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

        print(
            "Elapsed seconds:",
            round(
                time.perf_counter() - model_start,
                2
            )
        )

    results = pd.DataFrame(coefficients)

    diagnostic_table = pd.DataFrame(diagnostics)

    validation_table = pd.DataFrame(validations)

    assert len(results) == 8

    assert len(diagnostic_table) == 3

    assert len(validation_table) == 3

    assert validation_table["validation"].eq(
        "PASS"
    ).all()

    print("\n===== MODEL COMPARISON =====")

    print(
        diagnostic_table[
            [
                "model",
                "records",
                "watersheds",
                "log_likelihood",
                "conditional_AIC",
                "mcfadden_pseudo_R2"
            ]
        ].round(6).to_string(index=False)
    )

    print("\n===== ESTIMATOR VALIDATION =====")

    print(
        validation_table.to_string(index=False)
    )

    outputs = {
        f"AI_vs_{comparison}_regression_preliminary.csv":
            results,
        f"AI_vs_{comparison}_model_diagnostics.csv":
            diagnostic_table,
        f"AI_vs_{comparison}_estimator_validation.csv":
            validation_table
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            REG / filename,
            index=False
        )

        print("Saved:", filename)

    print("\n===== FINAL STATUS =====")

    print("Analysis:", analysis)
    print("Models fitted: 3")
    print("Estimator validations: 3")
    print("Shared watersheds preserved:", basins)
    print("Records preserved:", n)
    print("Additional exclusions applied: No")
    print("Original datasets modified: No")
    print("Predictors removed: No")
    print("Clustered inference completed: No")

    print(
        "Total elapsed seconds:",
        round(time.perf_counter() - start, 2)
    )

    print(
        "\nCROSS-SECTOR REGRESSION AND "
        "ESTIMATOR VALIDATION COMPLETED"
    )


if __name__ == "__main__":
    main()
