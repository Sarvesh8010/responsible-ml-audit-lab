
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from responsible_audit.preprocessing.preprocessor import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    load_data,
    extract_sensitive_features,
    create_preprocessor,
)


def run_missing_data_stress():

    print("\n========== MISSING DATA STRESS TEST ==========")

    # Load original dataset.
    features, targets = load_data()
    sensitive = extract_sensitive_features(features)

    # Recreate the original train-test split.
    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
    ) = train_test_split(
        features,
        targets,
        sensitive,
        test_size=0.2,
        random_state=42,
        stratify=targets,
    )

    y_test = np.asarray(y_test)

    # Fit imputers using training data only.
    numerical_imputer = SimpleImputer(strategy="median")
    categorical_imputer = SimpleImputer(strategy="most_frequent")

    numerical_imputer.fit(X_train[NUMERICAL_FEATURES])
    categorical_imputer.fit(X_train[CATEGORICAL_FEATURES])

    # Load the already-trained model.
    model = joblib.load(
        "results/models/logistic_regression.joblib"
    )

    # Recreate the original preprocessing transformation.
    preprocessor = create_preprocessor()
    preprocessor.fit(X_train)

    # Baseline predictions on unchanged test data.
    X_test_processed = preprocessor.transform(X_test)

    baseline_predictions = model.predict(X_test_processed)

    baseline_probabilities = model.predict_proba(
        X_test_processed
    )[:, 1]

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions,
    )

    baseline_balanced_accuracy = balanced_accuracy_score(
        y_test,
        baseline_predictions,
    )

    baseline_roc_auc = roc_auc_score(
        y_test,
        baseline_probabilities,
    )

    print("\nBaseline performance:")
    print("Accuracy:", round(baseline_accuracy, 4))
    print(
        "Balanced Accuracy:",
        round(baseline_balanced_accuracy, 4),
    )
    print("ROC AUC:", round(baseline_roc_auc, 4))

    missingness_levels = [0.05, 0.10, 0.20]

    results = []
    subgroup_results = []

    print("\nRunning missing-data experiments...")

    for level in missingness_levels:

        # Create a fresh copy for each experiment.
        perturbed_data = X_test.copy()

        rng = np.random.default_rng(
            42 + int(level * 100)
        )

        # Apply missingness independently to each feature.
        for column in features.columns:

            missing_mask = rng.random(
                len(perturbed_data)
            ) < level

            perturbed_data.loc[
                missing_mask,
                column,
            ] = np.nan

        # Count missing cells before imputation.
        missing_count = int(
            perturbed_data.isna().sum().sum()
        )

        missing_percentage = (
            missing_count
            / perturbed_data.size
        ) * 100

        # Impute numerical features using training medians.
        perturbed_data[NUMERICAL_FEATURES] = (
            numerical_imputer.transform(
                perturbed_data[NUMERICAL_FEATURES]
            )
        )

        # Impute categorical features using training modes.
        perturbed_data[CATEGORICAL_FEATURES] = (
            categorical_imputer.transform(
                perturbed_data[CATEGORICAL_FEATURES]
            )
        )

        # Apply the original fitted preprocessing transformation.
        X_perturbed_processed = preprocessor.transform(
            perturbed_data
        )

        predictions = model.predict(
            X_perturbed_processed
        )

        probabilities = model.predict_proba(
            X_perturbed_processed
        )[:, 1]

        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions,
        )

        roc_auc = roc_auc_score(
            y_test,
            probabilities,
        )

        flip_rate = np.mean(
            predictions != baseline_predictions
        )

        probability_change = np.mean(
            np.abs(
                probabilities - baseline_probabilities
            )
        )

        results.append({
            "Missingness Level": f"{int(level * 100)}%",
            "Actual Missing Percentage": missing_percentage,
            "Missing Cells": missing_count,
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_accuracy,
            "ROC AUC": roc_auc,
            "Prediction Flip Rate": flip_rate,
            "Mean Absolute Probability Change": probability_change,
        })

        print(
            f"\nMissingness level: {int(level * 100)}%"
        )

        print(
            "Actual missing percentage:",
            round(missing_percentage, 2),
        )

        print("Missing cells:", missing_count)
        print("Accuracy:", round(accuracy, 4))
        print(
            "Balanced Accuracy:",
            round(balanced_accuracy, 4),
        )
        print("ROC AUC:", round(roc_auc, 4))
        print("Prediction Flip Rate:", round(flip_rate, 4))

        print(
            "Mean Absolute Probability Change:",
            round(probability_change, 4),
        )

        # Evaluate demographic subgroup accuracy.
        sensitive_test_reset = sensitive_test.reset_index(
            drop=True
        )

        for attribute in ["gender", "age_group"]:

            for group in sorted(
                sensitive_test_reset[attribute].unique()
            ):

                mask = (
                    sensitive_test_reset[attribute].to_numpy()
                    == group
                )

                baseline_group_accuracy = accuracy_score(
                    y_test[mask],
                    baseline_predictions[mask],
                )

                perturbed_group_accuracy = accuracy_score(
                    y_test[mask],
                    predictions[mask],
                )

                subgroup_results.append({
                    "Missingness Level": f"{int(level * 100)}%",
                    "Attribute": attribute,
                    "Group": group,
                    "Sample Count": int(mask.sum()),
                    "Baseline Accuracy": baseline_group_accuracy,
                    "Perturbed Accuracy": perturbed_group_accuracy,
                    "Accuracy Change": (
                        perturbed_group_accuracy
                        - baseline_group_accuracy
                    ),
                })

    # Save experiment results.
    output_dir = Path(
        "results/robustness/missing_data"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "missing_data_results.csv",
        index=False,
    )

    subgroup_df = pd.DataFrame(subgroup_results)

    subgroup_df.to_csv(
        output_dir / "missing_data_subgroups.csv",
        index=False,
    )

    # Plot performance under missingness.
    plt.figure(figsize=(10, 6))

    for metric in [
        "Accuracy",
        "Balanced Accuracy",
        "ROC AUC",
    ]:

        plt.plot(
            results_df["Missingness Level"],
            results_df[metric],
            marker="o",
            label=metric,
        )

    plt.axhline(
        baseline_roc_auc,
        linestyle="--",
        label="Baseline ROC AUC",
    )

    plt.title(
        "Model Performance Under Missing Data"
    )

    plt.xlabel("Missingness Level")
    plt.ylabel("Performance Score")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "missing_data_performance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\n========== ANALYSIS COMPLETED ==========")

    print("\nOverall results:")
    print(results_df.to_string(index=False))

    print("\nSaved files:")
    print("- missing_data_results.csv")
    print("- missing_data_subgroups.csv")
    print("- missing_data_performance.png")


if __name__ == "__main__":
    run_missing_data_stress()
