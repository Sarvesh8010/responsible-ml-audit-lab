
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from responsible_audit.preprocessing.preprocessor import (
    CATEGORICAL_FEATURES,
    load_data,
    extract_sensitive_features,
    create_preprocessor,
)


def run_categorical_perturbation():

    print("\n========== CATEGORICAL PERTURBATION ANALYSIS ==========")

    features, targets = load_data()
    sensitive = extract_sensitive_features(features)

    X_train, X_test, y_train, y_test, sensitive_train, sensitive_test = (
        train_test_split(
            features,
            targets,
            sensitive,
            test_size=0.2,
            random_state=42,
            stratify=targets,
        )
    )

    y_test = np.asarray(y_test)

    # Fit preprocessing only on training data.
    preprocessor = create_preprocessor()
    preprocessor.fit(X_train)

    model = joblib.load(
        "results/models/logistic_regression.joblib"
    )

    # Baseline predictions.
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

    perturbation_levels = [0.05, 0.10, 0.20]

    results = []
    subgroup_results = []

    rng = np.random.default_rng(42)

    print("\nRunning categorical perturbation experiments...")

    for level in perturbation_levels:

        perturbed_data = X_test.copy()

        # Perturb a randomly selected proportion of test records.
        for column in CATEGORICAL_FEATURES:

            number_to_change = max(
                1,
                int(len(perturbed_data) * level),
            )

            selected_indices = rng.choice(
                perturbed_data.index,
                size=number_to_change,
                replace=False,
            )

            valid_categories = X_train[column].unique()

            for index in selected_indices:

                current_value = perturbed_data.loc[
                    index,
                    column,
                ]

                alternative_categories = [
                    category
                    for category in valid_categories
                    if category != current_value
                ]

                if not alternative_categories:
                    continue

                replacement = rng.choice(
                    alternative_categories
                )

                perturbed_data.loc[
                    index,
                    column,
                ] = replacement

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
            "Perturbation Level": f"{int(level * 100)}%",
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_accuracy,
            "ROC AUC": roc_auc,
            "Prediction Flip Rate": flip_rate,
            "Mean Absolute Probability Change": probability_change,
        })

        print(f"\nPerturbation level: {int(level * 100)}%")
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

        # Evaluate demographic subgroup performance.
        sensitive_test_reset = sensitive_test.reset_index(
            drop=True
        )

        y_test_reset = y_test

        predictions_reset = predictions

        for attribute in ["gender", "age_group"]:

            for group in sorted(
                sensitive_test_reset[attribute].unique()
            ):

                mask = (
                    sensitive_test_reset[attribute].to_numpy()
                    == group
                )

                group_accuracy = accuracy_score(
                    y_test_reset[mask],
                    predictions_reset[mask],
                )

                baseline_group_accuracy = accuracy_score(
                    y_test_reset[mask],
                    baseline_predictions[mask],
                )

                subgroup_results.append({
                    "Perturbation Level": f"{int(level * 100)}%",
                    "Attribute": attribute,
                    "Group": group,
                    "Sample Count": int(mask.sum()),
                    "Baseline Accuracy": baseline_group_accuracy,
                    "Perturbed Accuracy": group_accuracy,
                    "Accuracy Change": (
                        group_accuracy - baseline_group_accuracy
                    ),
                })

    output_dir = Path(
        "results/robustness/categorical_perturbation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "categorical_perturbation_results.csv",
        index=False,
    )

    subgroup_df = pd.DataFrame(subgroup_results)

    subgroup_df.to_csv(
        output_dir / "categorical_perturbation_subgroups.csv",
        index=False,
    )

    # Performance comparison chart.
    plt.figure(figsize=(10, 6))

    for metric in [
        "Accuracy",
        "Balanced Accuracy",
        "ROC AUC",
    ]:

        plt.plot(
            results_df["Perturbation Level"],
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
        "Model Performance Under Categorical Perturbations"
    )

    plt.xlabel("Perturbation Level")
    plt.ylabel("Performance Score")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "categorical_perturbation_performance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\n========== ANALYSIS COMPLETED ==========")

    print("\nOverall results:")
    print(results_df.to_string(index=False))

    print("\nSaved files:")
    print("- categorical_perturbation_results.csv")
    print("- categorical_perturbation_subgroups.csv")
    print("- categorical_perturbation_performance.png")


if __name__ == "__main__":
    run_categorical_perturbation()
