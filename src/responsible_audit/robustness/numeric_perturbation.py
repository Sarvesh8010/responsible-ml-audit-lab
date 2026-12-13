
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
    NUMERICAL_FEATURES,
    load_data,
    extract_sensitive_features,
    create_preprocessor,
)


def calculate_metrics(y_true, predictions, probabilities, baseline_predictions):
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced Accuracy": balanced_accuracy_score(y_true, predictions),
        "ROC AUC": roc_auc_score(y_true, probabilities),
        "Prediction Flip Rate": np.mean(
            predictions != baseline_predictions
        ),
    }


def run_numeric_perturbation():

    print("\n========== NUMERIC PERTURBATION ANALYSIS ==========")

    # Load original, unmodified data.
    features, targets = load_data()
    sensitive = extract_sensitive_features(features)

    # Recreate the original training/test split.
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

    # Load the existing Logistic Regression model.
    model = joblib.load(
        "results/models/logistic_regression.joblib"
    )

    # Baseline predictions on unchanged test data.
    X_test_processed = preprocessor.transform(X_test)

    baseline_predictions = model.predict(X_test_processed)
    baseline_probabilities = model.predict_proba(
        X_test_processed
    )[:, 1]

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions,
        baseline_probabilities,
        baseline_predictions,
    )

    print("\nBaseline performance:")
    for metric, value in baseline_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Calculate numeric feature variation from training data.
    feature_std = X_train[NUMERICAL_FEATURES].std()

    perturbation_levels = [0.05, 0.10, 0.20]

    results = []
    subgroup_results = []

    print("\nRunning numeric perturbation experiments...")

    for level in perturbation_levels:

        perturbed_data = X_test.copy()

        # Generate reproducible noise for each experiment.
        rng = np.random.default_rng(42)

        for column in NUMERICAL_FEATURES:

            noise = rng.normal(
                loc=0,
                scale=level * feature_std[column],
                size=len(perturbed_data),
            )

            perturbed_data[column] = (
                perturbed_data[column] + noise
            )

            # Keep values within the observed training range.
            perturbed_data[column] = perturbed_data[column].clip(
                lower=X_train[column].min(),
                upper=X_train[column].max(),
            )

        # Transform using the original training-fitted preprocessor.
        X_perturbed_processed = preprocessor.transform(
            perturbed_data
        )

        predictions = model.predict(X_perturbed_processed)

        probabilities = model.predict_proba(
            X_perturbed_processed
        )[:, 1]

        metrics = calculate_metrics(
            y_test,
            predictions,
            probabilities,
            baseline_predictions,
        )

        metrics["Perturbation Level"] = f"{int(level * 100)}%"

        metrics["Mean Absolute Probability Change"] = np.mean(
            np.abs(probabilities - baseline_probabilities)
        )

        results.append(metrics)

        print(f"\nPerturbation level: {int(level * 100)}%")

        for metric, value in metrics.items():
            if isinstance(value, (float, np.floating)):
                print(f"{metric}: {value:.4f}")

        # Evaluate performance separately for demographic groups.
        for attribute in ["gender", "age_group"]:

            groups = sensitive[attribute].unique()

            for group in sorted(groups):

                mask = (
                    sensitive_test[attribute].to_numpy() == group
                )

                if mask.sum() == 0:
                    continue

                group_result = {
                    "Perturbation Level": f"{int(level * 100)}%",
                    "Attribute": attribute,
                    "Group": group,
                    "Sample Count": int(mask.sum()),
                    "Baseline Accuracy": accuracy_score(
                        y_test[mask],
                        baseline_predictions[mask],
                    ),
                    "Perturbed Accuracy": accuracy_score(
                        y_test[mask],
                        predictions[mask],
                    ),
                    "Accuracy Change": (
                        accuracy_score(
                            y_test[mask],
                            predictions[mask],
                        )
                        - accuracy_score(
                            y_test[mask],
                            baseline_predictions[mask],
                        )
                    ),
                }

                subgroup_results.append(group_result)

    # Save all experiment results.
    output_dir = Path("results/robustness/numeric_perturbation")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "numeric_perturbation_results.csv",
        index=False,
    )

    subgroup_df = pd.DataFrame(subgroup_results)

    subgroup_df.to_csv(
        output_dir / "numeric_perturbation_subgroups.csv",
        index=False,
    )

    # Plot performance across perturbation levels.
    plot_df = results_df.set_index("Perturbation Level")

    plt.figure(figsize=(10, 6))

    for metric in ["Accuracy", "Balanced Accuracy", "ROC AUC"]:
        plt.plot(
            plot_df.index,
            plot_df[metric],
            marker="o",
            label=metric,
        )

    plt.axhline(
        baseline_metrics["ROC AUC"],
        linestyle="--",
        label="Baseline ROC AUC",
    )

    plt.title("Model Performance Under Numeric Perturbations")
    plt.xlabel("Perturbation Level")
    plt.ylabel("Performance Score")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "numeric_perturbation_performance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\n========== ANALYSIS COMPLETED ==========")

    print("\nOverall results:")
    print(results_df.to_string(index=False))

    print("\nSaved files:")
    print("- numeric_perturbation_results.csv")
    print("- numeric_perturbation_subgroups.csv")
    print("- numeric_perturbation_performance.png")


if __name__ == "__main__":
    run_numeric_perturbation()
