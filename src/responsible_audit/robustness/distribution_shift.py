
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


def run_distribution_shift():

    print("\n========== DISTRIBUTION SHIFT ANALYSIS ==========")

    features, targets = load_data()
    sensitive = extract_sensitive_features(features)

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

    # Fit preprocessing using training data only.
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

    baseline_metrics = {
        "Accuracy": accuracy_score(
            y_test,
            baseline_predictions,
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_test,
            baseline_predictions,
        ),
        "ROC AUC": roc_auc_score(
            y_test,
            baseline_probabilities,
        ),
    }

    print("\nBaseline performance:")

    for metric, value in baseline_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Shift intensity measured in training standard deviations.
    shift_levels = [0.25, 0.50, 1.00]

    training_means = X_train[NUMERICAL_FEATURES].mean()
    training_stds = X_train[NUMERICAL_FEATURES].std()

    results = []
    subgroup_results = []

    print("\nRunning distribution shift experiments...")

    for level in shift_levels:

        shifted_data = X_test.copy()

        # Apply a positive distribution shift to numerical features.
        for column in NUMERICAL_FEATURES:

            shifted_data[column] = (
                shifted_data[column]
                + level * training_stds[column]
            )

            # Keep values within the observed training range.
            shifted_data[column] = shifted_data[column].clip(
                lower=X_train[column].min(),
                upper=X_train[column].max(),
            )

        # Use the original training-fitted preprocessor.
        X_shifted_processed = preprocessor.transform(
            shifted_data
        )

        predictions = model.predict(
            X_shifted_processed
        )

        probabilities = model.predict_proba(
            X_shifted_processed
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
            "Shift Level": f"{level} SD",
            "Shift Standard Deviations": level,
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_accuracy,
            "ROC AUC": roc_auc,
            "Prediction Flip Rate": flip_rate,
            "Mean Absolute Probability Change": probability_change,
        })

        print(f"\nShift level: {level} standard deviations")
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

                shifted_group_accuracy = accuracy_score(
                    y_test[mask],
                    predictions[mask],
                )

                subgroup_results.append({
                    "Shift Level": f"{level} SD",
                    "Attribute": attribute,
                    "Group": group,
                    "Sample Count": int(mask.sum()),
                    "Baseline Accuracy": baseline_group_accuracy,
                    "Shifted Accuracy": shifted_group_accuracy,
                    "Accuracy Change": (
                        shifted_group_accuracy
                        - baseline_group_accuracy
                    ),
                })

    # Save experiment outputs.
    output_dir = Path(
        "results/robustness/distribution_shift"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "distribution_shift_results.csv",
        index=False,
    )

    subgroup_df = pd.DataFrame(subgroup_results)

    subgroup_df.to_csv(
        output_dir / "distribution_shift_subgroups.csv",
        index=False,
    )

    # Visualise performance degradation.
    plt.figure(figsize=(10, 6))

    for metric in [
        "Accuracy",
        "Balanced Accuracy",
        "ROC AUC",
    ]:

        plt.plot(
            results_df["Shift Level"],
            results_df[metric],
            marker="o",
            label=metric,
        )

    plt.axhline(
        baseline_metrics["ROC AUC"],
        linestyle="--",
        label="Baseline ROC AUC",
    )

    plt.title(
        "Model Performance Under Distribution Shift"
    )

    plt.xlabel("Distribution Shift Intensity")
    plt.ylabel("Performance Score")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "distribution_shift_performance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\n========== ANALYSIS COMPLETED ==========")

    print("\nOverall results:")
    print(results_df.to_string(index=False))

    print("\nSaved files:")
    print("- distribution_shift_results.csv")
    print("- distribution_shift_subgroups.csv")
    print("- distribution_shift_performance.png")


if __name__ == "__main__":
    run_distribution_shift()
