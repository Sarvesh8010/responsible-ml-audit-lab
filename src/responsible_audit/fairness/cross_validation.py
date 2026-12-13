
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
)

from responsible_audit.preprocessing.preprocessor import (
    load_data,
    extract_sensitive_features,
    create_preprocessor,
)

from responsible_audit.fairness.reweighing import (
    calculate_reweighing_weights,
)

from responsible_audit.fairness.fairness_metrics import (
    calculate_group_metrics,
    calculate_fairness_differences,
)


def calculate_expected_cost(y_true, y_pred):
    """
    Target encoding:
        0 = Good credit
        1 = Bad credit

    Actual bad predicted good = cost 5
    Actual good predicted bad = cost 1
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Inputs cannot be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("Inputs must have the same length.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("y_pred must contain only 0 and 1.")

    false_good_predictions = np.sum(
        (y_true == 1) & (y_pred == 0)
    )

    false_bad_predictions = np.sum(
        (y_true == 0) & (y_pred == 1)
    )

    total_cost = (
        5 * false_good_predictions
        + false_bad_predictions
    )

    return float(total_cost / len(y_true))


def run_cross_validation():

    print("\nLoading complete dataset...")

    features, targets = load_data()
    sensitive = extract_sensitive_features(features)

    # Six experiments: three baseline model families and
    # three additional Logistic Regression fairness strategies.
    experiments = {
        "Standard Logistic Regression": "standard",
        "Class Balanced Logistic Regression": "balanced",
        "Gender Reweighing": "gender",
        "Age Reweighing": "age_group",
        "Decision Tree": "decision_tree",
        "Random Forest": "random_forest",
    }

    cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=42,
    )

    # Generate the folds once so every experiment uses
    # exactly the same train/test partitions.
    folds = list(cv.split(features, targets))

    all_results = []

    print("\nStarting repeated stratified cross-validation...")
    print("Folds per repetition: 5")
    print("Repetitions: 3")
    print("Evaluations per experiment: 15")
    print(f"Experiments: {len(experiments)}")
    print(f"Total evaluations: {len(experiments) * len(folds)}")

    for experiment_name, strategy in experiments.items():

        print(f"\n{'=' * 65}")
        print(f"EXPERIMENT: {experiment_name}")
        print("=" * 65)

        for fold_number, (train_idx, test_idx) in enumerate(
            folds,
            start=1,
        ):

            X_train = features.iloc[train_idx]
            X_test = features.iloc[test_idx]

            y_train = targets.iloc[train_idx]
            y_test = targets.iloc[test_idx]

            sensitive_train = sensitive.iloc[train_idx]
            sensitive_test = sensitive.iloc[test_idx]

            # Fit preprocessing exclusively on the training fold.
            preprocessor = clone(create_preprocessor())

            X_train_processed = preprocessor.fit_transform(X_train)
            X_test_processed = preprocessor.transform(X_test)

            # Configure the model for the current experiment.
            if strategy == "decision_tree":

                model = DecisionTreeClassifier(
                    max_depth=5,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=42,
                )

            elif strategy == "random_forest":

                model = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                )

            else:

                model = LogisticRegression(
                    max_iter=2000,
                    random_state=42,
                )

                if strategy == "balanced":
                    model.set_params(class_weight="balanced")

            # Train using training-fold data only.
            if strategy in ["gender", "age_group"]:

                sample_weights = calculate_reweighing_weights(
                    sensitive_train[strategy],
                    y_train,
                )

                model.fit(
                    X_train_processed,
                    y_train,
                    sample_weight=sample_weights,
                )

            else:

                model.fit(
                    X_train_processed,
                    y_train,
                )

            predictions = model.predict(X_test_processed)

            probabilities = model.predict_proba(
                X_test_processed
            )[:, 1]

            fold_results = {
                "Experiment": experiment_name,
                "Fold": fold_number,
                "Accuracy": accuracy_score(y_test, predictions),
                "Balanced Accuracy": balanced_accuracy_score(
                    y_test, predictions
                ),
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1 Score": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "ROC AUC": roc_auc_score(
                    y_test, probabilities
                ),
                "Brier Score": brier_score_loss(
                    y_test, probabilities
                ),
                "Expected Credit Cost": calculate_expected_cost(
                    y_test, predictions
                ),
            }

            # Evaluate both protected attributes for every experiment.
            for attribute in ["gender", "age_group"]:

                group_metrics = calculate_group_metrics(
                    y_test,
                    predictions,
                    sensitive_test[attribute],
                )

                fairness_differences = calculate_fairness_differences(
                    group_metrics
                )

                for metric, value in fairness_differences.items():

                    fold_results[
                        f"{attribute} - {metric}"
                    ] = value

            all_results.append(fold_results)

            print(
                f"Completed fold {fold_number}/15 "
                f"for {experiment_name}"
            )

    results_df = pd.DataFrame(all_results)

    output_dir = Path("results/fairness/cross_validation")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save individual fold results.
    results_df.to_csv(
        output_dir / "cross_validation_fold_results.csv",
        index=False,
    )

    # Calculate descriptive mean and standard deviation.
    metric_columns = [
        column for column in results_df.columns
        if column not in ["Experiment", "Fold"]
    ]

    summary_df = (
        results_df
        .groupby("Experiment")[metric_columns]
        .agg(["mean", "std"])
    )

    summary_df.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary_df.columns
    ]

    summary_df = summary_df.reset_index()

    summary_df.to_csv(
        output_dir / "cross_validation_summary.csv",
        index=False,
    )

    print("\n\n========== CROSS-VALIDATION SUMMARY ==========")
    print(summary_df.round(4).to_string(index=False))

    print("\nCross-validation completed successfully!")

    print("\nEvaluations completed:", len(results_df))
    print("Experiments completed:", results_df["Experiment"].nunique())

    print("\nSaved files:")
    print(output_dir / "cross_validation_fold_results.csv")
    print(output_dir / "cross_validation_summary.csv")


if __name__ == "__main__":
    run_cross_validation()
