
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
)

from responsible_audit.preprocessing.preprocessor import prepare_data
from responsible_audit.models.train_models import calculate_expected_cost


MODEL_DIR = Path("results/models")
BASELINE_PATH = Path("results/baseline_model_results.csv")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}

METRICS = [
    "Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC",
    "Brier Score",
    "Expected Credit Cost",
]

TOLERANCE = 1e-10


def calculate_metrics(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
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
        "ROC AUC": roc_auc_score(y_test, probabilities),
        "Brier Score": brier_score_loss(
            y_test, probabilities
        ),
        "Expected Credit Cost": calculate_expected_cost(
            y_test, predictions
        ),
    }


def main():
    print("=" * 65)
    print("MODEL CHECKPOINT REPRODUCIBILITY AUDIT")
    print("=" * 65)

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(BASELINE_PATH)

    baseline = pd.read_csv(BASELINE_PATH)

    if baseline["Model"].duplicated().any():
        raise ValueError("Duplicate model entries in baseline results.")

    print("\nPreparing the original holdout split...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor,
    ) = prepare_data()

    print("\nChecking feature compatibility...")

    if X_test.shape[1] != 61:
        raise AssertionError(
            f"Expected 61 processed features, got {X_test.shape[1]}"
        )

    print(f"Processed test shape: {X_test.shape}")

    all_passed = True
    comparison_rows = []

    for model_name, filename in MODEL_FILES.items():
        model_path = MODEL_DIR / filename

        print(f"\n{'-' * 65}")
        print(f"MODEL: {model_name}")

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        model = joblib.load(model_path)

        if model.n_features_in_ != X_test.shape[1]:
            raise AssertionError(
                f"{model_name}: checkpoint expects "
                f"{model.n_features_in_} features, "
                f"but preprocessing produced {X_test.shape[1]}."
            )

        actual = calculate_metrics(model, X_test, y_test)

        baseline_row = baseline.loc[
            baseline["Model"] == model_name
        ]

        if len(baseline_row) != 1:
            raise ValueError(
                f"Expected exactly one baseline row for {model_name}."
            )

        baseline_row = baseline_row.iloc[0]

        model_passed = True

        print("\nMetric comparison:")

        for metric in METRICS:
            expected = float(baseline_row[metric])
            observed = float(actual[metric])
            difference = abs(expected - observed)

            passed = np.isclose(
                expected,
                observed,
                atol=TOLERANCE,
                rtol=0
            )

            if not passed:
                model_passed = False
                all_passed = False

            status = "PASS" if passed else "FAIL"

            print(
                f"{metric:25s} "
                f"Baseline={expected:.12f} "
                f"Current={observed:.12f} "
                f"Difference={difference:.12g} "
                f"[{status}]"
            )

            comparison_rows.append({
                "Model": model_name,
                "Metric": metric,
                "Baseline": expected,
                "Reproduced": observed,
                "Absolute Difference": difference,
                "Status": status,
            })

        print(
            f"\n{model_name}: "
            f"{'PASS' if model_passed else 'FAIL'}"
        )

    output_path = Path(
        "results/model_reproducibility_comparison.csv"
    )

    pd.DataFrame(comparison_rows).to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 65)
    print(
        "OVERALL RESULT:",
        "PASS" if all_passed else "FAIL"
    )
    print(f"Comparison report: {output_path}")
    print("=" * 65)

    if not all_passed:
        raise SystemExit(
            "Reproducibility differences detected. "
            "Existing checkpoints were not modified."
        )


if __name__ == "__main__":
    main()
