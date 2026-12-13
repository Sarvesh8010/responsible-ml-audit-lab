
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from fairlearn.postprocessing import ThresholdOptimizer

from responsible_audit.preprocessing.preprocessor import (
    prepare_data
)

from responsible_audit.fairness.fairness_metrics import (
    audit_attribute
)


def run_threshold_optimizer():

    print("\nPreparing dataset...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor
    ) = prepare_data()

    output_dir = Path("results/fairness/threshold_optimizer")
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = ["gender", "age_group"]

    all_results = []

    # Convert target: 1 = Good credit, 0 = Bad credit.
    y_train_good = 1 - y_train

    for attribute in experiments:

        print(f"\n{'=' * 65}")
        print(f"THRESHOLD OPTIMIZER: {attribute.upper()}")
        print("=" * 65)

        base_model = LogisticRegression(
            max_iter=2000,
            random_state=42
        )

        optimizer = ThresholdOptimizer(
            estimator=base_model,
            constraints="equalized_odds",
            objective="balanced_accuracy_score",
            predict_method="predict_proba",
            prefit=False
        )

        optimizer.fit(
            X_train,
            y_train_good,
            sensitive_features=sensitive_train[attribute]
        )

        # Use demographic information at prediction time
        good_predictions = optimizer.predict(
            X_test,
            sensitive_features=sensitive_test[attribute]
        )

        # Convert back to project convention:
        # 0 = Good credit, 1 = Bad credit.
        bad_predictions = 1 - good_predictions

        accuracy = accuracy_score(
            y_test,
            bad_predictions
        )

        print(f"Accuracy: {accuracy:.4f}")

        for audited_attribute in ["gender", "age_group"]:

            group_metrics, differences = audit_attribute(
                y_test,
                bad_predictions,
                sensitive_test[audited_attribute],
                audited_attribute
            )

            for metric, value in differences.items():

                all_results.append({
                    "Mitigation": f"ThresholdOptimizer - {attribute}",
                    "Audited Attribute": audited_attribute,
                    "Metric": metric,
                    "Value": value,
                    "Accuracy": accuracy
                })

        joblib.dump(
            optimizer,
            output_dir / f"threshold_optimizer_{attribute}.joblib"
        )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        output_dir / "threshold_optimizer_results.csv",
        index=False
    )

    print("\n========== THRESHOLD OPTIMIZER SUMMARY ==========")
    print(results_df.round(4).to_string(index=False))

    print("\nThresholdOptimizer experiment completed!")
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    run_threshold_optimizer()
