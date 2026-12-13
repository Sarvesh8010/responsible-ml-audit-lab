
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from fairlearn.reductions import (
    ExponentiatedGradient,
    DemographicParity
)

from responsible_audit.preprocessing.preprocessor import (
    prepare_data
)

from responsible_audit.fairness.fairness_metrics import (
    audit_attribute
)


def run_exponentiated_gradient():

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

    output_dir = Path("results/fairness/exponentiated_gradient")
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = ["gender", "age_group"]

    all_results = []

    # Convert target so that 1 = Good credit (favourable outcome).
    y_train_good = 1 - y_train
    y_test_good = 1 - y_test

    for attribute in experiments:

        print(f"\n{'=' * 65}")
        print(f"EXPONENTIATED GRADIENT: {attribute.upper()}")
        print("=" * 65)

        model = ExponentiatedGradient(
            estimator=LogisticRegression(
                max_iter=2000,
                random_state=42
            ),
            constraints=DemographicParity(),
            eps=0.01,
            max_iter=50
        )

        model.fit(
            X_train,
            y_train_good,
            sensitive_features=sensitive_train[attribute]
        )

        # Fairlearn predicts 1 = Good, 0 = Bad.
        good_predictions = model.predict(X_test)

        # Convert back to project convention:
        # 0 = Good, 1 = Bad.
        bad_predictions = 1 - good_predictions

        accuracy = accuracy_score(
            y_test,
            bad_predictions
        )

        print(f"Accuracy: {accuracy:.4f}")

        print("\nAuditing gender...")
        gender_metrics, gender_differences = audit_attribute(
            y_test,
            bad_predictions,
            sensitive_test["gender"],
            "Gender"
        )

        print("\nAuditing age...")
        age_metrics, age_differences = audit_attribute(
            y_test,
            bad_predictions,
            sensitive_test["age_group"],
            "Age"
        )

        for audited_attribute, differences in [
            ("gender", gender_differences),
            ("age_group", age_differences)
        ]:

            for metric, value in differences.items():

                all_results.append({
                    "Mitigation": f"ExponentiatedGradient - {attribute}",
                    "Audited Attribute": audited_attribute,
                    "Metric": metric,
                    "Value": value,
                    "Accuracy": accuracy
                })

        joblib.dump(
            model,
            output_dir / f"exponentiated_gradient_{attribute}.joblib"
        )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        output_dir / "exponentiated_gradient_results.csv",
        index=False
    )

    print("\n========== EXPONENTIATED GRADIENT SUMMARY ==========")
    print(results_df.round(4).to_string(index=False))

    print("\nExperiment completed successfully!")
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    run_exponentiated_gradient()
