
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from responsible_audit.preprocessing.preprocessor import (
    prepare_data
)

from responsible_audit.fairness.reweighing import (
    calculate_reweighing_weights
)

from responsible_audit.fairness.fairness_metrics import (
    audit_attribute
)

def run_reweighing():

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor
    ) = prepare_data()

    experiments = {
        "Standard Logistic Regression": "standard",
        "Class Balanced Logistic Regression": "balanced",
        "Gender Reweighing": "gender",
        "Age Reweighing": "age_group"
    }

    output_dir = Path("results/fairness")
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_results = []

    for experiment_name, attribute in experiments.items():

        print(f"\n{'=' * 60}")
        print(f"EXPERIMENT: {experiment_name}")
        print("=" * 60)

        model = LogisticRegression(
            max_iter=2000,
            random_state=42
        )

        if attribute == "standard":

            model.fit(X_train, y_train)

        elif attribute == "balanced":

            model.set_params(class_weight="balanced")
            model.fit(X_train, y_train)

        else:

            sample_weights = calculate_reweighing_weights(
                sensitive_train[attribute],
                y_train
            )

            model.fit(
                X_train,
                y_train,
                sample_weight=sample_weights
            )

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        roc_auc = roc_auc_score(y_test, probabilities)

        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")

        for audit_attribute_name in ["gender", "age_group"]:

            group_metrics, differences = audit_attribute(
                y_test,
                predictions,
                sensitive_test[audit_attribute_name],
                audit_attribute_name
            )

            for metric, value in differences.items():

                comparison_results.append({
                    "Experiment": experiment_name,
                    "Audited Attribute": audit_attribute_name,
                    "Metric": metric,
                    "Value": value,
                    "Accuracy": accuracy,
                    "ROC AUC": roc_auc
                })

        joblib.dump(
            model,
            output_dir / (
                experiment_name.lower().replace(" ", "_")
                + "_model.joblib"
            )
        )

    results_df = pd.DataFrame(comparison_results)

    results_df.to_csv(
        output_dir / "reweighing_comparison.csv",
        index=False
    )

    print("\n========== REWEIGHING COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    print("\nReweighing experiments completed!")
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    run_reweighing()
