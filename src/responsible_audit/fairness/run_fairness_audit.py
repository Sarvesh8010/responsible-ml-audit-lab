
from pathlib import Path

import joblib
import pandas as pd

from responsible_audit.preprocessing.preprocessor import (
    prepare_data
)

from responsible_audit.fairness.fairness_metrics import (
    audit_attribute
)

from responsible_audit.fairness.bootstrap import (
    bootstrap_fairness_intervals
)


def run_fairness_audit():

    print("\nPreparing test data...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor
    ) = prepare_data()

    model_dir = Path("results/models")
    output_dir = Path("results/fairness")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_files = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree": "decision_tree.joblib",
        "Random Forest": "random_forest.joblib"
    }

    all_results = []
    all_group_results = []
    all_bootstrap_results = []

    for model_name, filename in model_files.items():

        print(f"\n\n{'=' * 60}")
        print(f"FAIRNESS AUDIT: {model_name}")
        print("=" * 60)

        model = joblib.load(model_dir / filename)
        predictions = model.predict(X_test)

        for attribute in ["gender", "age_group"]:

            group_metrics, differences = audit_attribute(
                y_test,
                predictions,
                sensitive_test[attribute],
                attribute
            )

            group_metrics["Model"] = model_name
            group_metrics["Attribute"] = attribute
            all_group_results.append(group_metrics)

            for metric, value in differences.items():

                all_results.append({
                    "Model": model_name,
                    "Attribute": attribute,
                    "Metric": metric,
                    "Value": value
                })

            print(
                f"\nCalculating bootstrap confidence intervals "
                f"for {attribute}..."
            )

            bootstrap_results = bootstrap_fairness_intervals(
                y_true=y_test,
                y_pred=predictions,
                sensitive_features=sensitive_test[attribute],
                attribute_name=attribute,
                n_bootstrap=2000,
                confidence_level=0.95,
                random_state=42,
                minimum_valid_fraction=0.80
            )

            bootstrap_results["Model"] = model_name

            all_bootstrap_results.append(
                bootstrap_results
            )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        output_dir / "fairness_comparison.csv",
        index=False
    )

    group_results_df = pd.concat(
        all_group_results,
        ignore_index=True
    )

    group_results_df.to_csv(
        output_dir / "group_level_fairness.csv",
        index=False
    )

    bootstrap_results_df = pd.concat(
        all_bootstrap_results,
        ignore_index=True
    )

    bootstrap_results_df.to_csv(
        output_dir / "fairness_bootstrap_confidence_intervals.csv",
        index=False
    )

    print("\n========== FAIRNESS COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    print("\n========== GROUP-LEVEL RESULTS ==========")
    print(group_results_df.round(4).to_string(index=False))

    print("\n========== BOOTSTRAP CONFIDENCE INTERVALS ==========")
    print(bootstrap_results_df.round(4).to_string(index=False))

    print("\nFairness audit completed!")

    print("\nSaved:")
    print(output_dir / "fairness_comparison.csv")
    print(output_dir / "group_level_fairness.csv")
    print(
        output_dir
        / "fairness_bootstrap_confidence_intervals.csv"
    )


if __name__ == "__main__":
    run_fairness_audit()
