
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from responsible_audit.preprocessing.preprocessor import prepare_data


def analyse_subgroups(shap_values, sensitive_features, feature_names, attribute):
    """Calculate and save SHAP feature importance for each demographic group."""

    output_dir = Path("results/explainability/subgroups")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    groups = sensitive_features[attribute].dropna().unique()

    for group in sorted(groups):
        mask = sensitive_features[attribute].to_numpy() == group

        group_values = shap_values.values[mask]

        if len(group_values) == 0:
            continue

        # Average absolute SHAP contribution for each feature.
        importance = np.abs(group_values).mean(axis=0)

        group_df = pd.DataFrame({
            "Attribute": attribute,
            "Group": group,
            "Group Sample Count": len(group_values),
            "Feature": feature_names,
            "Mean Absolute SHAP Value": importance,
        })

        results.append(group_df)

        # Plot the 10 most influential features for this group.
        top_features = (
            group_df.nlargest(10, "Mean Absolute SHAP Value")
            .sort_values("Mean Absolute SHAP Value")
        )

        plt.figure(figsize=(10, 6))

        plt.barh(
            top_features["Feature"],
            top_features["Mean Absolute SHAP Value"],
        )

        plt.title(
            f"Top SHAP Features - {attribute}: {group}"
        )
        plt.xlabel("Mean Absolute SHAP Value")
        plt.ylabel("Feature")
        plt.tight_layout()

        safe_group = (
            str(group)
            .lower()
            .replace(" ", "_")
            .replace("<", "lt")
            .replace(">", "gt")
            .replace("(", "")
            .replace(")", "")
            .replace("+", "plus")
            .replace("-", "_")
        )

        filename = f"{attribute}_{safe_group}.png"

        plt.savefig(
            output_dir / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        print(
            f"{attribute} - {group}: "
            f"{len(group_values)} records analysed."
        )

    if results:
        combined = pd.concat(results, ignore_index=True)

        combined.to_csv(
            output_dir / f"shap_{attribute}_importance.csv",
            index=False,
        )

        return combined

    return pd.DataFrame()


def run_subgroup_analysis():
    print("\n========== SHAP SUBGROUP ANALYSIS ==========")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor,
    ) = prepare_data()

    # Load the trained Logistic Regression model.
    model = joblib.load(
        "results/models/logistic_regression.joblib"
    )

    feature_names = preprocessor.get_feature_names_out()

    X_train_df = pd.DataFrame(
        X_train,
        columns=feature_names,
    )

    X_test_df = pd.DataFrame(
        X_test,
        columns=feature_names,
    )

    # Reset indices to preserve row alignment with transformed data.
    sensitive_test = sensitive_test.reset_index(drop=True)

    background = X_train_df.sample(
        n=min(100, len(X_train_df)),
        random_state=42,
    )

    print("\nGenerating SHAP values for test records...")

    explainer = shap.LinearExplainer(
        model,
        background,
    )

    # Explain predicted probability of bad credit (class 1).
    shap_values = explainer(X_test_df)

    print("\nAnalysing gender groups...")

    gender_results = analyse_subgroups(
        shap_values,
        sensitive_test,
        feature_names,
        "gender",
    )

    print("\nAnalysing age groups...")

    age_results = analyse_subgroups(
        shap_values,
        sensitive_test,
        feature_names,
        "age_group",
    )

    print("\n========== SUBGROUP ANALYSIS COMPLETE ==========")

    print("\nGender subgroup records:")
    print(
        gender_results.groupby("Group")["Group Sample Count"]
        .first()
        .to_string()
    )

    print("\nAge subgroup records:")
    print(
        age_results.groupby("Group")["Group Sample Count"]
        .first()
        .to_string()
    )

    print("\nSaved results in:")
    print("results/explainability/subgroups/")


if __name__ == "__main__":
    run_subgroup_analysis()
