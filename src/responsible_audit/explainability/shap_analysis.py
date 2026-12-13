
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from responsible_audit.preprocessing.preprocessor import prepare_data
# from responsible_audit.models.train_models import (
#     LogisticRegression,
# )


def run_shap_analysis():
    print("\n========== SHAP EXPLAINABILITY ANALYSIS ==========")

    # Prepare the same train-test split used for baseline training.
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
    import joblib

    model_path = Path("results/models/logistic_regression.joblib")
    model = joblib.load(model_path)

    # Get readable names for the processed features.
    feature_names = preprocessor.get_feature_names_out()

    X_train_df = pd.DataFrame(
        X_train,
        columns=feature_names,
    )

    X_test_df = pd.DataFrame(
        X_test,
        columns=feature_names,
    )

    # Explain the model's predicted probability of bad credit.
    # In our project: 0 = Good credit, 1 = Bad credit.
    background = X_train_df.sample(
        n=min(100, len(X_train_df)),
        random_state=42,
    )

    explanation_data = X_test_df.sample(
        n=min(100, len(X_test_df)),
        random_state=42,
    )

    print("\nCreating SHAP explainer...")

    explainer = shap.LinearExplainer(
        model,
        background,
    )

    shap_values = explainer(explanation_data)

    # Save all explainability outputs.
    output_dir = Path("results/explainability")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Global feature importance: average absolute SHAP value.
    importance = np.abs(shap_values.values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean Absolute SHAP Value": importance,
    }).sort_values(
        "Mean Absolute SHAP Value",
        ascending=False,
    )

    importance_df.to_csv(
        output_dir / "shap_global_importance.csv",
        index=False,
    )

    print("\nTop 10 influential features:")
    print(importance_df.head(10).to_string(index=False))

    # Global SHAP bar chart.
    plt.figure()
    shap.plots.bar(
        shap_values,
        max_display=15,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "shap_global_importance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # SHAP beeswarm plot: shows direction and magnitude of contributions.
    plt.figure()
    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Local explanation for the first test record.
    plt.figure()
    shap.plots.waterfall(
        shap_values[0],
        max_display=15,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "shap_local_explanation.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print("\nSHAP analysis completed successfully!")
    print("Saved outputs:")
    print("- results/explainability/shap_global_importance.csv")
    print("- results/explainability/shap_global_importance.png")
    print("- results/explainability/shap_beeswarm.png")
    print("- results/explainability/shap_local_explanation.png")


if __name__ == "__main__":
    run_shap_analysis()
