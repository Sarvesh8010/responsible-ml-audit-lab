
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from responsible_audit.preprocessing.preprocessor import prepare_data


def run_permutation_analysis():
    print("\n========== PERMUTATION FEATURE IMPORTANCE ==========")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor,
    ) = prepare_data()

    model = joblib.load(
        "results/models/logistic_regression.joblib"
    )

    feature_names = preprocessor.get_feature_names_out()

    X_test_df = np.asarray(X_test)

    y_test_array = np.asarray(y_test)

    output_dir = Path("results/explainability/permutation")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nCalculating permutation importance using ROC AUC...")

    roc_results = permutation_importance(
        model,
        X_test_df,
        y_test_array,
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
        n_jobs=-1,
    )

    print("Calculating permutation importance using balanced accuracy...")

    balanced_results = permutation_importance(
        model,
        X_test_df,
        y_test_array,
        scoring="balanced_accuracy",
        n_repeats=20,
        random_state=42,
        n_jobs=-1,
    )

    results_df = pd.DataFrame({
        "Feature": feature_names,
        "ROC AUC Importance Mean": roc_results.importances_mean,
        "ROC AUC Importance Std": roc_results.importances_std,
        "Balanced Accuracy Importance Mean": balanced_results.importances_mean,
        "Balanced Accuracy Importance Std": balanced_results.importances_std,
    })

    results_df = results_df.sort_values(
        "ROC AUC Importance Mean",
        ascending=False,
    )

    results_df.to_csv(
        output_dir / "permutation_importance.csv",
        index=False,
    )

    print("\nTop 10 features by ROC AUC importance:")
    print(
        results_df.head(10).to_string(index=False)
    )

    # Save ROC AUC feature importance chart.
    top_features = results_df.head(15).sort_values(
        "ROC AUC Importance Mean"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["Feature"],
        top_features["ROC AUC Importance Mean"],
        xerr=top_features["ROC AUC Importance Std"],
        capsize=4,
    )

    plt.axvline(0, linewidth=1)
    plt.title("Permutation Feature Importance - ROC AUC")
    plt.xlabel("Decrease in ROC AUC after permutation")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        output_dir / "permutation_importance_roc_auc.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Save balanced accuracy feature importance chart.
    balanced_top = results_df.reindex(
        results_df["Balanced Accuracy Importance Mean"]
        .abs()
        .sort_values(ascending=False)
        .index
    ).head(15).sort_values(
        "Balanced Accuracy Importance Mean"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        balanced_top["Feature"],
        balanced_top["Balanced Accuracy Importance Mean"],
        xerr=balanced_top["Balanced Accuracy Importance Std"],
        capsize=4,
    )

    plt.axvline(0, linewidth=1)
    plt.title("Permutation Feature Importance - Balanced Accuracy")
    plt.xlabel("Decrease in Balanced Accuracy after permutation")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        output_dir / "permutation_importance_balanced_accuracy.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Calculate baseline performance.
    probabilities = model.predict_proba(X_test_df)[:, 1]
    predictions = model.predict(X_test_df)

    baseline_roc_auc = roc_auc_score(
        y_test_array,
        probabilities,
    )

    baseline_balanced_accuracy = balanced_accuracy_score(
        y_test_array,
        predictions,
    )

    print("\nBaseline performance:")
    print("ROC AUC:", round(baseline_roc_auc, 4))
    print(
        "Balanced Accuracy:",
        round(baseline_balanced_accuracy, 4),
    )

    print("\nPermutation importance analysis completed!")

    print("\nSaved files:")
    print("- permutation_importance.csv")
    print("- permutation_importance_roc_auc.png")
    print("- permutation_importance_balanced_accuracy.png")


if __name__ == "__main__":
    run_permutation_analysis()
