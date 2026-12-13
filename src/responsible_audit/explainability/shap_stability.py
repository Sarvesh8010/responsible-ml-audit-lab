
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from scipy.stats import spearmanr

from responsible_audit.preprocessing.preprocessor import prepare_data


def run_stability_analysis():
    print("\n========== SHAP STABILITY ANALYSIS ==========")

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

    X_train_df = pd.DataFrame(
        X_train,
        columns=feature_names,
    )

    X_test_df = pd.DataFrame(
        X_test,
        columns=feature_names,
    )

    background = X_train_df.sample(
        n=min(100, len(X_train_df)),
        random_state=42,
    )

    explainer = shap.LinearExplainer(
        model,
        background,
    )

    # Run explanations on 10 independently sampled subsets.
    number_of_runs = 10
    sample_size = min(50, len(X_test_df))

    importance_records = []
    importance_vectors = []

    print("\nRunning repeated SHAP explanations...")

    for run in range(number_of_runs):
        sample = X_test_df.sample(
            n=sample_size,
            replace=False,
            random_state=run + 100,
        )

        shap_values = explainer(sample)

        importance = np.abs(
            shap_values.values
        ).mean(axis=0)

        importance_vectors.append(importance)

        for feature, value in zip(feature_names, importance):
            importance_records.append({
                "Run": run + 1,
                "Feature": feature,
                "Mean Absolute SHAP Value": value,
            })

        print(
            f"Run {run + 1}/{number_of_runs} completed."
        )

    output_dir = Path("results/explainability/stability")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save feature importance across all runs.
    run_results = pd.DataFrame(importance_records)

    run_results.to_csv(
        output_dir / "shap_stability_runs.csv",
        index=False,
    )

    # Calculate mean and standard deviation across runs.
    importance_matrix = np.vstack(importance_vectors)

    stability_summary = pd.DataFrame({
        "Feature": feature_names,
        "Mean SHAP Importance": importance_matrix.mean(axis=0),
        "SHAP Importance Std": importance_matrix.std(axis=0),
    })

    stability_summary["Coefficient of Variation"] = (
        stability_summary["SHAP Importance Std"]
        / stability_summary["Mean SHAP Importance"].replace(0, np.nan)
    )

    stability_summary = stability_summary.sort_values(
        "Mean SHAP Importance",
        ascending=False,
    )

    stability_summary.to_csv(
        output_dir / "shap_stability_summary.csv",
        index=False,
    )

    # Compare feature rankings between every pair of runs.
    rank_correlations = []

    for i in range(number_of_runs):
        for j in range(i + 1, number_of_runs):
            correlation, _ = spearmanr(
                importance_vectors[i],
                importance_vectors[j],
            )

            rank_correlations.append({
                "Run 1": i + 1,
                "Run 2": j + 1,
                "Spearman Rank Correlation": correlation,
            })

    correlation_df = pd.DataFrame(rank_correlations)

    correlation_df.to_csv(
        output_dir / "shap_rank_correlations.csv",
        index=False,
    )

    average_correlation = correlation_df[
        "Spearman Rank Correlation"
    ].mean()

    print("\n========== STABILITY RESULTS ==========")

    print("\nTop 10 features by mean SHAP importance:")
    print(
        stability_summary.head(10).to_string(index=False)
    )

    print(
        "\nAverage pairwise Spearman rank correlation:",
        round(average_correlation, 4),
    )

    print(
        "\nInterpretation: Higher rank correlation indicates "
        "more consistent feature rankings across sampled subsets."
    )

    # Plot the top 10 features with their importance variation.
    top_features = stability_summary.head(10).sort_values(
        "Mean SHAP Importance"
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        top_features["Feature"],
        top_features["Mean SHAP Importance"],
        xerr=top_features["SHAP Importance Std"],
        capsize=4,
    )

    plt.title("SHAP Feature Importance Stability")
    plt.xlabel("Mean Absolute SHAP Value (error bars = standard deviation)")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        output_dir / "shap_stability_plot.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nSHAP stability analysis completed successfully!")

    print("\nSaved files:")
    print("- shap_stability_runs.csv")
    print("- shap_stability_summary.csv")
    print("- shap_rank_correlations.csv")
    print("- shap_stability_plot.png")


if __name__ == "__main__":
    run_stability_analysis()
