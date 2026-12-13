
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import spearmanr


def run_explainability_comparison():

    print("\n========== EXPLAINABILITY COMPARISON ==========")

    shap_path = Path(
        "results/explainability/shap_global_importance.csv"
    )

    permutation_path = Path(
        "results/explainability/permutation/permutation_importance.csv"
    )

    output_dir = Path(
        "results/explainability/comparison"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load results from both explainability techniques.
    shap_df = pd.read_csv(shap_path)
    permutation_df = pd.read_csv(permutation_path)

    # Keep the relevant columns.
    shap_df = shap_df[
        ["Feature", "Mean Absolute SHAP Value"]
    ].copy()

    permutation_df = permutation_df[
        ["Feature", "ROC AUC Importance Mean"]
    ].copy()

    # Merge using feature names.
    comparison = pd.merge(
        shap_df,
        permutation_df,
        on="Feature",
        how="outer",
        indicator=True,
    )

    unmatched = comparison[
        comparison["_merge"] != "both"
    ]

    if not unmatched.empty:
        print("\nWARNING: Some features did not match:")
        print(unmatched[["Feature", "_merge"]].to_string(index=False))
        raise ValueError(
            "SHAP and permutation feature names do not match."
        )

    comparison = comparison.drop(columns="_merge")

    # Rank features: rank 1 = highest importance.
    comparison["SHAP Rank"] = comparison[
        "Mean Absolute SHAP Value"
    ].rank(
        ascending=False,
        method="average",
    )

    comparison["Permutation Rank"] = comparison[
        "ROC AUC Importance Mean"
    ].rank(
        ascending=False,
        method="average",
    )

    comparison["Rank Difference"] = (
        comparison["SHAP Rank"]
        - comparison["Permutation Rank"]
    )

    comparison = comparison.sort_values(
        "SHAP Rank"
    )

    # Calculate rank correlation.
    correlation, p_value = spearmanr(
        comparison["SHAP Rank"],
        comparison["Permutation Rank"],
    )

    # Calculate overlap among the top 10 features.
    shap_top_10 = set(
        comparison.nsmallest(10, "SHAP Rank")["Feature"]
    )

    permutation_top_10 = set(
        comparison.nsmallest(10, "Permutation Rank")["Feature"]
    )

    overlap = shap_top_10.intersection(
        permutation_top_10
    )

    # Save complete comparison.
    comparison.to_csv(
        output_dir / "explainability_comparison.csv",
        index=False,
    )

    # Save comparison summary.
    summary = pd.DataFrame([{
        "Spearman Rank Correlation": correlation,
        "Spearman P Value": p_value,
        "Top 10 SHAP Features": len(shap_top_10),
        "Top 10 Permutation Features": len(permutation_top_10),
        "Top 10 Overlap Count": len(overlap),
        "Top 10 Overlap Percentage": len(overlap) / 10 * 100,
    }])

    summary.to_csv(
        output_dir / "explainability_comparison_summary.csv",
        index=False,
    )

    # Save the overlapping top features.
    overlap_df = comparison[
        comparison["Feature"].isin(overlap)
    ].sort_values("SHAP Rank")

    overlap_df.to_csv(
        output_dir / "top_10_common_features.csv",
        index=False,
    )

    # Print findings.
    print("\nSpearman rank correlation:")
    print(round(correlation, 4))

    print("\nSpearman p-value:")
    print(round(p_value, 4))

    print("\nTop 10 feature overlap:")
    print(f"{len(overlap)} out of 10")

    print("\nCommon top features:")
    print(overlap_df["Feature"].to_string(index=False))

    print("\nTop 10 features by SHAP:")
    print(
        comparison.nsmallest(10, "SHAP Rank")[
            ["Feature", "SHAP Rank", "Permutation Rank"]
        ].to_string(index=False)
    )

    print("\nTop 10 features by permutation:")
    print(
        comparison.nsmallest(10, "Permutation Rank")[
            ["Feature", "SHAP Rank", "Permutation Rank"]
        ].to_string(index=False)
    )

    # Visualise ranking comparison.
    plt.figure(figsize=(9, 7))

    plt.scatter(
        comparison["SHAP Rank"],
        comparison["Permutation Rank"],
    )

    plt.plot(
        [1, 61],
        [1, 61],
        linestyle="--",
    )

    plt.title("SHAP vs Permutation Feature Rankings")
    plt.xlabel("SHAP Feature Rank")
    plt.ylabel("Permutation Feature Rank")
    plt.tight_layout()

    plt.savefig(
        output_dir / "feature_rank_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Visualise the top 10 features from both methods.
    top_features = comparison.nsmallest(
        10,
        "SHAP Rank",
    ).sort_values("SHAP Rank", ascending=False)

    positions = np.arange(len(top_features))
    width = 0.35

    plt.figure(figsize=(12, 7))

    plt.barh(
        positions - width / 2,
        top_features["SHAP Rank"],
        width,
        label="SHAP Rank",
    )

    plt.barh(
        positions + width / 2,
        top_features["Permutation Rank"],
        width,
        label="Permutation Rank",
    )

    plt.yticks(
        positions,
        top_features["Feature"],
    )

    plt.gca().invert_xaxis()
    plt.xlabel("Feature Rank (lower is better)")
    plt.title("Top 10 Feature Ranking Comparison")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "top_10_ranking_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print("\n========== COMPARISON COMPLETED ==========")

    print("\nSaved files:")
    print("- explainability_comparison.csv")
    print("- explainability_comparison_summary.csv")
    print("- top_10_common_features.csv")
    print("- feature_rank_comparison.png")
    print("- top_10_ranking_comparison.png")


if __name__ == "__main__":
    run_explainability_comparison()
