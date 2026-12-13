from pathlib import Path
import pandas as pd

output_dir = Path("results/privacy/differential_privacy")

utility_path = output_dir / "differential_privacy_results.csv"
fairness_path = output_dir / "dp_fairness_summary.csv"

utility = pd.read_csv(utility_path)
fairness = pd.read_csv(fairness_path)

utility_metrics = [
    "Accuracy", "Balanced Accuracy", "Precision_Bad", "Recall_Bad",
    "F1_Bad", "ROC_AUC_Bad", "Brier_Score_Bad", "Expected_Credit_Cost",
]

fairness_metrics = [
    "Demographic_Parity_Gap", "Disparate_Impact_Ratio",
    "Equal_Opportunity_Gap_Good", "FPR_Gap_Bad",
]

dp_utility = utility[utility["Epsilon"].notna()].copy()
dp_fairness = fairness[fairness["Epsilon"].notna()].copy()

utility_summary = (
    dp_utility.groupby("Epsilon")[utility_metrics]
    .agg(["mean", "std"])
)
utility_summary.columns = [
    f"{metric}_{statistic}"
    for metric, statistic in utility_summary.columns
]
utility_summary.reset_index().to_csv(
    output_dir / "dp_utility_mean_std.csv", index=False
)

fairness_summary = (
    dp_fairness.groupby(["Epsilon", "Sensitive_Attribute"])[fairness_metrics]
    .agg(["mean", "std"])
)
fairness_summary.columns = [
    f"{metric}_{statistic}"
    for metric, statistic in fairness_summary.columns
]
fairness_summary.reset_index().to_csv(
    output_dir / "dp_fairness_mean_std.csv", index=False
)

print("DP summaries regenerated from existing results.")
print("Raw utility records:", len(utility))
print("DP utility records:", len(dp_utility))
print("Utility summary shape:", utility_summary.shape)
print("Fairness summary shape:", fairness_summary.shape)