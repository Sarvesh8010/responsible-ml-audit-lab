import pandas as pd

files = [
    "results/privacy/differential_privacy/differential_privacy_results.csv",
    "results/privacy/differential_privacy/dp_fairness_summary.csv",
    "results/privacy/differential_privacy/dp_group_fairness_results.csv",
    "results/robustness/comparison/robustness_comparison.csv",
]

for file in files:
    df = pd.read_csv(file)

    print("\n###", file)
    print("\nMissing values by column:")
    print(df.isna().sum()[df.isna().sum() > 0])

    print("\nRows containing missing values:")
    print(df[df.isna().any(axis=1)].to_string(index=False))

print("\n### K-ANONYMITY SUMMARY")
df = pd.read_csv(
    "results/privacy/k_anonymity/k_anonymity_summary.csv"
)
print(df.to_string(index=False))

print("\n### DP UTILITY SUMMARY")
df = pd.read_csv(
    "results/privacy/differential_privacy/dp_utility_mean_std.csv"
)
print(df.to_string(index=False))

print("\n### DP FAIRNESS MEAN/STD")
df = pd.read_csv(
    "results/privacy/differential_privacy/dp_fairness_mean_std.csv"
)
print(df.to_string(index=False))