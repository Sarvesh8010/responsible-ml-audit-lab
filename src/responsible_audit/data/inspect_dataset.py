
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")

features = pd.read_csv(DATA_DIR / "german_credit_features.csv")
targets = pd.read_csv(DATA_DIR / "german_credit_targets.csv")

print("\n========== DATASET OVERVIEW ==========")
print("Dataset shape:", features.shape)
print("Target shape:", targets.shape)

print("\n========== FIRST 5 RECORDS ==========")
print(features.head().to_string())

print("\n========== DATA TYPES ==========")
print(features.dtypes.to_string())

print("\n========== UNIQUE VALUES PER ATTRIBUTE ==========")
for column in features.columns:
    print(f"\n{column}:")
    print("Unique values:", features[column].nunique())
    print("Sample values:", features[column].unique()[:10])

print("\n========== TARGET LABELS ==========")
print(targets.iloc[:, 0].value_counts())

print("\n========== MISSING VALUES ==========")
print(features.isnull().sum().sum())
print("Missing target values:", targets.isnull().sum().sum())

print("\nDataset inspection completed!")
