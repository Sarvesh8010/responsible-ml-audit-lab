
from ucimlrepo import fetch_ucirepo
from pathlib import Path
import pandas as pd


def download_german_credit():
    print("Downloading German Credit dataset...")

    dataset = fetch_ucirepo(id=144)

    features = dataset.data.features
    targets = dataset.data.targets

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    features.to_csv(
        output_dir / "german_credit_features.csv",
        index=False
    )

    targets.to_csv(
        output_dir / "german_credit_targets.csv",
        index=False
    )

    print("\nDownload successful!")
    print("Features shape:", features.shape)
    print("Targets shape:", targets.shape)

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nTarget distribution:")
    print(targets.iloc[:, 0].value_counts(dropna=False))


if __name__ == "__main__":
    download_german_credit()
