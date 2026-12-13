
from pathlib import Path

import pandas as pd


def load_reweighing_results(path):

    df = pd.read_csv(path)

    df = df.rename(columns={
        "Experiment": "Method"
    })

    technique_mapping = {
        "Standard Logistic Regression": "Baseline",
        "Class Balanced Logistic Regression": "Class Weighting",
        "Gender Reweighing": "Reweighing",
        "Age Reweighing": "Reweighing"
    }

    df["Technique"] = df["Method"].map(technique_mapping)

    if df["Technique"].isna().any():
        unknown_methods = df.loc[
            df["Technique"].isna(), "Method"
        ].unique().tolist()

        raise ValueError(
            f"Unknown reweighing experiment methods: {unknown_methods}"
        )

    return df[
        [
            "Method",
            "Technique",
            "Audited Attribute",
            "Metric",
            "Value",
            "Accuracy",
            "ROC AUC"
        ]
    ]


def load_exponentiated_gradient_results(path):

    df = pd.read_csv(path)

    df = df.rename(columns={
        "Mitigation": "Method"
    })

    df["Technique"] = "Exponentiated Gradient"

    # ROC AUC is unavailable because this runner
    # currently stores binary predictions only.
    if "ROC AUC" not in df.columns:
        df["ROC AUC"] = float("nan")

    return df[
        [
            "Method",
            "Technique",
            "Audited Attribute",
            "Metric",
            "Value",
            "Accuracy",
            "ROC AUC"
        ]
    ]


def load_threshold_optimizer_results(path):

    df = pd.read_csv(path)

    df = df.rename(columns={
        "Mitigation": "Method"
    })

    df["Technique"] = "Threshold Optimizer"

    # ROC AUC is unavailable because this runner
    # currently stores post-processed binary predictions only.
    if "ROC AUC" not in df.columns:
        df["ROC AUC"] = float("nan")

    return df[
        [
            "Method",
            "Technique",
            "Audited Attribute",
            "Metric",
            "Value",
            "Accuracy",
            "ROC AUC"
        ]
    ]


def compare_mitigation():

    fairness_dir = Path("results/fairness")

    print("\nLoading fairness mitigation results...")

    reweighing = load_reweighing_results(
        fairness_dir / "reweighing_comparison.csv"
    )

    exponentiated_gradient = load_exponentiated_gradient_results(
        fairness_dir
        / "exponentiated_gradient"
        / "exponentiated_gradient_results.csv"
    )

    threshold_optimizer = load_threshold_optimizer_results(
        fairness_dir
        / "threshold_optimizer"
        / "threshold_optimizer_results.csv"
    )

    combined = pd.concat(
        [
            reweighing,
            exponentiated_gradient,
            threshold_optimizer
        ],
        ignore_index=True
    )

    combined["Evaluation Method"] = "Single 80:20 Holdout"

    output_dir = fairness_dir / "mitigation_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    combined.to_csv(
        output_dir / "all_mitigation_results.csv",
        index=False
    )

    fairness_summary = combined.pivot_table(
        index=[
            "Method",
            "Technique",
            "Audited Attribute"
        ],
        columns="Metric",
        values="Value"
    ).reset_index()

    performance_summary = (
        combined[
            [
                "Method",
                "Technique",
                "Audited Attribute",
                "Accuracy",
                "ROC AUC"
            ]
        ]
        .drop_duplicates(
            subset=[
                "Method",
                "Technique",
                "Audited Attribute"
            ]
        )
    )

    summary = fairness_summary.merge(
        performance_summary,
        on=[
            "Method",
            "Technique",
            "Audited Attribute"
        ],
        how="left"
    )

    summary["Evaluation Method"] = "Single 80:20 Holdout"

    summary.to_csv(
        output_dir / "mitigation_summary.csv",
        index=False
    )

    print("\n========== COMPLETE MITIGATION COMPARISON ==========")
    print(combined.round(4).to_string(index=False))

    print("\n========== COMPACT MITIGATION SUMMARY ==========")
    print(summary.round(4).to_string(index=False))

    print("\nComparison completed successfully!")

    print("\nSaved files:")
    print(output_dir / "all_mitigation_results.csv")
    print(output_dir / "mitigation_summary.csv")


if __name__ == "__main__":
    compare_mitigation()
