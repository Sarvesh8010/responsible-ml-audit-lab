
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def load_experiment(path, experiment_name, level_column):
    """Load an experiment and standardise its result columns."""

    df = pd.read_csv(path)

    df = df.rename(columns={
        level_column: "Stress Level",
    })

    df["Experiment"] = experiment_name

    return df


def load_subgroups(path, experiment_name, level_column, accuracy_column):
    """Load and standardise demographic subgroup results."""

    df = pd.read_csv(path)

    df = df.rename(columns={
        level_column: "Stress Level",
        accuracy_column: "Stress Accuracy",
    })

    df["Experiment"] = experiment_name

    return df[
        [
            "Experiment",
            "Stress Level",
            "Attribute",
            "Group",
            "Sample Count",
            "Baseline Accuracy",
            "Stress Accuracy",
            "Accuracy Change",
        ]
    ]


def run_robustness_comparison():

    print("\n========== ROBUSTNESS COMPARISON ==========")

    base_dir = Path("results/robustness")

    output_dir = base_dir / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load overall experiment results.
    experiment_results = [
        load_experiment(
            base_dir / "numeric_perturbation/numeric_perturbation_results.csv",
            "Numeric Perturbation",
            "Perturbation Level",
        ),

        load_experiment(
            base_dir / "categorical_perturbation/categorical_perturbation_results.csv",
            "Categorical Perturbation",
            "Perturbation Level",
        ),

        load_experiment(
            base_dir / "missing_data/missing_data_results.csv",
            "Missing Data",
            "Missingness Level",
        ),

        load_experiment(
            base_dir / "distribution_shift/distribution_shift_results.csv",
            "Distribution Shift",
            "Shift Level",
        ),
    ]

    overall = pd.concat(
        experiment_results,
        ignore_index=True,
    )

    # Save consolidated experiment results.
    overall.to_csv(
        output_dir / "robustness_comparison.csv",
        index=False,
    )

    # Calculate changes relative to the common baseline.
    baseline_accuracy = 0.75
    baseline_balanced_accuracy = 0.7642857143
    baseline_roc_auc = 0.8058333333

    overall["Accuracy Degradation"] = (
        baseline_accuracy - overall["Accuracy"]
    )

    overall["Balanced Accuracy Degradation"] = (
        baseline_balanced_accuracy
        - overall["Balanced Accuracy"]
    )

    overall["ROC AUC Degradation"] = (
        baseline_roc_auc - overall["ROC AUC"]
    )

    overall.to_csv(
        output_dir / "robustness_comparison.csv",
        index=False,
    )

    # Load demographic subgroup results.
    subgroup_results = [
        load_subgroups(
            base_dir / "numeric_perturbation/numeric_perturbation_subgroups.csv",
            "Numeric Perturbation",
            "Perturbation Level",
            "Perturbed Accuracy",
        ),

        load_subgroups(
            base_dir / "categorical_perturbation/categorical_perturbation_subgroups.csv",
            "Categorical Perturbation",
            "Perturbation Level",
            "Perturbed Accuracy",
        ),

        load_subgroups(
            base_dir / "missing_data/missing_data_subgroups.csv",
            "Missing Data",
            "Missingness Level",
            "Perturbed Accuracy",
        ),

        load_subgroups(
            base_dir / "distribution_shift/distribution_shift_subgroups.csv",
            "Distribution Shift",
            "Shift Level",
            "Shifted Accuracy",
        ),
    ]

    subgroup_comparison = pd.concat(
        subgroup_results,
        ignore_index=True,
    )

    subgroup_comparison.to_csv(
        output_dir / "robustness_subgroup_comparison.csv",
        index=False,
    )

    # Calculate average performance degradation by experiment.
    experiment_summary = (
        overall.groupby("Experiment")
        .agg(
            Mean_Accuracy=("Accuracy", "mean"),
            Mean_Balanced_Accuracy=("Balanced Accuracy", "mean"),
            Mean_ROC_AUC=("ROC AUC", "mean"),
            Mean_Prediction_Flip_Rate=("Prediction Flip Rate", "mean"),
            Mean_Probability_Change=(
                "Mean Absolute Probability Change",
                "mean",
            ),
            Maximum_ROC_AUC_Degradation=(
                "ROC AUC Degradation",
                "max",
            ),
            Maximum_Accuracy_Degradation=(
                "Accuracy Degradation",
                "max",
            ),
        )
        .reset_index()
    )

    experiment_summary.to_csv(
        output_dir / "robustness_summary.csv",
        index=False,
    )

    # Display overall results.
    print("\nOverall experiment comparison:")

    print(
        overall[
            [
                "Experiment",
                "Stress Level",
                "Accuracy",
                "Balanced Accuracy",
                "ROC AUC",
                "Prediction Flip Rate",
            ]
        ].to_string(index=False)
    )

    print("\nExperiment summary:")

    print(
        experiment_summary.to_string(index=False)
    )

    # Plot ROC AUC for each experiment.
    plt.figure(figsize=(11, 7))

    for experiment in overall["Experiment"].unique():

        experiment_data = overall[
            overall["Experiment"] == experiment
        ]

        plt.plot(
            experiment_data["Stress Level"],
            experiment_data["ROC AUC"],
            marker="o",
            label=experiment,
        )

    plt.axhline(
        baseline_roc_auc,
        linestyle="--",
        label="Baseline ROC AUC",
    )

    plt.title("ROC AUC Across Robustness Experiments")
    plt.xlabel("Stress Level")
    plt.ylabel("ROC AUC")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "robustness_roc_auc_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Plot prediction flip rates.
    plt.figure(figsize=(11, 7))

    for experiment in overall["Experiment"].unique():

        experiment_data = overall[
            overall["Experiment"] == experiment
        ]

        plt.plot(
            experiment_data["Stress Level"],
            experiment_data["Prediction Flip Rate"],
            marker="o",
            label=experiment,
        )

    plt.title("Prediction Flip Rates Across Robustness Experiments")
    plt.xlabel("Stress Level")
    plt.ylabel("Prediction Flip Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "robustness_prediction_flip_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\n========== COMPARISON COMPLETED ==========")

    print("\nSaved files:")
    print("- robustness_comparison.csv")
    print("- robustness_subgroup_comparison.csv")
    print("- robustness_summary.csv")
    print("- robustness_roc_auc_comparison.png")
    print("- robustness_prediction_flip_comparison.png")


if __name__ == "__main__":
    run_robustness_comparison()
