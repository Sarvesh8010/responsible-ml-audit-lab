
import pandas as pd
import pytest

from responsible_audit.robustness import compare_robustness


def test_load_experiment_standardises_stress_level(tmp_path):

    source = tmp_path / "experiment.csv"

    pd.DataFrame({
        "Perturbation Level": ["5%", "10%"],
        "Accuracy": [0.75, 0.70],
    }).to_csv(source, index=False)

    result = compare_robustness.load_experiment(
        source,
        "Numeric Perturbation",
        "Perturbation Level",
    )

    assert "Stress Level" in result.columns
    assert "Perturbation Level" not in result.columns
    assert result["Experiment"].unique().tolist() == [
        "Numeric Perturbation"
    ]


def test_load_subgroups_standardises_accuracy_column(tmp_path):

    source = tmp_path / "subgroups.csv"

    pd.DataFrame({
        "Perturbation Level": ["5%"],
        "Attribute": ["gender"],
        "Group": ["Female"],
        "Sample Count": [10],
        "Baseline Accuracy": [0.80],
        "Perturbed Accuracy": [0.70],
        "Accuracy Change": [-0.10],
    }).to_csv(source, index=False)

    result = compare_robustness.load_subgroups(
        source,
        "Numeric Perturbation",
        "Perturbation Level",
        "Perturbed Accuracy",
    )

    assert "Stress Level" in result.columns
    assert "Stress Accuracy" in result.columns
    assert result.iloc[0]["Stress Accuracy"] == pytest.approx(0.70)
    assert result.iloc[0]["Experiment"] == "Numeric Perturbation"


def create_experiment_files(base_dir):

    experiments = [
        (
            "numeric_perturbation",
            "Perturbation Level",
            ["5%", "10%", "20%"],
            "Perturbed Accuracy",
        ),
        (
            "categorical_perturbation",
            "Perturbation Level",
            ["5%", "10%", "20%"],
            "Perturbed Accuracy",
        ),
        (
            "missing_data",
            "Missingness Level",
            ["5%", "10%", "20%"],
            "Perturbed Accuracy",
        ),
        (
            "distribution_shift",
            "Shift Level",
            [0.25, 0.50, 1.00],
            "Shifted Accuracy",
        ),
    ]

    for folder, level_column, levels, subgroup_accuracy in experiments:

        directory = base_dir / folder
        directory.mkdir(parents=True, exist_ok=True)

        overall = pd.DataFrame({
            level_column: levels,
            "Accuracy": [0.70, 0.65, 0.60],
            "Balanced Accuracy": [0.68, 0.64, 0.59],
            "ROC AUC": [0.78, 0.75, 0.70],
            "Prediction Flip Rate": [0.05, 0.10, 0.15],
            "Mean Absolute Probability Change": [0.02, 0.05, 0.08],
        })

        overall.to_csv(
            directory / (
                "numeric_perturbation_results.csv"
                if folder == "numeric_perturbation"
                else "categorical_perturbation_results.csv"
                if folder == "categorical_perturbation"
                else "missing_data_results.csv"
                if folder == "missing_data"
                else "distribution_shift_results.csv"
            ),
            index=False,
        )

        subgroup = pd.DataFrame({
            level_column: levels,
            "Attribute": ["gender"] * 3,
            "Group": ["Female"] * 3,
            "Sample Count": [10] * 3,
            "Baseline Accuracy": [0.80] * 3,
            subgroup_accuracy: [0.75, 0.70, 0.65],
            "Accuracy Change": [-0.05, -0.10, -0.15],
        })

        subgroup_filename = (
            "numeric_perturbation_subgroups.csv"
            if folder == "numeric_perturbation"
            else "categorical_perturbation_subgroups.csv"
            if folder == "categorical_perturbation"
            else "missing_data_subgroups.csv"
            if folder == "missing_data"
            else "distribution_shift_subgroups.csv"
        )

        subgroup.to_csv(
            directory / subgroup_filename,
            index=False,
        )


def test_robustness_comparison_generates_valid_outputs(
    tmp_path, monkeypatch
):

    base_dir = tmp_path / "results" / "robustness"
    base_dir.mkdir(parents=True)

    create_experiment_files(base_dir)

    monkeypatch.chdir(tmp_path)

    compare_robustness.run_robustness_comparison()

    output_dir = base_dir / "comparison"

    expected_files = [
        "robustness_comparison.csv",
        "robustness_subgroup_comparison.csv",
        "robustness_summary.csv",
        "robustness_roc_auc_comparison.png",
        "robustness_prediction_flip_comparison.png",
    ]

    for filename in expected_files:
        assert (output_dir / filename).exists()

    overall = pd.read_csv(
        output_dir / "robustness_comparison.csv"
    )

    assert len(overall) == 12
    assert overall["Experiment"].nunique() == 4

    # Check degradation against the configured baseline.
    first_row = overall.iloc[0]

    assert first_row["Accuracy Degradation"] == pytest.approx(0.05)
    assert first_row["Balanced Accuracy Degradation"] == pytest.approx(
        0.0842857143
    )
    assert first_row["ROC AUC Degradation"] == pytest.approx(
        0.0258333333
    )

    summary = pd.read_csv(
        output_dir / "robustness_summary.csv"
    )

    assert len(summary) == 4

    assert set(summary["Experiment"]) == {
        "Numeric Perturbation",
        "Categorical Perturbation",
        "Missing Data",
        "Distribution Shift",
    }

    subgroup = pd.read_csv(
        output_dir / "robustness_subgroup_comparison.csv"
    )

    assert len(subgroup) == 12
    assert "Stress Accuracy" in subgroup.columns
    assert subgroup["Experiment"].nunique() == 4


def test_missing_experiment_file_fails_clearly(
    tmp_path, monkeypatch
):

    base_dir = tmp_path / "results" / "robustness"
    base_dir.mkdir(parents=True)

    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError):
        compare_robustness.run_robustness_comparison()
