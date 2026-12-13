
import hashlib
import json

import pandas as pd
import pytest

from responsible_audit.reporting import export


def test_read_source_returns_dataframe(tmp_path, monkeypatch):

    source = tmp_path / "sample.csv"
    pd.DataFrame({"Model": ["LR"], "Accuracy": [0.8]}).to_csv(
        source, index=False
    )

    monkeypatch.setattr(export, "RESULTS_DIR", tmp_path)

    result = export.read_source("sample", "sample.csv")

    assert isinstance(result, pd.DataFrame)
    assert result.loc[0, "Model"] == "LR"


def test_missing_source_raises_error(tmp_path, monkeypatch):

    monkeypatch.setattr(export, "RESULTS_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="Required reporting source"):
        export.read_source("missing", "missing.csv")


def test_dp_utility_summary_calculates_mean_and_std():

    data = pd.DataFrame({
        "Model": [
            "Standard Logistic Regression",
            "Differentially Private Logistic Regression",
            "Differentially Private Logistic Regression",
            "Differentially Private Logistic Regression",
        ],
        "Epsilon": [None, 0.5, 0.5, 1.0],
        "Seed": [11, 11, 22, 11],
        "Accuracy": [0.78, 0.60, 0.70, 0.80],
        "Balanced Accuracy": [0.71, 0.55, 0.65, 0.75],
        "Precision_Bad": [0.66, 0.50, 0.60, 0.70],
        "Recall_Bad": [0.53, 0.40, 0.50, 0.60],
        "F1_Bad": [0.59, 0.44, 0.55, 0.65],
        "ROC_AUC_Bad": [0.80, 0.55, 0.65, 0.75],
        "Brier_Score_Bad": [0.15, 0.40, 0.30, 0.20],
        "Expected_Credit_Cost": [0.78, 1.20, 1.00, 0.80],
    })

    summary, baseline = export.calculate_dp_utility(data)

    epsilon_05 = summary[summary["Epsilon"] == 0.5].iloc[0]

    assert len(summary) == 2
    assert epsilon_05["Accuracy_mean"] == pytest.approx(0.65)
    assert epsilon_05["Accuracy_std"] == pytest.approx(
        0.0707106781
    )

    assert len(baseline) == 1
    assert baseline.iloc[0]["Accuracy"] == pytest.approx(0.78)


def test_dp_utility_missing_columns_raise_error():

    data = pd.DataFrame({
        "Model": ["Differentially Private Logistic Regression"],
        "Epsilon": [0.5],
    })

    with pytest.raises(ValueError, match="missing columns"):
        export.calculate_dp_utility(data)


def test_dp_fairness_summary_groups_by_epsilon_and_attribute():

    data = pd.DataFrame({
        "Model": [
            "Differentially Private Logistic Regression"
        ] * 4,
        "Epsilon": [0.5, 0.5, 0.5, 0.5],
        "Seed": [11, 22, 11, 22],
        "Sensitive_Attribute": [
            "gender", "gender", "age_group", "age_group"
        ],
        "Demographic_Parity_Gap": [0.10, 0.20, 0.30, 0.40],
        "Disparate_Impact_Ratio": [0.90, 0.80, 0.70, 0.60],
        "Equal_Opportunity_Gap_Good": [0.05, 0.15, 0.25, 0.35],
        "FPR_Gap_Bad": [0.10, 0.20, 0.30, 0.40],
    })

    summary = export.calculate_dp_fairness(data)

    assert len(summary) == 2

    gender = summary[
        summary["Sensitive_Attribute"] == "gender"
    ].iloc[0]

    assert gender["Demographic_Parity_Gap_mean"] == pytest.approx(0.15)
    assert gender["Demographic_Parity_Gap_std"] == pytest.approx(
        0.0707106781
    )


def test_dp_fairness_missing_columns_raise_error():

    data = pd.DataFrame({
        "Model": ["Differentially Private Logistic Regression"],
        "Epsilon": [0.5],
    })

    with pytest.raises(ValueError, match="missing columns"):
        export.calculate_dp_fairness(data)


def test_manifest_records_correct_source_hash(tmp_path, monkeypatch):

    source = tmp_path / "baseline.csv"

    pd.DataFrame({
        "Model": ["Logistic Regression"],
        "Accuracy": [0.75],
    }).to_csv(source, index=False)

    monkeypatch.setattr(export, "RESULTS_DIR", tmp_path)

    manifest = export.build_manifest({
        "baseline": "baseline.csv"
    })

    expected_hash = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    assert manifest["source_count"] == 1
    assert manifest["sources"][0]["sha256"] == expected_hash
    assert manifest["sources"][0]["rows"] == 1
    assert manifest["sources"][0]["name"] == "baseline"


def test_manifest_rejects_missing_source(tmp_path, monkeypatch):

    monkeypatch.setattr(export, "RESULTS_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="Required reporting source"):
        export.build_manifest({
            "missing": "missing.csv"
        })


def sample_bootstrap_results():
    return pd.DataFrame({
        "Model": ["Logistic Regression"],
        "Attribute": ["gender"],
        "Metric": ["Demographic Parity Difference"],
        "Point Estimate": [0.10],
        "Confidence Level": [0.95],
        "Lower CI": [0.02],
        "Upper CI": [0.20],
        "Bootstrap Replicates": [2000],
        "Valid Replicates": [2000],
        "Invalid Replicates": [0],
        "Valid Fraction": [1.0],
    })


def test_bootstrap_results_validation_accepts_valid_data():

    data = sample_bootstrap_results()

    export.validate_bootstrap_results(data)


def test_bootstrap_results_validation_rejects_duplicate_rows():

    data = sample_bootstrap_results()
    data = pd.concat([data, data], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate"):
        export.validate_bootstrap_results(data)


def test_bootstrap_results_validation_rejects_missing_bounds():

    data = sample_bootstrap_results()
    data.loc[0, "Lower CI"] = float("nan")

    with pytest.raises(ValueError, match="missing"):
        export.validate_bootstrap_results(data)


def test_bootstrap_results_validation_rejects_inconsistent_counts():

    data = sample_bootstrap_results()
    data.loc[0, "Valid Replicates"] = 1900

    with pytest.raises(ValueError, match="inconsistent"):
        export.validate_bootstrap_results(data)
