
import numpy as np
import pandas as pd
import pytest

from responsible_audit.fairness.fairness_metrics import (
    calculate_group_metrics,
    calculate_fairness_differences,
)


def test_group_metrics_calculate_correctly():

    y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1, 0, 0, 1, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

    result = calculate_group_metrics(
        y_true, y_pred, groups
    )

    group_a = result[result["Group"] == "A"].iloc[0]
    group_b = result[result["Group"] == "B"].iloc[0]

    assert group_a["Count"] == 4
    assert group_a["Selection Rate"] == pytest.approx(0.5)
    assert group_a["TPR"] == pytest.approx(0.5)
    assert group_a["FPR"] == pytest.approx(0.5)

    assert group_b["Count"] == 4
    assert group_b["Selection Rate"] == pytest.approx(0.75)
    assert group_b["TPR"] == pytest.approx(1.0)
    assert group_b["FPR"] == pytest.approx(0.5)


def test_fairness_differences_calculate_correctly():

    group_metrics = pd.DataFrame({
        "Selection Rate": [0.5, 0.75],
        "TPR": [0.5, 1.0],
        "FPR": [0.5, 0.25]
    })

    result = calculate_fairness_differences(group_metrics)

    assert result["Demographic Parity Difference"] == pytest.approx(0.25)
    assert result["Disparate Impact Ratio"] == pytest.approx(2 / 3)
    assert result["Equal Opportunity Difference"] == pytest.approx(0.5)
    assert result["Equalized Odds Difference"] == pytest.approx(0.5)


def test_missing_group_class_produces_nan():

    y_true = np.array([0, 0, 1, 1, 0, 0])
    y_pred = np.array([0, 1, 0, 1, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B"])

    result = calculate_group_metrics(
        y_true, y_pred, groups
    )

    group_b = result[result["Group"] == "B"].iloc[0]

    assert np.isnan(group_b["FPR"])

    differences = calculate_fairness_differences(result)

    assert np.isnan(
        differences["Equalized Odds Difference"]
    )


def test_single_group_has_no_between_group_disparity():

    group_metrics = pd.DataFrame({
        "Selection Rate": [0.5],
        "TPR": [0.8],
        "FPR": [0.2]
    })

    result = calculate_fairness_differences(group_metrics)

    assert np.isnan(result["Demographic Parity Difference"])
    assert np.isnan(result["Disparate Impact Ratio"])
    assert np.isnan(result["Equal Opportunity Difference"])
    assert np.isnan(result["Equalized Odds Difference"])


def test_input_length_mismatch_raises_error():

    with pytest.raises(ValueError):
        calculate_group_metrics(
            [0, 1],
            [0],
            ["A", "B"]
        )


def test_invalid_target_encoding_raises_error():

    with pytest.raises(ValueError):
        calculate_group_metrics(
            [0, 2],
            [0, 1],
            ["A", "B"]
        )


def test_empty_inputs_raise_error():

    with pytest.raises(ValueError):
        calculate_group_metrics([], [], [])


def test_missing_sensitive_values_raise_error():

    y_true = np.array([0, 1, 0])
    y_pred = np.array([0, 1, 0])
    groups = np.array(["A", np.nan, "B"], dtype=object)

    with pytest.raises(
        ValueError,
        match="Sensitive features cannot contain missing values"
    ):
        calculate_group_metrics(
            y_true,
            y_pred,
            groups
        )


def test_equalized_odds_is_nan_when_one_rate_difference_is_undefined():

    group_metrics = pd.DataFrame({
        "Selection Rate": [0.5, 0.7],
        "TPR": [0.5, 1.0],
        "FPR": [np.nan, np.nan]
    })

    result = calculate_fairness_differences(group_metrics)

    assert result["Equal Opportunity Difference"] == pytest.approx(0.5)

    assert np.isnan(
        result["Equalized Odds Difference"]
    )
