
import numpy as np
import pandas as pd
import pytest

from responsible_audit.fairness.bootstrap import (
    bootstrap_fairness_intervals,
    FAIRNESS_METRICS,
)


def sample_data():
    y_true = np.array([
        0, 0, 1, 1,
        0, 0, 1, 1,
    ])

    y_pred = np.array([
        0, 1, 0, 1,
        0, 0, 1, 0,
    ])

    groups = np.array([
        "A", "A", "A", "A",
        "B", "B", "B", "B",
    ])

    return y_true, y_pred, groups


def test_bootstrap_returns_all_four_fairness_metrics():

    y_true, y_pred, groups = sample_data()

    result = bootstrap_fairness_intervals(
        y_true,
        y_pred,
        groups,
        attribute_name="gender",
        n_bootstrap=200,
    )

    assert len(result) == 4
    assert set(result["Metric"]) == set(FAIRNESS_METRICS)
    assert result["Attribute"].eq("gender").all()
    assert result["Bootstrap Replicates"].eq(200).all()


def test_bootstrap_point_estimates_match_original_metrics():

    from responsible_audit.fairness.fairness_metrics import (
        calculate_group_metrics,
        calculate_fairness_differences,
    )

    y_true, y_pred, groups = sample_data()

    expected = calculate_fairness_differences(
        calculate_group_metrics(y_true, y_pred, groups)
    )

    result = bootstrap_fairness_intervals(
        y_true,
        y_pred,
        groups,
        attribute_name="gender",
        n_bootstrap=200,
    )

    for _, row in result.iterrows():
        assert row["Point Estimate"] == pytest.approx(
            expected[row["Metric"]]
        )


def test_bootstrap_is_reproducible():

    y_true, y_pred, groups = sample_data()

    first = bootstrap_fairness_intervals(
        y_true,
        y_pred,
        groups,
        attribute_name="gender",
        n_bootstrap=200,
        random_state=42,
    )

    second = bootstrap_fairness_intervals(
        y_true,
        y_pred,
        groups,
        attribute_name="gender",
        n_bootstrap=200,
        random_state=42,
    )

    pd.testing.assert_frame_equal(first, second)


def test_bootstrap_reports_invalid_replicates_for_rare_group():

    y_true = np.array([0, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B"])

    result = bootstrap_fairness_intervals(
        y_true,
        y_pred,
        groups,
        attribute_name="rare_group",
        n_bootstrap=500,
        random_state=42,
        minimum_valid_fraction=1.0,
    )

    demographic_parity = result[
        result["Metric"] == "Demographic Parity Difference"
    ].iloc[0]

    assert demographic_parity["Invalid Replicates"] > 0
    assert demographic_parity["Valid Fraction"] < 1.0
    assert np.isnan(demographic_parity["Lower CI"])
    assert np.isnan(demographic_parity["Upper CI"])


def test_bootstrap_rejects_invalid_parameters():

    y_true, y_pred, groups = sample_data()

    with pytest.raises(ValueError, match="positive integer"):
        bootstrap_fairness_intervals(
            y_true, y_pred, groups,
            "gender", n_bootstrap=0,
        )

    with pytest.raises(ValueError, match="confidence_level"):
        bootstrap_fairness_intervals(
            y_true, y_pred, groups,
            "gender", confidence_level=1.0,
        )

    with pytest.raises(ValueError, match="minimum_valid_fraction"):
        bootstrap_fairness_intervals(
            y_true, y_pred, groups,
            "gender", minimum_valid_fraction=0,
        )
