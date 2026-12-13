import numpy as np
import pytest

from responsible_audit.fairness.reweighing import (
    calculate_reweighing_weights,
    calculate_combined_weights,
)


def test_reweighing_weights_match_expected_formula():

    groups = np.array(["A", "A", "A", "B", "B", "B"])
    targets = np.array([0, 0, 1, 0, 1, 1])

    weights = calculate_reweighing_weights(groups, targets)

    expected = np.array([
        0.75, 0.75, 1.50, 1.50, 0.75, 0.75
    ])

    expected = expected / expected.mean()

    np.testing.assert_allclose(weights, expected)


def test_reweighing_weights_have_mean_one():

    groups = np.array(["A", "A", "B", "B", "A", "B"])
    targets = np.array([0, 1, 0, 1, 1, 0])

    weights = calculate_reweighing_weights(groups, targets)

    assert np.mean(weights) == pytest.approx(1.0)


def test_reweighing_weights_are_finite_and_positive():

    groups = np.array(["A", "A", "B", "B", "A", "B"])
    targets = np.array([0, 1, 0, 1, 1, 0])

    weights = calculate_reweighing_weights(groups, targets)

    assert np.isfinite(weights).all()
    assert (weights > 0).all()


def test_combined_weights_have_mean_one():

    groups = np.array(["A", "A", "B", "B", "A", "B"])
    targets = np.array([0, 1, 0, 1, 1, 0])

    weights = calculate_combined_weights(groups, targets)

    assert np.mean(weights) == pytest.approx(1.0)


def test_combined_weights_are_finite_and_positive():

    groups = np.array(["A", "A", "B", "B", "A", "B"])
    targets = np.array([0, 1, 0, 1, 1, 0])

    weights = calculate_combined_weights(groups, targets)

    assert np.isfinite(weights).all()
    assert (weights > 0).all()


def test_empty_inputs_are_rejected():

    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_reweighing_weights([], [])


def test_mismatched_lengths_are_rejected():

    with pytest.raises(ValueError, match="equal lengths"):
        calculate_reweighing_weights(
            ["A", "B", "A"],
            [0, 1]
        )


def test_missing_sensitive_values_are_rejected():

    with pytest.raises(ValueError, match="missing values"):
        calculate_reweighing_weights(
            ["A", None, "B"],
            [0, 1, 0]
        )


def test_missing_targets_are_rejected():

    with pytest.raises(ValueError, match="missing values"):
        calculate_reweighing_weights(
            ["A", "B", "A"],
            [0, np.nan, 1]
        )


def test_invalid_target_encoding_is_rejected():

    with pytest.raises(ValueError, match="only 0 and 1"):
        calculate_reweighing_weights(
            ["A", "B", "A"],
            [0, 1, 2]
        )


def test_two_dimensional_inputs_are_rejected():

    with pytest.raises(ValueError, match="one-dimensional"):
        calculate_reweighing_weights(
            [["A"], ["B"]],
            [0, 1]
        )