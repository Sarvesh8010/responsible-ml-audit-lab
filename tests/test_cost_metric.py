
import pytest

from responsible_audit.models.train_models import (
    calculate_expected_cost,
)


def test_cost_calculation_correctly_applies_cost_matrix():

    y_true = [1, 0, 1, 0, 1, 0]
    y_pred = [0, 1, 1, 0, 0, 0]

    result = calculate_expected_cost(y_true, y_pred)

    # Total cost = 5 + 1 + 0 + 0 + 5 + 0 = 11
    # Average cost = 11 / 6

    assert result == pytest.approx(11 / 6)


def test_perfect_predictions_have_zero_cost():

    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 0, 1]

    assert calculate_expected_cost(
        y_true, y_pred
    ) == 0.0


def test_bad_credit_predicted_as_good_has_cost_five():

    y_true = [1]
    y_pred = [0]

    assert calculate_expected_cost(
        y_true, y_pred
    ) == 5.0


def test_good_credit_predicted_as_bad_has_cost_one():

    y_true = [0]
    y_pred = [1]

    assert calculate_expected_cost(
        y_true, y_pred
    ) == 1.0


def test_mismatched_input_lengths_raise_error():

    with pytest.raises(ValueError):
        calculate_expected_cost(
            [0, 1], [0]
        )


def test_empty_inputs_raise_error():

    with pytest.raises(ValueError):
        calculate_expected_cost([], [])


def test_invalid_target_values_raise_error():

    with pytest.raises(ValueError):
        calculate_expected_cost(
            [0, 2], [0, 1]
        )


def test_invalid_prediction_values_raise_error():

    with pytest.raises(ValueError):
        calculate_expected_cost(
            [0, 1], [0, 2]
        )
