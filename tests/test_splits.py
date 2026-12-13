
import numpy as np
import pandas as pd
import pytest

from sklearn.model_selection import train_test_split

from responsible_audit.preprocessing.preprocessor import (
    load_data,
    extract_sensitive_features,
    prepare_data,
    NUMERICAL_FEATURES,
)


def test_train_test_split_sizes():

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor,
    ) = prepare_data(test_size=0.2, random_state=42)

    assert X_train.shape[0] == 800
    assert X_test.shape[0] == 200

    assert len(y_train) == 800
    assert len(y_test) == 200

    assert len(sensitive_train) == 800
    assert len(sensitive_test) == 200


def test_train_test_split_is_stratified():

    _, _, y_train, y_test, _, _, _ = prepare_data(
        test_size=0.2,
        random_state=42,
    )

    full_features, full_targets = load_data()

    full_distribution = full_targets.value_counts(normalize=True).sort_index()
    train_distribution = y_train.value_counts(normalize=True).sort_index()
    test_distribution = y_test.value_counts(normalize=True).sort_index()

    for label in [0, 1]:
        assert train_distribution[label] == pytest.approx(
            full_distribution[label], abs=0.02
        )

        assert test_distribution[label] == pytest.approx(
            full_distribution[label], abs=0.03
        )


def test_preprocessing_is_reproducible():

    first = prepare_data(test_size=0.2, random_state=42)
    second = prepare_data(test_size=0.2, random_state=42)

    np.testing.assert_allclose(first[0], second[0])
    np.testing.assert_allclose(first[1], second[1])

    pd.testing.assert_series_equal(first[2], second[2])
    pd.testing.assert_series_equal(first[3], second[3])

    pd.testing.assert_frame_equal(first[4], second[4])
    pd.testing.assert_frame_equal(first[5], second[5])


def test_scaler_is_fitted_only_on_training_data():

    features, targets = load_data()
    sensitive = extract_sensitive_features(features)

    X_train, X_test, y_train, y_test, _, _ = train_test_split(
        features,
        targets,
        sensitive,
        test_size=0.2,
        random_state=42,
        stratify=targets,
    )

    result = prepare_data(test_size=0.2, random_state=42)

    fitted_preprocessor = result[6]

    numerical_scaler = (
        fitted_preprocessor.named_transformers_["numerical"]
    )

    expected_training_means = X_train[
        NUMERICAL_FEATURES
    ].mean().to_numpy()

    np.testing.assert_allclose(
        numerical_scaler.mean_,
        expected_training_means,
        rtol=1e-10,
        atol=1e-10,
    )


def test_preprocessor_handles_test_data_with_consistent_features():

    result = prepare_data(test_size=0.2, random_state=42)

    X_train_processed = result[0]
    X_test_processed = result[1]

    assert X_train_processed.shape[1] == X_test_processed.shape[1]
    assert np.isfinite(X_train_processed).all()
    assert np.isfinite(X_test_processed).all()
