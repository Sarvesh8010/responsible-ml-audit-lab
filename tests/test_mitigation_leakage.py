
import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from responsible_audit.fairness import cross_validation as cv_module
from responsible_audit.fairness.reweighing import (
    calculate_reweighing_weights as original_reweighing,
)


def test_cross_validation_reweighing_uses_training_fold_only(
    tmp_path, monkeypatch
):
    # Create controlled synthetic data.
    rng = np.random.default_rng(42)

    features = pd.DataFrame({
        "feature_1": rng.normal(size=60),
        "feature_2": rng.normal(size=60),
    })

    targets = pd.Series([0] * 30 + [1] * 30)

    sensitive = pd.DataFrame({
        "gender": np.tile(["Female", "Male"], 30),
        "age_group": np.tile(
            ["Young", "Adult", "Senior"], 20
        ),
    })

    # Replace dataset loading with controlled synthetic data.
    monkeypatch.setattr(
        cv_module,
        "load_data",
        lambda: (features, targets),
    )

    monkeypatch.setattr(
        cv_module,
        "extract_sensitive_features",
        lambda data: sensitive,
    )

    # Use a simple numeric preprocessor for synthetic features.
    monkeypatch.setattr(
        cv_module,
        "create_preprocessor",
        lambda: StandardScaler(),
    )

    # Record every input received by reweighing.
    actual_calls = []

    def tracking_reweighing(groups, labels):
        actual_calls.append((
            np.asarray(groups).copy(),
            np.asarray(labels).copy(),
        ))

        return original_reweighing(groups, labels)

    monkeypatch.setattr(
        cv_module,
        "calculate_reweighing_weights",
        tracking_reweighing,
    )

    # Keep generated CSV files outside the project results folder.
    monkeypatch.chdir(tmp_path)

    cv_module.run_cross_validation()

    # Reconstruct the exact folds used by the implementation.
    splitter = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=42,
    )

    expected_calls = []

    for train_idx, test_idx in splitter.split(features, targets):

        # Gender reweighing receives training-fold data only.
        expected_calls.append((
            sensitive.iloc[train_idx]["gender"].to_numpy(),
            targets.iloc[train_idx].to_numpy(),
        ))

    for train_idx, test_idx in splitter.split(features, targets):

        # Age reweighing receives training-fold data only.
        expected_calls.append((
            sensitive.iloc[train_idx]["age_group"].to_numpy(),
            targets.iloc[train_idx].to_numpy(),
        ))

    # There should be 15 gender and 15 age reweighing calls.
    assert len(actual_calls) == 30
    assert len(actual_calls) == len(expected_calls)

    # Every actual call must match its corresponding training fold.
    for actual, expected in zip(actual_calls, expected_calls):
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])

    # Confirm that cross-validation generated its outputs.
    output_dir = tmp_path / "results" / "fairness" / "cross_validation"

    assert (output_dir / "cross_validation_fold_results.csv").exists()
    assert (output_dir / "cross_validation_summary.csv").exists()
