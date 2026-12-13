import numpy as np
import pandas as pd

from sklearn.utils.class_weight import compute_sample_weight


def _validate_inputs(sensitive_features, targets):
    """Validate inputs before calculating sample weights."""

    sensitive_features = np.asarray(sensitive_features)
    targets = np.asarray(targets)

    if sensitive_features.ndim != 1 or targets.ndim != 1:
        raise ValueError(
            "Sensitive features and targets must be one-dimensional."
        )

    if len(sensitive_features) == 0 or len(targets) == 0:
        raise ValueError(
            "Sensitive features and targets cannot be empty."
        )

    if len(sensitive_features) != len(targets):
        raise ValueError(
            "Sensitive features and targets must have equal lengths."
        )

    if pd.isna(sensitive_features).any():
        raise ValueError(
            "Sensitive features cannot contain missing values."
        )

    if pd.isna(targets).any():
        raise ValueError(
            "Targets cannot contain missing values."
        )

    if not np.isin(targets, [0, 1]).all():
        raise ValueError(
            "Targets must contain only 0 and 1."
        )

    return sensitive_features, targets


def _validate_weights(weights, weight_name):
    """Ensure calculated sample weights are numerically valid."""

    weights = np.asarray(weights, dtype=float)

    if not np.isfinite(weights).all():
        raise ValueError(
            f"{weight_name} must contain only finite values."
        )

    if (weights <= 0).any():
        raise ValueError(
            f"{weight_name} must contain only positive values."
        )

    if not np.isfinite(weights.mean()) or weights.mean() <= 0:
        raise ValueError(
            f"{weight_name} must have a finite positive mean."
        )

    return weights


def calculate_reweighing_weights(sensitive_features, targets):
    """
    Calculate reweighing weights.

    Weight(A,Y) = P(A) * P(Y) / P(A,Y)

    A = demographic group
    Y = actual target
    """

    sensitive_features, targets = _validate_inputs(
        sensitive_features,
        targets
    )

    data = pd.DataFrame({
        "group": sensitive_features,
        "target": targets
    })

    total = len(data)

    group_probability = data["group"].value_counts() / total
    target_probability = data["target"].value_counts() / total

    joint_probability = (
        data.groupby(["group", "target"], observed=True)
        .size() / total
    )

    weights = []

    for group, target in zip(sensitive_features, targets):
        joint = joint_probability.loc[(group, target)]

        weight = (
            group_probability.loc[group]
            * target_probability.loc[target]
            / joint
        )

        weights.append(weight)

    weights = np.asarray(weights, dtype=float)

    weights = _validate_weights(
        weights,
        "Reweighing weights"
    )

    weights = weights / weights.mean()

    return _validate_weights(
        weights,
        "Normalized reweighing weights"
    )


def calculate_combined_weights(sensitive_features, targets):
    """
    Combine reweighing weights with balanced class weights.

    This combines protected-group reweighing and target-class
    balancing as a separate experimental strategy.
    """

    sensitive_features, targets = _validate_inputs(
        sensitive_features,
        targets
    )

    fairness_weights = calculate_reweighing_weights(
        sensitive_features,
        targets
    )

    class_weights = compute_sample_weight(
        class_weight="balanced",
        y=targets
    )

    combined_weights = fairness_weights * class_weights

    combined_weights = _validate_weights(
        combined_weights,
        "Combined weights"
    )

    combined_weights = (
        combined_weights / combined_weights.mean()
    )

    return _validate_weights(
        combined_weights,
        "Normalized combined weights"
    )