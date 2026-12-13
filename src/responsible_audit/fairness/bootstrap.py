
from __future__ import annotations

import numpy as np
import pandas as pd

from responsible_audit.fairness.fairness_metrics import (
    calculate_group_metrics,
    calculate_fairness_differences,
)


FAIRNESS_METRICS = [
    "Demographic Parity Difference",
    "Disparate Impact Ratio",
    "Equal Opportunity Difference",
    "Equalized Odds Difference",
]


def bootstrap_fairness_intervals(
    y_true,
    y_pred,
    sensitive_features,
    attribute_name: str,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    random_state: int = 42,
    minimum_valid_fraction: float = 0.80,
) -> pd.DataFrame:
    """
    Estimate percentile bootstrap confidence intervals for fairness metrics.

    Each bootstrap sample resamples complete records, keeping the actual
    target, prediction, and sensitive-group membership paired.

    Invalid metric estimates are retained as NaN and counted. A confidence
    interval is reported only when the configured minimum fraction of
    replicates produces a valid estimate.

    Target encoding:
        0 = Good credit (favourable outcome)
        1 = Bad credit
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sensitive_features = np.asarray(sensitive_features)

    if not (
        y_true.ndim == 1
        and y_pred.ndim == 1
        and sensitive_features.ndim == 1
    ):
        raise ValueError("All inputs must be one-dimensional.")

    if not (
        len(y_true) == len(y_pred) == len(sensitive_features)
    ):
        raise ValueError("All inputs must have the same length.")

    if len(y_true) == 0:
        raise ValueError("Inputs cannot be empty.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("y_pred must contain only 0 and 1.")

    if pd.isna(sensitive_features).any():
        raise ValueError("Sensitive features cannot contain missing values.")

    if not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer.")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    if not 0 < minimum_valid_fraction <= 1:
        raise ValueError("minimum_valid_fraction must be in (0, 1].")

    point_metrics = calculate_fairness_differences(
        calculate_group_metrics(
            y_true,
            y_pred,
            sensitive_features,
        )
    )

    rng = np.random.default_rng(random_state)

    bootstrap_values = {
        metric: []
        for metric in FAIRNESS_METRICS
    }

    sample_size = len(y_true)

    for _ in range(n_bootstrap):

        indices = rng.integers(
            low=0,
            high=sample_size,
            size=sample_size,
        )

        sampled_group_metrics = calculate_group_metrics(
            y_true[indices],
            y_pred[indices],
            sensitive_features[indices],
        )

        sampled_differences = calculate_fairness_differences(
            sampled_group_metrics
        )

        for metric in FAIRNESS_METRICS:
            bootstrap_values[metric].append(
                sampled_differences[metric]
            )

    alpha = 1.0 - confidence_level
    results = []

    for metric in FAIRNESS_METRICS:

        values = np.asarray(
            bootstrap_values[metric],
            dtype=float,
        )

        valid_values = values[np.isfinite(values)]

        valid_count = len(valid_values)
        valid_fraction = valid_count / n_bootstrap

        if (
            valid_count > 0
            and valid_fraction >= minimum_valid_fraction
        ):
            lower_bound = float(
                np.quantile(valid_values, alpha / 2)
            )
            upper_bound = float(
                np.quantile(valid_values, 1 - alpha / 2)
            )
        else:
            lower_bound = np.nan
            upper_bound = np.nan

        results.append({
            "Attribute": attribute_name,
            "Metric": metric,
            "Point Estimate": point_metrics[metric],
            "Confidence Level": confidence_level,
            "Lower CI": lower_bound,
            "Upper CI": upper_bound,
            "Bootstrap Replicates": n_bootstrap,
            "Valid Replicates": valid_count,
            "Invalid Replicates": n_bootstrap - valid_count,
            "Valid Fraction": valid_fraction,
            "Minimum Valid Fraction": minimum_valid_fraction,
            "Random State": random_state,
        })

    return pd.DataFrame(results)
