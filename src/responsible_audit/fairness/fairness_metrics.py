
import numpy as np
import pandas as pd


def calculate_group_metrics(y_true, y_pred, sensitive_features):
    """
    Calculate fairness metrics for each demographic group.

    Target encoding:
        0 = Good credit (favourable outcome)
        1 = Bad credit

    Predicting 0 represents the favourable outcome.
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

    if pd.isna(sensitive_features).any():
        raise ValueError(
            "Sensitive features cannot contain missing values."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("y_pred must contain only 0 and 1.")

    results = []

    for group in np.unique(sensitive_features):
        mask = sensitive_features == group

        group_true = y_true[mask]
        group_pred = y_pred[mask]

        actual_good = group_true == 0
        actual_bad = group_true == 1

        selection_rate = np.mean(group_pred == 0)

        tpr = (
            np.mean(group_pred[actual_good] == 0)
            if np.any(actual_good)
            else np.nan
        )

        fpr = (
            np.mean(group_pred[actual_bad] == 0)
            if np.any(actual_bad)
            else np.nan
        )

        results.append({
            "Group": group,
            "Count": int(np.sum(mask)),
            "Actual Good Count": int(np.sum(actual_good)),
            "Actual Bad Count": int(np.sum(actual_bad)),
            "Selection Rate": selection_rate,
            "TPR": tpr,
            "FPR": fpr
        })

    return pd.DataFrame(results)


def _valid_group_range(values):
    """Calculate a range using at least two valid group rates."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan

    return float(np.max(values) - np.min(values))


def calculate_fairness_differences(group_metrics):
    """Calculate between-group fairness differences."""

    required_columns = [
        "Selection Rate",
        "TPR",
        "FPR"
    ]

    missing = [
        column for column in required_columns
        if column not in group_metrics.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    selection_rates = group_metrics["Selection Rate"].to_numpy(
        dtype=float
    )

    tpr_values = group_metrics["TPR"].to_numpy(dtype=float)
    fpr_values = group_metrics["FPR"].to_numpy(dtype=float)

    demographic_parity_difference = _valid_group_range(
        selection_rates
    )

    valid_selection_rates = selection_rates[
        np.isfinite(selection_rates)
    ]

    disparate_impact = (
        float(
            np.min(valid_selection_rates)
            / np.max(valid_selection_rates)
        )
        if len(valid_selection_rates) >= 2
        and np.max(valid_selection_rates) > 0
        else np.nan
    )

    equal_opportunity_difference = _valid_group_range(
        tpr_values
    )

    tpr_difference = _valid_group_range(tpr_values)
    fpr_difference = _valid_group_range(fpr_values)

    equalized_odds_difference = (
        max(tpr_difference, fpr_difference)
        if np.isfinite(tpr_difference)
        and np.isfinite(fpr_difference)
        else np.nan
    )

    return {
        "Demographic Parity Difference":
            demographic_parity_difference,
        "Disparate Impact Ratio":
            disparate_impact,
        "Equal Opportunity Difference":
            equal_opportunity_difference,
        "Equalized Odds Difference":
            equalized_odds_difference
    }


def audit_attribute(
    y_true,
    y_pred,
    sensitive_features,
    attribute_name
):
    """Run and display a fairness audit for one attribute."""

    print(
        f"\n========== {attribute_name.upper()} FAIRNESS AUDIT =========="
    )

    group_metrics = calculate_group_metrics(
        y_true,
        y_pred,
        sensitive_features
    )

    differences = calculate_fairness_differences(
        group_metrics
    )

    print("\nGroup-level metrics:")
    print(group_metrics.round(4).to_string(index=False))

    print("\nFairness differences:")

    for metric, value in differences.items():
        print(f"{metric}: {value:.4f}")

    return group_metrics, differences
