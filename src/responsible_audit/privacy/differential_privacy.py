
"""
Differential privacy experiment for Responsible AI Audit Lab.

Protocol:
- German Credit target: 0 = good credit, 1 = bad credit.
- Fixed 80/20 stratified split from the project's shared preprocessor.
- Same bounded feature representation for standard and DP Logistic Regression.
- Predeclared epsilon values: 0.5, 1, 2, 4.
- Multiple DP random seeds.
- Reports utility, calibration, cost-sensitive error, and gender/age fairness.
"""

from pathlib import Path
import json
import platform
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import diffprivlib

from diffprivlib.models import LogisticRegression as DPLogisticRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from responsible_audit.preprocessing.preprocessor import prepare_data


# Frozen experiment configuration
EPSILON_VALUES = [0.5, 1.0, 2.0, 4.0]
RANDOM_SEEDS = [11, 22, 33, 44, 55]
DATA_NORM = 10.0
LOGISTIC_C = 1.0
MAX_ITER = 2000
TOL = 1e-4
OUTPUT_DIR = Path("results/privacy/differential_privacy")


def clip_feature_vectors(X, maximum_norm):
    """Apply row-wise L2 clipping to a fixed public norm bound."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Expected a finite, two-dimensional feature matrix.")
    if maximum_norm <= 0:
        raise ValueError("maximum_norm must be positive.")
    norms = np.linalg.norm(X, axis=1)
    factors = np.minimum(1.0, maximum_norm / np.maximum(norms, 1e-12))
    return X * factors[:, np.newaxis]


def calculate_credit_cost(y_true, y_pred):
    """Cost 5: actual bad predicted good; cost 1: actual good predicted bad."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    bad_approved = (y_true == 1) & (y_pred == 0)
    good_declined = (y_true == 0) & (y_pred == 1)
    return float((5 * bad_approved.sum() + good_declined.sum()) / len(y_true))


def evaluate_utility(model, X_test, y_test):
    """Calculate classification, calibration and cost-sensitive metrics."""
    y_test = np.asarray(y_test)
    predictions = np.asarray(model.predict(X_test))
    probabilities = np.asarray(model.predict_proba(X_test))[:, 1]
    return {
        "Accuracy": float(accuracy_score(y_test, predictions)),
        "Balanced Accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "Precision_Bad": float(precision_score(y_test, predictions, zero_division=0)),
        "Recall_Bad": float(recall_score(y_test, predictions, zero_division=0)),
        "F1_Bad": float(f1_score(y_test, predictions, zero_division=0)),
        "ROC_AUC_Bad": float(roc_auc_score(y_test, probabilities)),
        "Brier_Score_Bad": float(brier_score_loss(y_test, probabilities)),
        "Expected_Credit_Cost": calculate_credit_cost(y_test, predictions),
    }


def calculate_fairness(y_true, y_pred, sensitive_frame, model_name, epsilon, seed):
    """
    Favourable decision: predicted good credit (class 0).
    TPR_Good: actual-good records predicted good.
    FPR_Bad: actual-bad records incorrectly predicted good.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sensitive_frame = sensitive_frame.reset_index(drop=True)
    group_rows, summary_rows = [], []

    for attribute in ("gender", "age_group"):
        groups = sensitive_frame[attribute].astype(str).to_numpy()
        attribute_rows = []

        for group in sorted(np.unique(groups)):
            mask = groups == group
            group_y, group_pred = y_true[mask], y_pred[mask]
            actual_good, actual_bad = group_y == 0, group_y == 1
            selection = float(np.mean(group_pred == 0))
            tpr_good = float(np.mean(group_pred[actual_good] == 0)) if actual_good.any() else np.nan
            fpr_bad = float(np.mean(group_pred[actual_bad] == 0)) if actual_bad.any() else np.nan

            row = {
                "Model": model_name, "Epsilon": epsilon, "Seed": seed,
                "Sensitive_Attribute": attribute, "Group": group,
                "Support": int(mask.sum()),
                "Actual_Good": int(actual_good.sum()),
                "Actual_Bad": int(actual_bad.sum()),
                "Selection_Rate_Good": selection,
                "TPR_Good": tpr_good, "FPR_Bad": fpr_bad,
            }
            group_rows.append(row)
            attribute_rows.append(row)

        selection_rates = [r["Selection_Rate_Good"] for r in attribute_rows]
        tpr_values = [r["TPR_Good"] for r in attribute_rows if np.isfinite(r["TPR_Good"])]
        fpr_values = [r["FPR_Bad"] for r in attribute_rows if np.isfinite(r["FPR_Bad"])]
        max_rate, min_rate = max(selection_rates), min(selection_rates)

        summary_rows.append({
            "Model": model_name, "Epsilon": epsilon, "Seed": seed,
            "Sensitive_Attribute": attribute,
            "Demographic_Parity_Gap": float(max_rate - min_rate),
            "Disparate_Impact_Ratio": float(min_rate / max_rate) if max_rate > 0 else np.nan,
            "Equal_Opportunity_Gap_Good": (
                float(max(tpr_values) - min(tpr_values)) if len(tpr_values) >= 2 else np.nan
            ),
            "FPR_Gap_Bad": (
                float(max(fpr_values) - min(fpr_values)) if len(fpr_values) >= 2 else np.nan
            ),
        })

    return group_rows, summary_rows


def save_tradeoff_plots(results):
    """Create plots from recorded results, not hard-coded values."""
    dp = results[results["Epsilon"].notna()].copy()
    if dp.empty:
        return

    for metric, title, ylabel, filename in [
        ("Accuracy", "Differential Privacy: Epsilon vs Accuracy", "Accuracy", "dp_accuracy_comparison.png"),
        ("Expected_Credit_Cost", "Differential Privacy: Epsilon vs Expected Credit Cost", "Expected credit cost (lower is better)", "dp_credit_cost_comparison.png"),
        ("Brier_Score_Bad", "Differential Privacy: Epsilon vs Brier Score", "Brier score (lower is better)", "dp_brier_comparison.png"),
        ("ROC_AUC_Bad", "Differential Privacy: Epsilon vs ROC AUC", "ROC AUC", "dp_roc_auc_comparison.png"),
    ]:
        means = dp.groupby("Epsilon")[metric].mean().sort_index()
        stds = dp.groupby("Epsilon")[metric].std().fillna(0).reindex(means.index)
        plt.figure(figsize=(8, 5))
        plt.errorbar(means.index, means.values, yerr=stds.values, marker="o", capsize=4)
        plt.xscale("log", base=2)
        plt.xticks(EPSILON_VALUES, [str(v) for v in EPSILON_VALUES])
        plt.xlabel("Privacy budget (epsilon)")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
        plt.close()


def run_differential_privacy():
    print("\n========== DIFFERENTIAL PRIVACY AUDIT ==========")
    (
        X_train, X_test, y_train, y_test,
        sensitive_train, sensitive_test, _preprocessor,
    ) = prepare_data()

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train, y_test = np.asarray(y_train, dtype=int), np.asarray(y_test, dtype=int)

    # Identical fixed feature bounding for private and non-private comparisons.
    X_train_bounded = clip_feature_vectors(X_train, DATA_NORM)
    X_test_bounded = clip_feature_vectors(X_test, DATA_NORM)

    max_train_norm = float(np.linalg.norm(X_train, axis=1).max())
    max_test_norm = float(np.linalg.norm(X_test, axis=1).max())
    clipped_train_count = int(np.sum(np.linalg.norm(X_train, axis=1) > DATA_NORM))
    clipped_test_count = int(np.sum(np.linalg.norm(X_test, axis=1) > DATA_NORM))

    print(f"Training rows: {len(y_train)} | Test rows: {len(y_test)}")
    print(f"Feature count: {X_train.shape[1]}")
    print(f"Maximum pre-clipping row norm (train/test): {max_train_norm:.6f}/{max_test_norm:.6f}")
    print(f"Rows clipped (train/test): {clipped_train_count}/{clipped_test_count}")
    print(f"Fixed data_norm: {DATA_NORM}")

    # Non-private comparator: same data representation and Logistic Regression C.
    standard_model = LogisticRegression(
        C=LOGISTIC_C, max_iter=MAX_ITER, tol=TOL,
        solver="lbfgs", random_state=RANDOM_SEEDS[0],
    )
    standard_model.fit(X_train_bounded, y_train)
    standard_predictions = standard_model.predict(X_test_bounded)

    standard_result = {
        "Model": "Standard Logistic Regression",
        "Epsilon": np.nan,
        "Seed": RANDOM_SEEDS[0],
        **evaluate_utility(standard_model, X_test_bounded, y_test),
    }

    utility_rows = [standard_result]
    group_rows, fairness_rows = calculate_fairness(
        y_test, standard_predictions, sensitive_test,
        "Standard Logistic Regression", np.nan, RANDOM_SEEDS[0],
    )
    all_group_rows, all_fairness_rows = list(group_rows), list(fairness_rows)

    for epsilon in EPSILON_VALUES:
        for seed in RANDOM_SEEDS:
            print(f"Training DP Logistic Regression: epsilon={epsilon}, seed={seed}")
            dp_model = DPLogisticRegression(
                epsilon=epsilon, data_norm=DATA_NORM, C=LOGISTIC_C,
                max_iter=MAX_ITER, tol=TOL, random_state=seed, n_jobs=1,
            )
            dp_model.fit(X_train_bounded, y_train)

            predictions = np.asarray(dp_model.predict(X_test_bounded))
            utility = evaluate_utility(dp_model, X_test_bounded, y_test)
            utility_rows.append({
                "Model": "Differentially Private Logistic Regression",
                "Epsilon": epsilon, "Seed": seed, **utility,
            })

            group_rows, fairness_rows = calculate_fairness(
                y_test, predictions, sensitive_test,
                "Differentially Private Logistic Regression", epsilon, seed,
            )
            all_group_rows.extend(group_rows)
            all_fairness_rows.extend(fairness_rows)

            print(
                f"  Accuracy={utility['Accuracy']:.4f} | "
                f"AUC={utility['ROC_AUC_Bad']:.4f} | "
                f"Cost={utility['Expected_Credit_Cost']:.4f}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    utility_df = pd.DataFrame(utility_rows)
    group_df = pd.DataFrame(all_group_rows)
    fairness_df = pd.DataFrame(all_fairness_rows)

    utility_df.to_csv(OUTPUT_DIR / "differential_privacy_results.csv", index=False)
    group_df.to_csv(OUTPUT_DIR / "dp_group_fairness_results.csv", index=False)
    fairness_df.to_csv(OUTPUT_DIR / "dp_fairness_summary.csv", index=False)

    dp_only = utility_df[utility_df["Epsilon"].notna()].copy()

    metric_columns = [
        "Accuracy", "Balanced Accuracy", "Precision_Bad", "Recall_Bad",
        "F1_Bad", "ROC_AUC_Bad", "Brier_Score_Bad", "Expected_Credit_Cost",
    ]

    utility_summary = (
        dp_only.groupby("Epsilon")[metric_columns]
        .agg(["mean", "std"])
    )

    utility_summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in utility_summary.columns
    ]
    utility_summary = utility_summary.reset_index()
    utility_summary.to_csv(
        OUTPUT_DIR / "dp_utility_mean_std.csv",
        index=False,
    )

    fairness_dp = fairness_df[fairness_df["Epsilon"].notna()].copy()

    fairness_metrics = [
        "Demographic_Parity_Gap", "Disparate_Impact_Ratio",
        "Equal_Opportunity_Gap_Good", "FPR_Gap_Bad",
    ]

    fairness_summary = (
        fairness_dp.groupby(["Epsilon", "Sensitive_Attribute"])[fairness_metrics]
        .agg(["mean", "std"])
    )

    fairness_summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in fairness_summary.columns
    ]
    fairness_summary = fairness_summary.reset_index()
    fairness_summary.to_csv(
        OUTPUT_DIR / "dp_fairness_mean_std.csv",
        index=False,
    )
    save_tradeoff_plots(utility_df)
    metadata = {
        "experiment": "German Credit DP Logistic Regression",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "scipy_version": scipy.__version__,
        "diffprivlib_version": diffprivlib.__version__,
        "epsilon_values": EPSILON_VALUES,
        "random_seeds": RANDOM_SEEDS,
        "data_norm": DATA_NORM,
        "C": LOGISTIC_C,
        "max_iter": MAX_ITER,
        "tol": TOL,
        "target_mapping": {"0": "Good credit", "1": "Bad credit"},
        "favourable_prediction_for_fairness": "Predicted good credit (class 0)",
        "cost_matrix": {"actual_bad_predicted_good": 5, "actual_good_predicted_bad": 1},
        "delta": 0,
        "privacy_scope": (
            "The guarantee applies to the diffprivlib LogisticRegression training "
            "mechanism under its documented assumptions. It does not make the "
            "original public dataset, preprocessing, or all project outputs private."
        ),
        "accounting_note": (
            "Each epsilon/seed fit is a separate DP model release. Releasing multiple "
            "models requires composition accounting; do not describe the collection "
            "as having the epsilon of one model."
        ),
        "clipping": {
            "norm": "L2", "fixed_bound": DATA_NORM,
            "train_rows_clipped": clipped_train_count,
            "test_rows_clipped": clipped_test_count,
            "max_train_norm_before_clipping": max_train_norm,
            "max_test_norm_before_clipping": max_test_norm,
        },
    }
    with open(OUTPUT_DIR / "dp_experiment_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\n========== DIFFERENTIAL PRIVACY EXPERIMENT COMPLETE ==========")
    print("\nUtility results:")
    print(utility_df.to_string(index=False))
    print("\nSaved outputs to:", OUTPUT_DIR.resolve())
    print("Review mean/std across all seeds; do not select a favourable seed.")


if __name__ == "__main__":
    run_differential_privacy()
