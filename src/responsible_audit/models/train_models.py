
from pathlib import Path
import numpy as np
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss
)

from responsible_audit.preprocessing.preprocessor import prepare_data



def calculate_expected_cost(y_true, y_pred):
    """
    Good credit = 0
    Bad credit = 1

    Actual bad predicted good: cost 5
    Actual good predicted bad: cost 1
    Correct predictions: cost 0

    Returns average expected cost per applicant.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Inputs cannot be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("Inputs must have the same length.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("y_pred must contain only 0 and 1.")

    false_good_predictions = np.sum(
        (y_true == 1) & (y_pred == 0)
    )

    false_bad_predictions = np.sum(
        (y_true == 0) & (y_pred == 1)
    )

    total_cost = (
        5 * false_good_predictions
        + 1 * false_bad_predictions
    )

    return float(total_cost / len(y_true))



def train_models():

    print("\nPreparing dataset...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor
    ) = prepare_data()

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []

    model_dir = Path("results/models")
    model_dir.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Balanced Accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC AUC": roc_auc_score(y_test, probabilities),
            "Brier Score": brier_score_loss(
                y_test, probabilities
            ),
            "Expected Credit Cost": calculate_expected_cost(
                y_test, predictions
            )
        }

        results.append(metrics)

        # Save the trained model
        joblib.dump(
            model,
            model_dir / f"{name.lower().replace(' ', '_')}.joblib"
        )

        print("Training completed!")

    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        results_dir / "baseline_model_results.csv",
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    print("\nAll models trained and saved successfully!")


if __name__ == "__main__":
    train_models()
