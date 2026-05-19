"""Train Logistic Regression and Random Forest models on the PIMA dataset.

Mirrors the methodology in PharmaSUG 2026 | Paper AS-315 (Davoody, 2026):
* Replace impossible zeros in Glucose/BloodPressure/SkinThickness/Insulin/BMI with NaN
* Mean imputation
* Stratified 80/20 split with random_state=42
* Logistic Regression with StandardScaler in a pipeline
* Random Forest with n_estimators=300, min_samples_split=5, min_samples_leaf=2
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score,
)

ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]


@dataclass
class TrainedModels:
    """Container for the two trained models and held-out evaluation."""
    lr: Pipeline
    rf: RandomForestClassifier
    feature_means: pd.Series          # used to impute the user's missing inputs
    feature_medians: pd.Series        # used for percentile context
    feature_quantiles: pd.DataFrame   # 5th, 25th, 50th, 75th, 95th percentiles
    metrics: pd.DataFrame             # one row per model
    X_test: pd.DataFrame
    y_test: pd.Series
    lr_prob: np.ndarray
    rf_prob: np.ndarray
    rf_explainer: object              # shap.TreeExplainer for the RF
    rf_base_value: float              # E[f(x)] from the explainer (positive class)


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Replace impossible zeros with NaN and impute with column means."""
    work = df.copy()
    for col in ZERO_COLS:
        work.loc[work[col] == 0, col] = np.nan
    feature_means = work[FEATURES].mean()
    for col in ZERO_COLS:
        work[col] = work[col].fillna(feature_means[col])
    return work[FEATURES], work["Outcome"].astype(int), feature_means


def _evaluate(name: str, y_true, y_pred, y_prob) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "Model": name,
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred),
        "Specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "F1":        f1_score(y_true, y_pred),
        "AUC-ROC":   roc_auc_score(y_true, y_prob),
    }


def train(df: pd.DataFrame, random_state: int = 42) -> TrainedModels:
    """Train both models and return predictions + evaluation on the held-out test set."""
    X, y, feature_means = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LogisticRegression(max_iter=2000, random_state=random_state)),
    ])
    lr.fit(X_train, y_train)
    lr_prob = lr.predict_proba(X_test)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)

    rf = RandomForestClassifier(
        n_estimators=300, min_samples_split=5, min_samples_leaf=2,
        random_state=random_state, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_pred = (rf_prob >= 0.5).astype(int)

    metrics = pd.DataFrame([
        _evaluate("Logistic Regression", y_test, lr_pred, lr_prob),
        _evaluate("Random Forest",       y_test, rf_pred, rf_prob),
    ])

    quantiles = X.quantile([0.05, 0.25, 0.50, 0.75, 0.95])

    # Build SHAP TreeExplainer once; per-patient queries are cheap.
    import shap
    rf_explainer = shap.TreeExplainer(rf)
    base_val = rf_explainer.expected_value
    if hasattr(base_val, "__len__"):
        base_val = float(base_val[1])
    else:
        base_val = float(base_val)

    return TrainedModels(
        lr=lr, rf=rf,
        feature_means=feature_means,
        feature_medians=X.median(),
        feature_quantiles=quantiles,
        metrics=metrics,
        X_test=X_test, y_test=y_test,
        lr_prob=lr_prob, rf_prob=rf_prob,
        rf_explainer=rf_explainer,
        rf_base_value=base_val,
    )


def predict_one(models: TrainedModels, patient: dict) -> dict:
    """Score a single patient with both models.

    Returns probabilities, predicted classes, per-feature LR contributions,
    and RF global feature importances.
    """
    row = pd.DataFrame([{c: patient.get(c, models.feature_means[c]) for c in FEATURES}])

    lr_prob = float(models.lr.predict_proba(row)[0, 1])
    rf_prob = float(models.rf.predict_proba(row)[0, 1])

    # Per-feature LR contributions for this patient (in logit space)
    scaler: StandardScaler = models.lr.named_steps["scaler"]
    lr_model: LogisticRegression = models.lr.named_steps["model"]
    scaled = (row.iloc[0].values - scaler.mean_) / scaler.scale_
    lr_contrib = pd.Series(scaled * lr_model.coef_[0], index=FEATURES)
    lr_intercept = float(lr_model.intercept_[0])

    # Per-patient SHAP attributions for the RF (in probability space)
    shap_full = models.rf_explainer.shap_values(row)
    if isinstance(shap_full, list):
        sv = shap_full[1][0]
    elif hasattr(shap_full, "ndim") and shap_full.ndim == 3:
        sv = shap_full[0, :, 1]
    else:
        sv = shap_full[0]
    rf_shap = pd.Series(sv, index=FEATURES)

    return {
        "lr_prob": lr_prob,
        "rf_prob": rf_prob,
        "lr_pred": int(lr_prob >= 0.5),
        "rf_pred": int(rf_prob >= 0.5),
        "lr_contributions": lr_contrib.sort_values(),
        "lr_intercept": lr_intercept,
        "rf_shap_contributions": rf_shap.sort_values(),
        "rf_base_value": models.rf_base_value,
        "patient_row": row,
    }
