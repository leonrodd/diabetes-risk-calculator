"""Load the PIMA Indians Diabetes dataset.

If `diabetes.csv` is present in the same folder as this module, it is used
directly (this is the path users follow once they download the real dataset
from UCI/Kaggle). Otherwise, a synthetic catalog matching the published PIMA
distributions is generated for demonstration purposes.

Real dataset source:
    https://archive.ics.uci.edu/dataset/34/diabetes
    https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd


COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]

# Published PIMA descriptive statistics (Smith et al., 1988; UCI ML Repository)
PIMA_STATS = {
    "Pregnancies":              {"mean": 3.85,   "std": 3.37,   "min": 0,    "max": 17},
    "Glucose":                  {"mean": 120.89, "std": 31.97,  "min": 44,   "max": 199, "zero_rate": 0.007},
    "BloodPressure":            {"mean": 69.11,  "std": 19.36,  "min": 24,   "max": 122, "zero_rate": 0.046},
    "SkinThickness":            {"mean": 20.54,  "std": 15.95,  "min": 7,    "max": 99,  "zero_rate": 0.295},
    "Insulin":                  {"mean": 79.80,  "std": 115.24, "min": 14,   "max": 846, "zero_rate": 0.487},
    "BMI":                      {"mean": 31.99,  "std": 7.88,   "min": 18.2, "max": 67.1, "zero_rate": 0.014},
    "DiabetesPedigreeFunction": {"mean": 0.4719, "std": 0.3313, "min": 0.078, "max": 2.42},
    "Age":                      {"mean": 33.24,  "std": 11.76,  "min": 21,   "max": 81},
}


def generate_synthetic(n: int = 768, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic catalog matching PIMA's published distributional profile."""
    rng = np.random.default_rng(seed)

    age = np.clip(rng.gamma(1.5, 8.0, n) + 21, 21, 81).round().astype(int)

    preg = np.clip(rng.gamma(1.4, 2.7, n), 0, 17).round().astype(int)
    preg = np.where(age < 25, np.minimum(preg, 4), preg)  # younger -> fewer pregnancies

    bmi_true = np.clip(rng.normal(32.0, 7.9, n), 18.2, 67.1)
    gluc_true = np.clip(
        rng.normal(120 + 0.4 * (bmi_true - 32) + 0.25 * (age - 33), 30, n),
        44, 199
    )
    bp_true = np.clip(rng.normal(70 + 0.15 * (age - 33), 19, n), 24, 122)
    skin_true = np.clip(rng.normal(20 + 0.5 * (bmi_true - 32), 12, n), 7, 60).round().astype(int)
    insulin_true = np.clip(rng.gamma(1.5, 80, n), 14, 846).round().astype(int)
    dpf = np.clip(rng.gamma(2.0, 0.24, n), 0.078, 2.42).round(3)

    # Compute true risk based on classical risk factors
    logit = (
        -8.5
        + 0.035 * (gluc_true - 100)
        + 0.090 * (bmi_true - 25)
        + 0.040 * (age - 30)
        + 0.700 * dpf
        + 0.030 * preg
    )
    prob = 1 / (1 + np.exp(-logit))
    outcome = (rng.uniform(0, 1, n) < prob).astype(int)
    # Calibrate to ~34.9% positive rate
    while outcome.mean() < 0.32 or outcome.mean() > 0.38:
        if outcome.mean() < 0.34:
            logit += 0.1
        else:
            logit -= 0.1
        prob = 1 / (1 + np.exp(-logit))
        outcome = (rng.uniform(0, 1, n) < prob).astype(int)

    df = pd.DataFrame({
        "Pregnancies": preg,
        "Glucose": gluc_true.round().astype(int),
        "BloodPressure": bp_true.round().astype(int),
        "SkinThickness": skin_true,
        "Insulin": insulin_true,
        "BMI": bmi_true.round(1),
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
        "Outcome": outcome,
    })

    # Inject zeros at PIMA's documented missing-value rates
    for col, stats in PIMA_STATS.items():
        if "zero_rate" not in stats:
            continue
        n_zeros = int(stats["zero_rate"] * len(df))
        idx = rng.choice(df.index, n_zeros, replace=False)
        df.loc[idx, col] = 0

    return df


def load_dataset(csv_path: str | None = None) -> tuple[pd.DataFrame, str]:
    """Load diabetes.csv if available, otherwise return synthetic data.

    Returns (dataframe, source_label) where source_label is either
    'real' or 'synthetic'.
    """
    if csv_path is None:
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diabetes.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if all(c in df.columns for c in COLUMNS):
            return df[COLUMNS].copy(), "real"
    return generate_synthetic(), "synthetic"
