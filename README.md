# Diabetes Risk Calculator — Streamlit Demo

A live demo of the diabetes prediction analysis from Davoody (2026),
**PharmaSUG 2026 | Paper AS-315** (*Logistic Regression vs Random Forest*) and
**Paper AS-316** (*Per-Patient SHAP Attribution for the Random Forest*).

The user enters eight clinical measurements in the sidebar; the app trains
the two models (Logistic Regression with `StandardScaler` and Random Forest
with 300 trees) following the methodology in Paper AS-315 and returns:

* Predicted probability of diabetes from each model.
* Per-feature contributions to the Logistic Regression score for the
  current patient (a signed bar chart in logit space).
* **Per-patient SHAP attributions for the Random Forest** computed via
  `shap.TreeExplainer`, with the additive property guaranteeing that the
  base value plus the sum of contributions equals the predicted probability
  exactly.
* Where the patient's measurements sit in the dataset's distribution.

> ⚠️ **Educational demonstration only. Not for medical diagnosis.**

## Quick start (local)

```bash
unzip diabetes_app.zip
cd diabetes_app
pip install -r requirements.txt
streamlit run app.py
```

First launch builds the dataset and trains both models (~5 seconds), then
caches them. The app opens in your browser at http://localhost:8501.

## Use the real PIMA dataset

This package ships with a synthetic catalog that matches the published PIMA
distributions, so it runs out of the box. To use the real dataset:

1. Download `diabetes.csv` from either source:
   * UCI: <https://archive.ics.uci.edu/dataset/34/diabetes>
   * Kaggle: <https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database>
2. Place the file next to `app.py`.
3. Restart the app. It detects the file automatically and loads it instead
   of generating synthetic data. The disclaimer banner about synthetic data
   will disappear.

The real dataset reproduces the metrics reported in Paper AS-315 (LR
accuracy 69.48%, AUC 0.812; RF accuracy 74.68%, AUC 0.809).

## Deploy to Streamlit Community Cloud

1. Push the unzipped folder (including `diabetes.csv` if you downloaded
   the real dataset) to a public GitHub repo.
2. Sign in to <https://share.streamlit.io> with GitHub, click **Create app**,
   and point it at your repo with `app.py` as the entry point.
3. About two minutes later you'll have a public URL like
   `https://YOUR_USERNAME-diabetes-risk-calculator-app-xxxx.streamlit.app`.

## Deploy to Hugging Face Spaces

1. Create a new Space with **SDK = Streamlit**.
2. Upload the five files (plus `diabetes.csv` if you have it).
3. The Space will install dependencies and launch automatically.

## File map

| File              | Role                                                          |
|-------------------|---------------------------------------------------------------|
| `app.py`          | Streamlit UI                                                  |
| `model.py`        | Preprocessing + training + prediction (Logistic Regression, Random Forest) |
| `data_setup.py`   | Loads `diabetes.csv` if present; otherwise generates synthetic data |
| `requirements.txt`| pip dependencies                                              |
| `README.md`       | This file                                                     |

## Caveats

* The bundled synthetic dataset matches the *distributional* profile of PIMA
  but is not a copy of the real data. Predictions on synthetic data are
  illustrative; reported metrics may differ from the paper.
* The real PIMA dataset comes from a single demographic group (adult Pima
  women) and predictions do not necessarily generalize to other populations.
* No patient data entered into this app is stored, logged, or transmitted.
* This is an academic companion to Paper AS-315 and is not intended for any
  clinical use.

## Citation

> Davoody, L. R. (2026). *Machine Learning Models for Predicting Diabetes
> Using the PIMA Indians Dataset: A Comparative Study of Logistic Regression
> and Random Forest* (Paper AS-315). PharmaSUG 2026 Conference Proceedings.
