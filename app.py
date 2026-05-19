"""Streamlit demo for PharmaSUG 2026 | Paper AS-315.

A diabetes risk calculator that compares Logistic Regression and Random Forest
predictions on the PIMA Indians Diabetes dataset.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from data_setup import load_dataset
from model import train, predict_one, FEATURES

# ============================================================
# Page setup
# ============================================================
st.set_page_config(
    page_title="Diabetes Risk Calculator",
    page_icon="🩺",
    layout="wide",
)

# ============================================================
# Cached one-time dataset load + model training
# ============================================================
@st.cache_resource(show_spinner="Loading dataset and training models...")
def get_models():
    df, source = load_dataset()
    return df, source, train(df)

df, source_label, models = get_models()

# ============================================================
# Header & clinical disclaimer
# ============================================================
st.title("🩺 Diabetes Risk Calculator")
st.markdown(
    "Companion demo to Davoody (2026), **PharmaSUG 2026 Paper AS-315** "
    "(Logistic Regression vs Random Forest) and **Paper AS-316** "
    "(per-patient SHAP attribution for the Random Forest)."
)

st.warning(
    "⚠️ **Educational demonstration only — not medical advice or a diagnostic tool.** "
    "Predictions are based on a model trained on a small, single-population dataset "
    "(adult Pima women) and may not generalize. Always consult a qualified clinician for "
    "any health decision."
)

if source_label == "synthetic":
    st.info(
        "ℹ️ This deployment is using **synthetic data** with the same statistical "
        "profile as the published PIMA dataset. To use the real dataset, download "
        "`diabetes.csv` from "
        "[UCI](https://archive.ics.uci.edu/dataset/34/diabetes) or "
        "[Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) "
        "and place it next to `app.py`."
    )

# ============================================================
# Sidebar — patient inputs
# ============================================================
medians = models.feature_medians

st.sidebar.header("Patient measurements")
st.sidebar.caption("Sliders default to the dataset median. Hover for ranges.")

pregnancies = st.sidebar.number_input(
    "Pregnancies", min_value=0, max_value=17,
    value=int(medians["Pregnancies"]),
    help="Number of times pregnant."
)
glucose = st.sidebar.slider(
    "Glucose (mg/dL)", 50, 200, int(medians["Glucose"]),
    help="Plasma glucose concentration from a 2-hour oral glucose tolerance test."
)
blood_pressure = st.sidebar.slider(
    "Blood Pressure (mm Hg)", 40, 130, int(medians["BloodPressure"]),
    help="Diastolic blood pressure."
)
skin_thickness = st.sidebar.slider(
    "Skin Thickness (mm)", 5, 60, int(medians["SkinThickness"]),
    help="Triceps skin fold thickness."
)
insulin = st.sidebar.slider(
    "Insulin (mu U/ml)", 15, 700, int(medians["Insulin"]),
    help="2-hour serum insulin."
)
bmi = st.sidebar.slider(
    "BMI", 15.0, 60.0, float(medians["BMI"]), step=0.1,
    help="Body mass index = weight (kg) / height (m)²."
)
dpf = st.sidebar.slider(
    "Diabetes Pedigree Function", 0.05, 2.50,
    float(medians["DiabetesPedigreeFunction"]), step=0.01,
    help="Family-history risk score; higher = stronger family history."
)
age = st.sidebar.slider(
    "Age", 21, 80, int(medians["Age"])
)

st.sidebar.markdown("---")
st.sidebar.subheader("Models to run")
show_lr = st.sidebar.checkbox("Logistic Regression", value=True)
show_rf = st.sidebar.checkbox("Random Forest", value=True)

predict = st.sidebar.button("Predict", type="primary", use_container_width=True)

# ============================================================
# Main panel — output
# ============================================================
patient = {
    "Pregnancies": pregnancies,
    "Glucose": glucose,
    "BloodPressure": blood_pressure,
    "SkinThickness": skin_thickness,
    "Insulin": insulin,
    "BMI": bmi,
    "DiabetesPedigreeFunction": dpf,
    "Age": age,
}

if not predict:
    st.info("👈 Enter the patient's measurements in the sidebar and click **Predict**.")
    with st.expander("How does this work?"):
        st.markdown("""
The app trains two models on the PIMA Indians Diabetes dataset (n = 768) following
the methodology in PharmaSUG Paper AS-315:

1. **Preprocessing.** Impossible zeros in *Glucose*, *BloodPressure*, *SkinThickness*,
   *Insulin*, and *BMI* are replaced with the column mean.
2. **Stratified 80/20 split** with `random_state=42`.
3. **Logistic Regression** with `StandardScaler` in a pipeline.
4. **Random Forest** with 300 trees, `min_samples_split=5`, `min_samples_leaf=2`.

When the user submits patient measurements, both models return the predicted
probability of diabetes. The app also shows:
* The per-feature contribution to the Logistic Regression score (in logit space) —
  a signed bar chart that reads directly as "this input pushed the prediction up
  or down by this much."
* The per-feature SHAP attribution to the Random Forest's predicted probability
  for the same patient, computed via `shap.TreeExplainer` (Lundberg, Erion, & Lee,
  2018). The base value plus the sum of SHAP values equals the model's predicted
  probability exactly.
* Where the patient's measurements sit in the dataset's distribution.
""")
    st.stop()

# Run prediction
result = predict_one(models, patient)

# ── Risk gauges ──
st.subheader("Predicted risk")
def risk_label(p: float) -> tuple[str, str]:
    if p < 0.30:
        return "Lower risk", "🟢"
    if p < 0.60:
        return "Moderate risk", "🟡"
    return "Higher risk", "🔴"

cols = st.columns(2 if (show_lr and show_rf) else 1)
i = 0
if show_lr:
    p = result["lr_prob"]
    label, dot = risk_label(p)
    with cols[i]:
        st.metric(
            "Logistic Regression",
            f"{p*100:.1f}%",
            f"{dot} {label}",
            delta_color="off",
        )
    i += 1
if show_rf:
    p = result["rf_prob"]
    label, dot = risk_label(p)
    with cols[i]:
        st.metric(
            "Random Forest",
            f"{p*100:.1f}%",
            f"{dot} {label}",
            delta_color="off",
        )

# ── Per-feature contributions ──
st.subheader("Why this prediction?")
col_a, col_b = st.columns(2)

if show_lr:
    with col_a:
        st.markdown("**Logistic Regression contributions** (this patient)")
        contrib = result["lr_contributions"]
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ["#E65100" if v > 0 else "#2E7D32" for v in contrib.values]
        ax.barh(contrib.index, contrib.values, color=colors, edgecolor="#333")
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_xlabel("Logit contribution\n(positive = pushes toward diabetes)")
        for i_, v in enumerate(contrib.values):
            ax.text(v + (0.02 if v >= 0 else -0.02), i_,
                    f"{v:+.2f}",
                    va="center", ha="left" if v >= 0 else "right", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Pad x-axis so value labels don't collide with feature names
        _vals = contrib.values
        _lo, _hi = min(_vals.min(), 0), max(_vals.max(), 0)
        _pad = max(_hi - _lo, 0.1) * 0.22
        ax.set_xlim(_lo - _pad, _hi + _pad)
        plt.tight_layout()
        st.pyplot(fig)
        st.caption(
            f"Sum of contributions + intercept ({result['lr_intercept']:+.2f}) = "
            f"logit({result['lr_prob']:.3f})."
        )

if show_rf:
    with col_b:
        st.markdown("**Random Forest SHAP attributions** (this patient)")
        shap_contrib = result["rf_shap_contributions"]
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        colors = ["#E65100" if v > 0 else "#2E7D32" for v in shap_contrib.values]
        ax2.barh(shap_contrib.index, shap_contrib.values, color=colors, edgecolor="#333")
        ax2.axvline(0, color="black", linewidth=0.7)
        ax2.set_xlabel("SHAP value\n(positive = pushes toward diabetes)")
        for i_, v in enumerate(shap_contrib.values):
            ax2.text(v + (0.003 if v >= 0 else -0.003), i_,
                     f"{v:+.3f}",
                     va="center", ha="left" if v >= 0 else "right", fontsize=9)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        # Pad x-axis so value labels don't collide with feature names
        _vals = shap_contrib.values
        _lo, _hi = min(_vals.min(), 0), max(_vals.max(), 0)
        _pad = max(_hi - _lo, 0.05) * 0.22
        ax2.set_xlim(_lo - _pad, _hi + _pad)
        plt.tight_layout()
        st.pyplot(fig2)

        # Additivity verification: base + sum(SHAP) should equal P(diabetes) exactly
        _recon = result["rf_base_value"] + float(shap_contrib.sum())
        _err   = abs(_recon - result["rf_prob"])
        if _err == 0:
            _err_str = "0.0"
        elif _err < 1e-9:
            _err_str = f"{_err:.1e}"
        else:
            _err_str = f"{_err:.6f}"
        _badge = "✅" if _err < 1e-6 else "⚠️"
        st.caption(
            f"{_badge} Base value ({result['rf_base_value']:.3f}) + sum of SHAP values "
            f"= {_recon:.3f} = P(diabetes). Reconstruction error: {_err_str}. "
            f"Computed via `shap.TreeExplainer` (Lundberg, Erion, & Lee, 2018)."
        )

# ── Patient measurements in dataset context ──
st.subheader("Where do your inputs sit in the dataset?")
q = models.feature_quantiles
patient_series = pd.Series(patient)
context_rows = []
for feat in FEATURES:
    val = patient_series[feat]
    q_row = q[feat]
    pct = (df[feat][df[feat] != 0] <= val).mean() * 100 if df[feat].dtype.kind in "if" else float("nan")
    context_rows.append({
        "Feature": feat,
        "Your value": f"{val:.1f}" if isinstance(val, float) else str(val),
        "Median": f"{q_row[0.50]:.1f}",
        "5th–95th percentile": f"{q_row[0.05]:.1f}–{q_row[0.95]:.1f}",
        "Percentile (approx.)": f"{pct:.0f}%",
    })
st.dataframe(pd.DataFrame(context_rows), use_container_width=True, hide_index=True)

# ── Held-out metrics from the paper ──
with st.expander("Model performance on the held-out test set"):
    show = models.metrics.copy()
    for c in ["Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC-ROC"]:
        show[c] = show[c].apply(lambda v: f"{v:.3f}")
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.caption(
        "Paper AS-315 reports: LR — Accuracy 0.695, AUC 0.812; "
        "RF — Accuracy 0.747, AUC 0.809. Synthetic-data metrics may differ slightly."
    )

st.caption(
    "Source: PharmaSUG 2026 Paper AS-315 (Davoody, 2026). "
    "Dataset: PIMA Indians Diabetes Database, UCI Machine Learning Repository."
)
