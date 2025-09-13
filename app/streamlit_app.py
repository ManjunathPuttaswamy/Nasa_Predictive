import streamlit as st
import pandas as pd
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt

st.set_page_config(page_title="FD004 Business Impact Dashboard", layout="wide")

pred_path = Path('data/results/fd004_official_test_predictions.csv')
meta_path = Path('models/production/fd004_metadata.json')
comp_path = Path('data/results/model_comparison.csv')
report_path = Path('reports/fd004_business_report.txt')

st.title("AI-Powered Prognostics – FD004 Business Impact Dashboard")

cols = st.columns(3)
if meta_path.exists():
    meta = json.loads(meta_path.read_text())
    ot = meta.get('official_test_dl') or meta.get('official_test_ml') or {}
    v_rmse = ot.get('official_test_rmse', np.nan)
    v_mae  = ot.get('official_test_mae', np.nan)
    v_r2   = ot.get('official_test_r2', np.nan)
    cols[0].metric("Official Test RMSE", f"{v_rmse:.2f}")
    cols[1].metric("Official Test MAE",  f"{v_mae:.2f}")
    cols[2].metric("Official Test R²",   f"{v_r2:.3f}")
else:
    st.warning("Metadata not found. Run the pipeline with --save.")

st.markdown('---')

c1, c2 = st.columns([2, 1])
with c1:
    st.subheader("Predicted vs Actual RUL (Official Test)")
    if pred_path.exists():
        dfp = pd.read_csv(pred_path)
        if {'true_RUL', 'pred_RUL'}.issubset(dfp.columns):
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(dfp['true_RUL'], dfp['pred_RUL'], s=15, alpha=0.6)
            lim = [0, max(dfp[['true_RUL', 'pred_RUL']].max())]
            ax.plot(lim, lim, '--', linewidth=1)
            ax.set_xlabel('Actual RUL'); ax.set_ylabel('Predicted RUL'); ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        else:
            st.info("Prediction file exists but missing expected columns.")
    else:
        st.info("Prediction CSV not found at data/results/fd004_official_test_predictions.csv")

with c2:
    st.subheader("Model Comparison")
    if comp_path.exists():
        comp = pd.read_csv(comp_path)
        st.dataframe(comp)
    else:
        st.info("Run pipeline to generate model_comparison.csv")

st.markdown('---')

st.subheader("Business Impact – Executive Summary")
if report_path.exists():
    st.code(report_path.read_text())
else:
    st.info("Run pipeline to generate reports/fd004_business_report.txt")
