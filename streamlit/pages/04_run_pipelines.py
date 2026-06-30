"""Run any Kedro pipeline from the browser and show its key outputs."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from kedro.framework.project import pipelines as kedro_pipelines
from kedro.framework.startup import bootstrap_project

st.set_page_config(page_title="Run Pipelines", layout="wide")
st.title("▶️ Run Pipelines")

bootstrap_project(Path.cwd())
# Listed LIVE from the Kedro registry — never hardcoded, so a new pipeline shows
# up here automatically. __default__ goes last (the composite a bare `kedro run`
# executes).
PIPELINES = sorted(n for n in kedro_pipelines if n != "__default__") + ["__default__"]
REPORTING = Path("data") / "08_reporting"

choice = st.radio("**Pipeline to run:**", PIPELINES, index=0)

if st.button(f"Run `{choice}`", type="primary"):
    with st.spinner(f"Running {choice} …"):
        proc = subprocess.run(
            [sys.executable, "-m", "kedro", "run", f"--pipeline={choice}"],
            capture_output=True,
            text=True,
            check=False,
        )
    st.subheader("stdout / stderr")
    out, err = st.columns(2)
    out.code(proc.stdout[-6000:] or "(empty)")
    err.code(proc.stderr[-6000:] or "(empty)")

    if proc.returncode != 0:
        st.error(f"Pipeline `{choice}` failed (exit {proc.returncode}).")
    else:
        st.success(f"Pipeline `{choice}` completed.")

    # Surface the artifact each pipeline produces.
    if choice in ("data_unit_tests", "__default__"):
        csv = REPORTING / "data_tests.csv"
        if csv.exists():
            st.subheader("Data-quality results")
            st.dataframe(pd.read_csv(csv), use_container_width=True, hide_index=True)
    if choice in ("model_train", "production_full_train_process", "__default__"):
        png = REPORTING / "shap_summary_plot.png"
        if png.exists():
            st.subheader("SHAP summary")
            st.image(str(png))
    if choice in ("data_drift", "__default__"):
        csv = REPORTING / "drift_result.csv"
        if csv.exists():
            st.subheader("Per-column drift")
            st.dataframe(pd.read_csv(csv), use_container_width=True, hide_index=True)
    if choice in ("model_predict", "production_full_prediction_process", "__default__"):
        pq = Path("data") / "07_model_output" / "batch_predictions.parquet"
        if pq.exists():
            st.subheader("Batch predictions (head)")
            st.dataframe(pd.read_parquet(pq).head(50), use_container_width=True)
