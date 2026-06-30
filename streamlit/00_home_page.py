"""Streamlit control panel for the Online Shoppers MLOps project (Week-5 UI).

A thin front-end over the Kedro project: browse the catalog, embed the MLflow UI
and the kedro-viz DAG, run any pipeline, and score a session live against the
serving API. Launch from the project root so the relative paths to conf/ and data/ resolve:

    streamlit run streamlit/00_home_page.py
"""

from pathlib import Path

import streamlit as st
from kedro.framework.project import pipelines as kedro_pipelines
from kedro.framework.startup import bootstrap_project

st.set_page_config(page_title="Online Shoppers MLOps", layout="wide")
bootstrap_project(Path.cwd())

st.title("🛒 Online Shoppers — MLOps Control Panel")
st.markdown(
    """
This app manages the Kedro project that predicts e-commerce purchase intent.

**Pages (left sidebar):**
1. **Data Catalog** — every dataset registered in `conf/base/catalog.yml`.
2. **MLflow UI** — experiment tracking, nested model-selection runs, the registry.
3. **Pipeline Viz** — the interactive kedro-viz DAG.
4. **Run Pipelines** — run any pipeline (incl. the full train / prediction
   processes) and see its outputs (SHAP plot, drift table, data-quality results).
5. **Online Prediction** — send a single session to the serving API and get a
   live buyer prediction.

**Prerequisites:** launch from the project root. The MLflow and kedro-viz pages
**embed** those servers in an iframe that resolves in *your* browser — so the
cleanest access is to forward ports 8501 + 5000 + 4141 and open
`http://localhost:8501`. Start MLflow separately:
`.venv/bin/mlflow ui --backend-store-uri file:$PWD/mlruns --host 0.0.0.0 --port 5000`.
"""
)

# Listed LIVE from the Kedro registry — never hardcoded.
_names = sorted(n for n in kedro_pipelines if n != "__default__")
st.info("Pipelines available: " + ", ".join(_names) + ".")
