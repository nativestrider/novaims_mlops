"""Embed the MLflow UI (experiments, nested runs, model registry).

Note on embedding: the iframe URL is resolved by YOUR BROWSER, not by this
server. The cleanest setup is to forward ports 8501 *and* 5000 to your machine
and open http://localhost:8501 — then the default 127.0.0.1 iframe just works
(and MLflow won't 403 on a foreign Host header). If instead you reach Streamlit
via a hostname, set MLFLOW_PUBLIC_URL to a URL your browser can reach.
"""

import os

import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="MLflow UI", layout="wide")
st.title("📈 MLflow Tracking & Registry")

# What the BROWSER embeds (override when not using a localhost port-forward).
PUBLIC_URL = os.getenv("MLFLOW_PUBLIC_URL", "http://127.0.0.1:5000/")
# What THIS server probes to know whether MLflow is actually running here.
SERVER_URL = "http://127.0.0.1:5000/"

st.caption(
    "Start the server separately, from the project root: "
    "`.venv/bin/mlflow ui --backend-store-uri file:$PWD/mlruns --host 0.0.0.0 --port 5000`. "
    "The model_selection run shows one nested child run per candidate; the "
    "registry holds `online_shoppers_champion`."
)
st.markdown(f"**Open in a new tab:** [{PUBLIC_URL}]({PUBLIC_URL})")

try:
    running = requests.get(SERVER_URL, timeout=2).ok
except requests.RequestException:
    running = False

if running:
    st.success("MLflow server is running on this host's :5000.")
    components.iframe(PUBLIC_URL, height=820)
    st.caption(
        "Blank or *refused* above? The iframe points at **your browser's** "
        "localhost, not this server. Forward port 5000 and open "
        "http://localhost:8501, or set `MLFLOW_PUBLIC_URL`."
    )
else:
    st.warning(
        "MLflow UI not running on :5000 on the Streamlit host — start it (see the "
        "command above), then reload."
    )
