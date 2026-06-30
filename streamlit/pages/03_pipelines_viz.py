"""Launch and embed the kedro-viz interactive pipeline DAG.

Note on embedding: the iframe URL is resolved by YOUR BROWSER, not by this
server. Forward ports 8501 *and* 4141 and open http://localhost:8501 — then the
default 127.0.0.1 iframe just works. If you reach Streamlit via a hostname, set
KEDRO_VIZ_PUBLIC_URL to a URL your browser can reach (the server binds 0.0.0.0).
"""

import os
import subprocess
import time

import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Pipeline Viz", layout="wide")
st.title("🕸️ Kedro Pipeline Visualisation")

# What the BROWSER embeds (override when not using a localhost port-forward).
PUBLIC_URL = os.getenv("KEDRO_VIZ_PUBLIC_URL", "http://127.0.0.1:4141/")
SERVER_URL = "http://127.0.0.1:4141/"  # server-side liveness probe


def _viz_up() -> bool:
    try:
        return requests.get(SERVER_URL, timeout=2).ok
    except requests.RequestException:
        return False


st.markdown(f"**Open in a new tab:** [{PUBLIC_URL}]({PUBLIC_URL})")

if not _viz_up():
    if st.button("Start kedro-viz server"):
        # Detached so it outlives this script run; binds 0.0.0.0 so a forwarded
        # port or a hostname can both reach it.
        subprocess.Popen(
            ["kedro", "viz", "run", "--no-browser", "--host", "0.0.0.0", "--port", "4141"],
        )
        with st.spinner("Starting kedro-viz on :4141 …"):
            for _ in range(20):
                if _viz_up():
                    break
                time.sleep(1)

if _viz_up():
    st.success("kedro-viz is running on this host's :4141.")
    components.iframe(PUBLIC_URL, height=820)
    st.caption(
        "Blank or *refused* above? The iframe points at **your browser's** "
        "localhost, not this server. Forward port 4141 and open "
        "http://localhost:8501, or set `KEDRO_VIZ_PUBLIC_URL`."
    )
else:
    st.info(
        "Click the button above (or run `kedro viz run --host 0.0.0.0`) then reload."
    )
