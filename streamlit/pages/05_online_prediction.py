"""Online prediction (serving) — send one session to the FastAPI champion and score it live.

This page is a CLIENT of the serving API (the real online path): it POSTs a feature row to
`/predict` and shows the champion's verdict. Start the API first (see the hint if it is down).
"""

import os

import requests
import streamlit as st

st.set_page_config(page_title="Online Prediction", layout="wide")
st.title("🔮 Online Prediction (serving)")

API = st.text_input("Serving API URL", os.getenv("SERVING_URL", "http://127.0.0.1:8000"))

try:
    up = requests.get(f"{API}/ready", timeout=3).ok
except requests.RequestException:
    up = False

if not up:
    st.warning("Serving API not reachable — start it, then reload this page:")
    st.code(
        "# containerised (built image):\n"
        "docker run --rm -p 8000:8000 online-shoppers-serving\n\n"
        "# or locally, from the project root:\n"
        'MODEL_URI="$PWD/data/06_models/champion_model" \\\n'
        'FEATURE_COLUMNS="$PWD/data/06_models/feature_columns.json" \\\n'
        "  .venv/bin/uvicorn app.main:app --app-dir serving --host 0.0.0.0 --port 8000",
        language="bash",
    )
    st.stop()

st.success(f"Serving API ready at {API}")

# Example sessions to prefill the form (the 16 core features the API requires).
EXAMPLES = {
    "High-value buyer": {
        "administrative": 3, "administrative_duration": 90.0,
        "informational": 1, "informational_duration": 30.0,
        "productrelated": 40, "productrelated_duration": 1600.0,
        "total_pages": 44, "total_duration": 1720.0, "avg_duration_per_page": 39.0,
        "product_depth_bin": 3, "bouncerates": 0.005, "exitrates": 0.01,
        "pagevalues": 55.0, "specialday": 0.0, "weekend": 1, "has_page_value": 1,
    },
    "Likely non-buyer": {
        "administrative": 0, "administrative_duration": 0.0,
        "informational": 0, "informational_duration": 0.0,
        "productrelated": 2, "productrelated_duration": 18.0,
        "total_pages": 2, "total_duration": 18.0, "avg_duration_per_page": 9.0,
        "product_depth_bin": 0, "bouncerates": 0.2, "exitrates": 0.2,
        "pagevalues": 0.0, "specialday": 0.0, "weekend": 0, "has_page_value": 0,
    },
}
preset = st.selectbox("Prefill with an example", ["(custom)", *EXAMPLES])
b = EXAMPLES.get(preset, EXAMPLES["High-value buyer"])

with st.form("predict_form"):
    st.caption("Edit any value, then **Predict**. Unlisted one-hot columns default to 0.")
    counts, durations, rates = st.columns(3)
    with counts:
        st.markdown("**Page counts**")
        administrative = st.number_input("administrative", 0, value=int(b["administrative"]))
        informational = st.number_input("informational", 0, value=int(b["informational"]))
        productrelated = st.number_input("productrelated", 0, value=int(b["productrelated"]))
        total_pages = st.number_input("total_pages", 0, value=int(b["total_pages"]))
        product_depth_bin = st.number_input("product_depth_bin", 0, 5, int(b["product_depth_bin"]))
    with durations:
        st.markdown("**Durations (s)**")
        administrative_duration = st.number_input("administrative_duration", 0.0, value=float(b["administrative_duration"]))
        informational_duration = st.number_input("informational_duration", 0.0, value=float(b["informational_duration"]))
        productrelated_duration = st.number_input("productrelated_duration", 0.0, value=float(b["productrelated_duration"]))
        total_duration = st.number_input("total_duration", 0.0, value=float(b["total_duration"]))
        avg_duration_per_page = st.number_input("avg_duration_per_page", 0.0, value=float(b["avg_duration_per_page"]))
    with rates:
        st.markdown("**Rates & context**")
        bouncerates = st.number_input("bouncerates", 0.0, 1.0, float(b["bouncerates"]), format="%.3f")
        exitrates = st.number_input("exitrates", 0.0, 1.0, float(b["exitrates"]), format="%.3f")
        pagevalues = st.number_input("pagevalues", 0.0, value=float(b["pagevalues"]))
        specialday = st.number_input("specialday", 0.0, 1.0, float(b["specialday"]))
        weekend = st.selectbox("weekend", [0, 1], index=int(b["weekend"]))
        has_page_value = st.selectbox("has_page_value", [0, 1], index=int(b["has_page_value"]))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    row = {
        "administrative": administrative, "administrative_duration": administrative_duration,
        "informational": informational, "informational_duration": informational_duration,
        "productrelated": productrelated, "productrelated_duration": productrelated_duration,
        "total_pages": total_pages, "total_duration": total_duration,
        "avg_duration_per_page": avg_duration_per_page, "product_depth_bin": product_depth_bin,
        "bouncerates": bouncerates, "exitrates": exitrates, "pagevalues": pagevalues,
        "specialday": specialday, "weekend": weekend, "has_page_value": has_page_value,
    }
    try:
        resp = requests.post(f"{API}/predict", json={"rows": [row]}, timeout=10)
    except requests.RequestException as exc:
        st.error(f"Request failed: {exc}")
        st.stop()
    if resp.ok:
        p = resp.json()["predictions"][0]
        prob = p["buyer_probability"]
        verdict = "BUYER 🛒" if p["predicted_revenue"] == 1 else "non-buyer"
        st.metric("Prediction", verdict, f"P(buyer) = {prob:.1%}")
        st.progress(min(max(prob, 0.0), 1.0))
        with st.expander("Request / response"):
            st.json({"sent": row, "received": p})
    else:
        st.error(f"HTTP {resp.status_code}: {resp.text}")
