"""Serving API tests (FastAPI TestClient) — the online path was only checked by hand before.

Requires the portable champion model on disk (committed at data/06_models/champion_model);
skips cleanly if it is absent (e.g. a checkout before the first training run).
"""

import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "06_models" / "champion_model"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "MLmodel").exists(), reason="champion model not built yet"
)

# main.py reads MODEL_URI / FEATURE_COLUMNS at import time, so set them first.
os.environ["MODEL_URI"] = str(MODEL_DIR)
os.environ["FEATURE_COLUMNS"] = str(ROOT / "data" / "06_models" / "feature_columns.json")
sys.path.insert(0, str(ROOT / "serving"))

_CORE_ROW = {
    "administrative": 3, "administrative_duration": 90.0, "informational": 1,
    "informational_duration": 30.0, "productrelated": 40, "productrelated_duration": 1600.0,
    "total_pages": 44, "total_duration": 1720.0, "avg_duration_per_page": 39.0,
    "product_depth_bin": 3, "bouncerates": 0.005, "exitrates": 0.01, "pagevalues": 55.0,
    "specialday": 0.0, "weekend": 1, "has_page_value": 1,
}


@pytest.fixture(scope="module")
def client():
    from app.main import app
    from fastapi.testclient import TestClient

    with TestClient(app) as c:  # context manager runs the lifespan (loads the model)
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "alive"}


def test_ready_returns_schema(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert isinstance(r.json()["feature_columns"], list)


def test_predict_valid_row(client):
    r = client.post("/predict", json={"rows": [_CORE_ROW]})
    assert r.status_code == 200
    pred = r.json()["predictions"][0]
    assert pred["predicted_revenue"] in (0, 1)
    assert 0.0 <= pred["buyer_probability"] <= 1.0


def test_predict_missing_core_feature_is_422(client):
    r = client.post("/predict", json={"rows": [{"pagevalues": 12.0}]})
    assert r.status_code == 422


def test_predict_unknown_column_is_422(client):
    bad = {**_CORE_ROW, "not_a_feature": 1.0}
    assert client.post("/predict", json={"rows": [bad]}).status_code == 422
