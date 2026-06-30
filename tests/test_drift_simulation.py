"""Tests for the drift_simulation pipeline nodes."""

import pandas as pd

from online_shoppers.pipelines.drift_simulation.nodes import (
    report_promotion_decision,
    simulate_covariate_drift,
)

GATE = {"min_roc_auc": 0.90, "min_recall_buyer": 0.70}


def test_simulate_covariate_drift_shifts_features():
    df = pd.DataFrame(
        {
            "pagevalues": [10.0] * 100,
            "exitrates": [0.1] * 100,
            "has_page_value": [1] * 100,
            "weekend": [0] * 100,
        }
    )
    out = simulate_covariate_drift(df, {"severity": 0.8, "random_state": 1})
    assert len(out) == len(df)
    assert out["pagevalues"].mean() < df["pagevalues"].mean()  # dominant feature dampened
    assert out["exitrates"].mean() > df["exitrates"].mean()  # rate pushed up
    assert out["has_page_value"].sum() < df["has_page_value"].sum()  # some flipped to 0


def test_simulate_covariate_drift_zero_severity_is_noop_on_pagevalues():
    df = pd.DataFrame({"pagevalues": [10.0] * 50, "weekend": [0] * 50})
    out = simulate_covariate_drift(df, {"severity": 0.0, "random_state": 1})
    assert (out["pagevalues"] == df["pagevalues"]).all()  # *(1-0) leaves it unchanged


def test_promotion_decision_blocks_drift_degraded_model():
    report = report_promotion_decision(
        {"test_roc_auc": 0.85, "test_recall_buyer": 0.03}, GATE
    )
    assert report["would_promote"] is False
    assert report["checks"]["test_recall_buyer"]["passed"] is False


def test_promotion_decision_allows_healthy_model():
    report = report_promotion_decision(
        {"test_roc_auc": 0.92, "test_recall_buyer": 0.77}, GATE
    )
    assert report["would_promote"] is True
