"""Tests for the Week-3 model-quality assertion gate (req #6 + QA gate)."""

import pytest

from online_shoppers.pipelines.model_train.nodes import enforce_quality_gate

GATE = {"min_roc_auc": 0.90, "min_recall_buyer": 0.70}


def _metrics(roc_auc: float = 0.93, recall: float = 0.73) -> dict:
    return {"test_roc_auc": roc_auc, "test_recall_buyer": recall}


def test_gate_passes_when_targets_met():
    """A champion at/above both targets passes and reports it."""
    report = enforce_quality_gate(_metrics(), GATE)
    assert report["passed"] is True
    assert report["checks"]["test_roc_auc"]["passed"] is True
    assert report["checks"]["test_recall_buyer"]["passed"] is True


def test_gate_passes_exactly_on_threshold():
    """Thresholds are inclusive (>=), so meeting them exactly passes."""
    report = enforce_quality_gate(_metrics(roc_auc=0.90, recall=0.70), GATE)
    assert report["passed"] is True


def test_gate_fails_on_low_roc_auc():
    """A sub-target ROC-AUC halts the pipeline."""
    with pytest.raises(ValueError, match="quality gate FAILED"):
        enforce_quality_gate(_metrics(roc_auc=0.85), GATE)


def test_gate_fails_on_low_recall():
    """A sub-target buyer recall halts the pipeline."""
    with pytest.raises(ValueError, match="quality gate FAILED"):
        enforce_quality_gate(_metrics(recall=0.60), GATE)
