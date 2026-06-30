"""Nodes for the drift_simulation pipeline (a what-if test, not production monitoring).

Inject a controlled COVARIATE shift into the sealed test inputs, then prove two things in
one ``kedro run --pipeline=drift_simulation``:
  1. the drift report changes -- Evidently flags the shifted columns (vs ``data_drift``'s
     mild seasonal drift), and
  2. the champion degrades below the quality gate -- so the promotion decision is BLOCKED.

The shift moves the high-signal continuous features and dampens ``pagevalues`` (the model's
dominant feature) so performance falls; ``severity`` in [0, 1] is the dial. Deterministic via
``random_state`` for a reproducible demo. The real ``data_drift``/``model_train`` pipelines are
untouched -- this reuses their nodes (``build_drift_report``/``build_drift_table``, the gate
logic) on perturbed data.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def simulate_covariate_drift(reference: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Return a copy of ``reference`` with an injected covariate shift (severity in [0, 1]).

    Keeps the same rows/index (so labels still align for evaluation); only the feature
    distributions move. ``pagevalues`` is dampened toward zero so the model loses its main
    signal, while rate features and durations are nudged so several columns drift.
    """
    sev = float(params.get("severity", 0.85))
    rng = np.random.default_rng(params.get("random_state", 42))
    df = reference.copy()
    cols = {c.lower(): c for c in df.columns}  # case-insensitive lookup

    def col(name: str) -> str | None:
        return cols.get(name)

    # Rate features: push up (bounded). Durations: inflate. -> covariate shift on numerics.
    for rate in ("exitrates", "bouncerates"):
        if col(rate):
            df[col(rate)] = (df[col(rate)] + 0.03 * sev).clip(0, 1)
    for dur in ("productrelated_duration", "total_duration", "administrative_duration"):
        if col(dur):
            df[col(dur)] = df[col(dur)] * (1 + sev)
    # Dampen the dominant feature -> the model loses its buying signal (degrades recall).
    if col("pagevalues"):
        df[col("pagevalues")] = df[col("pagevalues")] * (1 - sev)
    if col("has_page_value"):
        flip = rng.random(len(df)) < sev
        df.loc[flip, col("has_page_value")] = 0

    logger.info("Injected covariate drift: %d rows, severity=%.2f.", len(df), sev)
    return df


def evaluate_under_drift(
    champion_model, drifted_batch: pd.DataFrame, y_test: pd.Series
) -> dict:
    """Score the EXISTING champion on the drifted batch (same labels as the clean test)."""
    y = np.ravel(y_test)
    proba = champion_model.predict_proba(drifted_batch)[:, 1]
    pred = champion_model.predict(drifted_batch)
    metrics = {
        "test_roc_auc": float(roc_auc_score(y, proba)),
        "test_recall_buyer": float(recall_score(y, pred)),
        "test_f1_buyer": float(f1_score(y, pred)),
        "test_precision_buyer": float(precision_score(y, pred)),
        "test_accuracy": float(accuracy_score(y, pred)),
    }
    logger.info(
        "Champion under drift: ROC-AUC=%.4f, recall(buyer)=%.4f, F1=%.4f",
        metrics["test_roc_auc"],
        metrics["test_recall_buyer"],
        metrics["test_f1_buyer"],
    )
    return metrics


def report_promotion_decision(metrics: dict, quality_gate: dict) -> dict:
    """Apply the SAME quality gate, but report the decision instead of raising.

    A real ``model_train`` run would halt here; in the simulation we want the pipeline to
    finish and show ``would_promote = False``, proving the gate blocks a drift-degraded model.
    """
    checks = {
        "test_roc_auc": (metrics["test_roc_auc"], quality_gate["min_roc_auc"]),
        "test_recall_buyer": (metrics["test_recall_buyer"], quality_gate["min_recall_buyer"]),
    }
    report = {
        "would_promote": all(v >= t for v, t in checks.values()),
        "checks": {
            n: {"value": v, "min": t, "passed": v >= t} for n, (v, t) in checks.items()
        },
    }
    verdict = "PROMOTE" if report["would_promote"] else "BLOCKED — champion NOT promoted"
    logger.warning("Drift-simulation promotion decision: %s | %s", verdict, report["checks"])
    return report
