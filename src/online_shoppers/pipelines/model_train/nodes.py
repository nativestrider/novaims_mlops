"""Nodes for the model_train pipeline (reqs #2 MLflow + #3 metrics & SHAP).

Final fit of the champion selected by model_selection, using the SAME pipeline that
selection cross-validated (a ColumnTransformer that scales only the continuous
numerics -- fit on TRAIN only, no leakage -- with one-hot dummies + binary flags
passed through). The sealed test set is evaluated ONCE; the selection metric is F1
(see parameters.yml). SHAP explains the champion (req #3).

Gating: ``train_champion`` returns the fitted pipeline to a MEMORY dataset; only
**after** ``enforce_quality_gate`` passes do ``register_champion`` (MLflow registry)
and ``export_portable_model`` (portable dir) persist it -- so an under-threshold model
is never registered or shipped.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")  # headless: no display in the Kedro run
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline as SkPipeline

from online_shoppers.pipelines.model_selection.nodes import build_pipeline

logger = logging.getLogger(__name__)

# Tree SHAP returns a 3-D array (samples, features, classes) for classifiers.
_SHAP_NDIM_PER_CLASS = 3


def train_champion(  # noqa: PLR0913 -- Kedro node: each arg is a catalog input
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    champion_config: dict,
    candidates: dict,
    selection: dict,
) -> tuple[SkPipeline, dict]:
    """Fit the champion pipeline (scaler train-only) and evaluate on the sealed test set.

    Returns ``(fitted_pipeline, metrics_dict)``. The pipeline goes to a MEMORY dataset;
    registration/export are deferred to gated nodes.
    """
    name = champion_config["name"]
    y_train = np.ravel(y_train)
    y_test = np.ravel(y_test)

    pipe = build_pipeline(name, candidates, selection, X_train)  # same pipeline as CV
    mlflow.sklearn.autolog(log_models=False, silent=True)
    pipe.fit(X_train, y_train)

    # Evaluate ONCE on the sealed test set.
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = pipe.predict(X_test)
    metrics = {
        "champion": name,
        "cv_f1": champion_config["best_score"],  # CV score of the selection metric (F1)
        "test_roc_auc": float(roc_auc_score(y_test, proba)),
        "test_f1_buyer": float(f1_score(y_test, pred)),
        "test_precision_buyer": float(precision_score(y_test, pred)),
        "test_recall_buyer": float(recall_score(y_test, pred)),
        "test_accuracy": float(accuracy_score(y_test, pred)),
    }
    mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
    logger.info(
        "Champion %s -> test ROC-AUC=%.4f, F1(buyer)=%.4f, recall(buyer)=%.4f",
        name,
        metrics["test_roc_auc"],
        metrics["test_f1_buyer"],
        metrics["test_recall_buyer"],
    )
    return pipe, metrics


def enforce_quality_gate(metrics: dict, quality_gate: dict) -> dict:
    """Assert the champion clears the pre-registered targets (pre-registered QA gate).

    Halts the pipeline (raises) if the sealed-test ROC-AUC or buyer recall fall below the
    success criteria fixed before modelling, so a degraded model can never be registered
    or shipped. Returns a small pass/fail report for tracking.
    """
    checks = {
        "test_roc_auc": (metrics["test_roc_auc"], quality_gate["min_roc_auc"]),
        "test_recall_buyer": (
            metrics["test_recall_buyer"],
            quality_gate["min_recall_buyer"],
        ),
    }
    report = {
        "passed": all(value >= threshold for value, threshold in checks.values()),
        "checks": {
            name: {"value": value, "min": threshold, "passed": value >= threshold}
            for name, (value, threshold) in checks.items()
        },
    }
    if not report["passed"]:
        failed = [n for n, c in report["checks"].items() if not c["passed"]]
        raise ValueError(
            f"Model quality gate FAILED on {failed}: {report['checks']}. "
            "Champion is below the pre-registered targets; not promoting."
        )
    logger.info("Model quality gate PASSED: %s", report["checks"])
    return report


def register_champion(pipe: SkPipeline, quality_gate_report: dict) -> SkPipeline:
    """Register the champion as an MLflow model version -- ONLY after the gate passes.

    ``quality_gate_report`` is an input purely to force the dependency: Kedro saves this
    node's output (the registry-backed ``champion_model`` dataset) only once the gate has
    run and passed, so an under-threshold model is never registered.
    """
    return pipe


def export_portable_model(pipe: SkPipeline, quality_gate_report: dict) -> SkPipeline:
    """Write the champion to a portable local MLflow model dir -- ONLY after the gate.

    ``quality_gate_report`` forces the dependency (gated like registration). The dir has no
    absolute paths, so serving / any clone can ``mlflow.sklearn.load_model(<dir>)``.
    """
    return pipe


def export_feature_columns(X_train: pd.DataFrame) -> dict:
    """Persist the exact trained feature schema (RAW input columns) for the serving API.

    The pipeline preprocesses internally, so the API validates/reorders incoming rows
    against these raw columns instead of hardcoding names that could drift.
    """
    return {"feature_columns": list(X_train.columns)}


def explain_champion(
    pipe: SkPipeline, X_train: pd.DataFrame, quality_gate_report: dict
) -> plt.Figure:
    """Produce a SHAP summary plot for the champion (req #3 explainability).

    Picks the explainer that matches the champion family (TreeExplainer for trees,
    LinearExplainer for logistic regression). SHAP runs on the PREPROCESSED feature space
    (the model's own input), with column names preserved so the plot is labelled.
    ``quality_gate_report`` is an unused input that forces this to run only after the gate
    passes, so no explainability artifact is produced for a rejected model.
    """
    model = pipe.named_steps["model"]
    pre = pipe.named_steps["pre"]
    X_t = pre.transform(X_train)  # DataFrame (set_output="pandas"), names preserved
    sample = X_t.sample(min(1000, len(X_t)), random_state=42)

    model_name = model.__class__.__name__
    if model_name in ("RandomForestClassifier", "GradientBoostingClassifier"):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif getattr(shap_values, "ndim", 2) == _SHAP_NDIM_PER_CLASS:
            shap_values = shap_values[:, :, 1]
    elif model_name == "LogisticRegression":
        explainer = shap.LinearExplainer(model, sample)
        shap_values = explainer.shap_values(sample)
    else:  # safety net for any future candidate
        explainer = shap.Explainer(model.predict, sample)
        shap_values = explainer(sample).values

    fig = plt.figure()
    shap.summary_plot(shap_values, sample, show=False)
    plt.title(f"SHAP summary — {model_name} (buyer class)")
    plt.tight_layout()
    logger.info("SHAP summary plot generated for %s.", model_name)
    return fig


def permutation_importance_plot(
    pipe: SkPipeline, X_test: pd.DataFrame, y_test: pd.Series, quality_gate_report: dict
) -> plt.Figure:
    """Permutation importance of the champion on the sealed test set (model governance).

    Model-agnostic, GLOBAL importance: how much test F1 drops when each model-input feature
    (the one-hot encoded columns) is shuffled. Complements the tree/SHAP view and is the
    importance the week-6/7 governance lecture recommends using to enrich the data-quality
    tests (tightest expectations on the top features). ``quality_gate_report`` is an unused
    input that gates this behind the quality gate (no artifact for a rejected model).
    """
    y_test = np.ravel(y_test)
    r = permutation_importance(
        pipe, X_test, y_test, scoring="f1", n_repeats=20, random_state=42, n_jobs=-1
    )
    order = r.importances_mean.argsort()[::-1][:15]  # top 15
    names = X_test.columns[order]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(range(len(names)), r.importances_mean[order], xerr=r.importances_std[order],
            color="#2a7f62")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Mean F1 drop when the feature is shuffled (± std)")
    ax.set_title("Permutation importance — champion (test set)")
    fig.tight_layout()
    logger.info("Permutation importance computed (top feature: %s).", names[0])
    return fig


def explain_local(
    pipe: SkPipeline, X_test: pd.DataFrame, quality_gate_report: dict
) -> plt.Figure:
    """Local SHAP explanation for ONE session (the 'local' view of model governance).

    Picks the most confident predicted buyer in the test set and renders a SHAP waterfall:
    how each feature pushed that single prediction from the base rate to its score. This is
    the per-instance counterpart to the global SHAP summary. ``quality_gate_report`` is an
    unused input that gates this behind the quality gate.
    """
    model = pipe.named_steps["model"]
    pre = pipe.named_steps["pre"]
    X_t = pre.transform(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    i = int(np.argmax(proba))  # clearest predicted buyer -> a legible example

    if model.__class__.__name__ in ("RandomForestClassifier", "GradientBoostingClassifier"):
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_t)
    sv = explainer(X_t.iloc[[i]])
    one = sv[0, :, 1] if sv.values.ndim == _SHAP_NDIM_PER_CLASS else sv[0]

    shap.plots.waterfall(one, max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle(f"SHAP local — session #{i} (P(buyer)={proba[i]:.2f})")
    fig.tight_layout()
    logger.info("SHAP local explanation generated for session #%d.", i)
    return fig
