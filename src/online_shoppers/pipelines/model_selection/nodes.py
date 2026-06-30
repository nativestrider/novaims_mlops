"""Nodes for the model_selection pipeline.

Cross-validates the candidate models on the TRAINING set only and selects the
champion by the metric in ``params:model_selection.scoring`` -- **F1 of the buyer
class** (the imbalanced ~15.5%-buyer target makes accuracy meaningless; F1 balances
catching buyers with not over-flagging). Every estimator uses
``class_weight='balanced'`` so the minority (buyer) class is not ignored.

The test set is NOT touched here -- CV on train is the validation mechanism.
This node outputs only the champion's *name + config* (a small dict), not a
fitted model, so model_train can do the final fit with a scaler that is fit on
train data alone (no leakage).
"""

from __future__ import annotations

import logging

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Continuous numerics to scale; one-hot dummies + binary flags pass through. Shared
# by selection (CV) and model_train so both evaluate the SAME estimator pipeline.
NUMERIC_TO_SCALE = [
    "administrative", "administrative_duration", "informational", "informational_duration",
    "productrelated", "productrelated_duration", "bouncerates", "exitrates", "pagevalues",
    "specialday", "total_pages", "total_duration", "avg_duration_per_page", "product_depth_bin",
]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale only the continuous numerics present in X; pass the rest through."""
    present = [c for c in NUMERIC_TO_SCALE if c in X.columns]
    ct = ColumnTransformer(
        [("num", StandardScaler(), present)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct


def build_pipeline(name: str, candidates: dict, selection: dict, X: pd.DataFrame) -> SkPipeline:
    """Preprocessor + candidate estimator -- the exact pipeline used for CV AND final fit."""
    return SkPipeline(
        [("pre", build_preprocessor(X)), ("model", build_candidate(name, candidates, selection))]
    )


def build_candidate(name: str, candidates: dict, selection: dict):
    """Instantiate a candidate estimator from params (shared with model_train).

    GradientBoosting has no ``class_weight`` arg, so for it imbalance is handled
    only through the F1 selection metric (no synthetic resampling).
    """
    rs = selection["random_state"]
    cw = selection["class_weight"]
    cfg = candidates[name]

    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=cfg["max_iter"], C=cfg["C"], class_weight=cw, random_state=rs
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            class_weight=cw,
            random_state=rs,
            n_jobs=-1,
        )
    if name == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            random_state=rs,
        )
    raise ValueError(f"Unknown candidate: {name}")


def select_champion(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidates: dict,
    selection: dict,
) -> dict:
    """Cross-validate candidates on train; return the champion config (by F1).

    Returns:
        ``{"name": <champion>, "cv_scores": {...}, "best_score": float}``.
    """
    cv = StratifiedKFold(
        n_splits=selection["cv_folds"],
        shuffle=True,
        random_state=selection["random_state"],
    )

    cv_scores: dict[str, float] = {}
    for name, cfg in candidates.items():
        # CV the FULL pipeline (scaler + model), identical to model_train's final fit,
        # so selection and training evaluate the same estimator (no scaling mismatch).
        model = build_pipeline(name, candidates, selection, X_train)
        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring=selection["scoring"], n_jobs=-1
        )
        cv_scores[name] = float(scores.mean())
        logger.info(
            "CV %s: %s = %.4f (+/- %.4f)",
            name,
            selection["scoring"],
            scores.mean(),
            scores.std(),
        )
        # One nested MLflow run per candidate so the UI shows the full
        # comparison tree under the pipeline's parent run (kedro-mlflow opens
        # it; conf/base/mlflow.yml sets run.nested=True). We log the candidate's
        # params and its CV score (F1) -- not a fit on the test set, which would
        # leak; cross_val_score on train is the honest comparison metric.
        with mlflow.start_run(nested=True, run_name=f"candidate_{name}"):
            mlflow.set_tag("stage", "model_selection")
            mlflow.log_params({f"{name}.{k}": v for k, v in cfg.items()})
            mlflow.log_metric(f"cv_{selection['scoring']}_mean", float(scores.mean()))
            mlflow.log_metric(f"cv_{selection['scoring']}_std", float(scores.std()))

    champion = max(cv_scores, key=cv_scores.get)
    logger.info(
        "Champion = %s (%s = %.4f)",
        champion,
        selection["scoring"],
        cv_scores[champion],
    )
    return {
        "name": champion,
        "cv_scores": cv_scores,
        "best_score": cv_scores[champion],
    }
