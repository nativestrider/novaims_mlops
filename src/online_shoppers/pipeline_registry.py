"""Project pipelines."""

from __future__ import annotations

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline, pipeline


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
    pipelines = find_pipelines(raise_errors=True)

    # ── FTI composites (Feature / Training / Inference) ──────────────────────
    # This is the feature-store architecture Hopsworks itself recommends: the
    # pipeline that WRITES features to the store is separate from the ones that
    # READ them, so training and inference never re-upload.

    # FEATURE pipeline: validate raw -> engineer MIT features -> WRITE the 4 subject
    # feature groups to Hopsworks. Run only when the data or feature definitions
    # change (it is the slow part: offline materialization).
    pipelines["feature_pipeline"] = pipelines["data_unit_tests"] + pipelines["ingestion"]

    # TRAINING pipeline: READ the Gold Feature View -> clean/one-hot -> split ->
    # select (nested MLflow runs) -> train + gate + register. Run every experiment;
    # no upload, so it is fast and needs no write access to the store. Reads the
    # persisted feature_store_manifest (from the last feature run) for ordering.
    pipelines["training_pipeline"] = (
        pipelines["data_cleaning"]
        + pipelines["data_split"]
        + pipelines["model_selection"]
        + pipelines["model_train"]
    )

    # INFERENCE pipeline: encode a fresh raw batch with the PERSISTED encoder, then
    # score it with the champion (model_predict remapped onto the encoded batch).
    pipelines["inference_pipeline"] = pipelines["preprocessing_batch"] + pipeline(
        pipelines["model_predict"],
        inputs={"X_test": "batch_features"},
    )

    # DRIFT pipeline: the seasonal windows + the Evidently report in one runnable unit,
    # so `kedro run --pipeline=drift_pipeline` is self-contained (data_drift alone needs
    # split_data's windows to already exist).
    pipelines["drift_pipeline"] = pipelines["split_data"] + pipelines["data_drift"]

    # Backward-compatible end-to-end composites (feature + training in one go, incl.
    # the Hopsworks upload) for a from-scratch rebuild.
    pipelines["production_full_train_process"] = (
        pipelines["feature_pipeline"] + pipelines["training_pipeline"]
    )
    pipelines["production_full_prediction_process"] = pipelines["inference_pipeline"]

    # `kedro run` (no --pipeline) runs ONLY the TRAINING pipeline -- reads the store,
    # no re-upload, the common case. Run `feature_pipeline` explicitly when the data
    # changes; the optional model_optimisation / data_drift / inference stay isolated.
    pipelines["__default__"] = pipelines["training_pipeline"]

    return pipelines
