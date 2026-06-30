"""Prefect orchestration over the Kedro pipelines (Week-5 orchestration pattern).

Kedro already orchestrates nodes *within* a pipeline; Prefect orchestrates the
pipelines *between each other* on a schedule or a trigger -- the production layer
the brief asks about. Each Prefect task wraps one Kedro pipeline run; the flows
compose them into the two production processes plus a drift-triggered retrain
loop (which closes the REPORT's "wire drift into a retraining trigger" gap).

Run a flow directly:
    python prefect_flows.py                       # full train + inference
    python -c "import prefect_flows as f; f.flow_full_train()"

Or serve/schedule it with a Prefect worker (see README).
"""

from __future__ import annotations

import pandas as pd
from prefect import flow, get_run_logger, task

from online_shoppers.run_kedro_pipeline import PROJECT_PATH, run_pipeline

DRIFT_SHARE_THRESHOLD = 0.40  # retrain if > 40% of feature columns drift


@task(retries=1, retry_delay_seconds=10)
def run_kedro_task(pipeline_name: str) -> None:
    """Run one Kedro pipeline as a Prefect task (retried once on failure)."""
    logger = get_run_logger()
    logger.info("Running Kedro pipeline: %s", pipeline_name)
    run_pipeline(pipeline_name)
    logger.info("Kedro pipeline finished: %s", pipeline_name)


@flow(name="Data Unit Tests Gate")
def flow_data_unit_tests() -> None:
    run_kedro_task("data_unit_tests")


@flow(name="Full Training Process")
def flow_full_train() -> None:
    run_kedro_task("production_full_train_process")


@flow(name="Full Inference Process")
def flow_inference() -> None:
    run_kedro_task("production_full_prediction_process")


@flow(name="Retrain on Drift")
def flow_retrain_on_drift() -> None:
    """Run the drift check; retrain only if the drift share crosses the threshold.

    Reads the per-column ``drift_result.csv`` the data_drift pipeline emits and
    triggers ``flow_full_train`` when too many features have drifted -- the
    automated retraining trigger the report proposes as future work.
    """
    logger = get_run_logger()
    run_kedro_task("data_drift")

    drift_csv = PROJECT_PATH / "data" / "08_reporting" / "drift_result.csv"
    share = pd.read_csv(drift_csv)["drifted"].mean()
    logger.info("Drift share = %.2f (threshold %.2f)", share, DRIFT_SHARE_THRESHOLD)
    if share > DRIFT_SHARE_THRESHOLD:
        logger.warning("Drift over threshold -> retraining the champion.")
        flow_full_train()
    else:
        logger.info("Drift within tolerance -> no retrain.")


@flow(name="Online Shoppers Orchestration")
def full_pipeline() -> None:
    """End-to-end: train the champion, then score a fresh batch."""
    flow_full_train()
    flow_inference()


if __name__ == "__main__":
    full_pipeline()
