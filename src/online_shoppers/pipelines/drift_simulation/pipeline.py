"""drift_simulation pipeline definition.

X_test (clean) --inject covariate shift--> drifted_batch, then:
  - reuse data_drift's nodes to render the report + table (clean X_test vs drifted) -> the
    report visibly changes, and
  - score the champion on the drifted batch and apply the gate (non-raising) -> the promotion
    decision is BLOCKED.

Run it standalone: ``kedro run --pipeline=drift_simulation``.
"""

from __future__ import annotations

from kedro.pipeline import Node, Pipeline

from online_shoppers.pipelines.data_drift.nodes import (
    build_drift_report,
    build_drift_table,
)

from .nodes import (
    evaluate_under_drift,
    report_promotion_decision,
    simulate_covariate_drift,
)


def create_pipeline(**kwargs) -> Pipeline:
    """Inject drift -> report it -> evaluate the champion -> report the (blocked) promotion."""
    return Pipeline(
        [
            Node(
                func=simulate_covariate_drift,
                inputs=["X_test", "params:drift_simulation"],
                outputs="drifted_batch",
                name="simulate_covariate_drift_node",
            ),
            Node(
                func=build_drift_report,
                inputs=["X_test", "drifted_batch"],  # clean reference vs drifted incoming
                outputs="drift_sim_report",
                name="drift_sim_report_node",
            ),
            Node(
                func=build_drift_table,
                inputs=["X_test", "drifted_batch"],
                outputs="drift_sim_result",
                name="drift_sim_table_node",
            ),
            Node(
                func=evaluate_under_drift,
                inputs=["champion_model_local", "drifted_batch", "y_test"],
                outputs="drift_sim_metrics",
                name="evaluate_under_drift_node",
            ),
            Node(
                func=report_promotion_decision,
                inputs=["drift_sim_metrics", "params:quality_gate"],
                outputs="drift_sim_gate_report",
                name="drift_sim_promotion_decision_node",
            ),
        ]
    )
