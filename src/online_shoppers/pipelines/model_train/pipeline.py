"""model_train pipeline definition.

train -> evaluate -> GATE -> (register + export) so neither the MLflow registry nor the
portable model dir ever receives an under-threshold champion: ``register_champion`` and
``export_portable_model`` both depend on ``quality_gate_report``. ``champion_pipe`` is an
in-memory hand-off (no catalog entry) -- only the gated nodes persist the model.
"""

from __future__ import annotations

from kedro.pipeline import Node, Pipeline

from .nodes import (
    enforce_quality_gate,
    explain_champion,
    explain_local,
    export_feature_columns,
    export_portable_model,
    permutation_importance_plot,
    register_champion,
    train_champion,
)


def create_pipeline(**kwargs) -> Pipeline:
    """Fit champion, eval on sealed test, gate, then register + export (gated) + SHAP."""
    return Pipeline(
        [
            Node(
                func=train_champion,
                inputs=[
                    "X_train",
                    "X_test",
                    "y_train",
                    "y_test",
                    "champion_config",
                    "params:candidates",
                    "params:model_selection",
                ],
                outputs=["champion_pipe", "champion_metrics"],  # champion_pipe = MemoryDataset
                name="train_champion_node",
            ),
            Node(
                func=enforce_quality_gate,
                inputs=["champion_metrics", "params:quality_gate"],
                outputs="quality_gate_report",
                name="quality_gate_node",
            ),
            Node(
                func=register_champion,
                # gate report forces registration AFTER the gate passes
                inputs=["champion_pipe", "quality_gate_report"],
                outputs="champion_model",
                name="register_champion_node",
            ),
            Node(
                func=export_portable_model,
                # gate report forces export AFTER the gate passes
                inputs=["champion_pipe", "quality_gate_report"],
                outputs="champion_model_local",
                name="export_portable_model_node",
            ),
            Node(
                func=explain_champion,
                # quality_gate_report gates explainability behind the gate (no artifact
                # for a rejected model), like register/export.
                inputs=["champion_pipe", "X_train", "quality_gate_report"],
                outputs="shap_summary_plot",
                name="explain_champion_node",
            ),
            Node(
                func=permutation_importance_plot,
                inputs=["champion_pipe", "X_test", "y_test", "quality_gate_report"],
                outputs="permutation_importance_plot",
                name="permutation_importance_node",
            ),
            Node(
                func=explain_local,
                inputs=["champion_pipe", "X_test", "quality_gate_report"],
                outputs="shap_local_plot",
                name="explain_local_node",
            ),
            Node(
                func=export_feature_columns,
                inputs="X_train",
                outputs="feature_columns",
                name="export_feature_columns_node",
            ),
        ]
    )
