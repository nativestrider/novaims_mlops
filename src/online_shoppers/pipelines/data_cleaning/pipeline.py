"""data_cleaning pipeline definition."""

from __future__ import annotations

from kedro.pipeline import Node, Pipeline

from .nodes import assemble_model_input


def create_pipeline(**kwargs) -> Pipeline:
    """Read the Gold Feature View and encode into a clean model-input frame."""
    return Pipeline(
        [
            Node(
                func=assemble_model_input,
                inputs="feature_store_manifest",   # ingestion output: orders this after the FGs land
                outputs=["model_input_table", "onehot_encoder"],
                name="assemble_model_input_node",
            ),
        ]
    )
