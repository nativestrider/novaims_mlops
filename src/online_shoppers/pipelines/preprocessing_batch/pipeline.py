"""preprocessing_batch pipeline definition.

Raw batch -> engineered features -> encoded with the PERSISTED training encoder
-> aligned to the trained schema. Reuses ``engineer_features`` from ingestion so
train and batch share one feature-engineering codebase.
"""

from __future__ import annotations

from kedro.pipeline import Node, Pipeline

from online_shoppers.pipelines.ingestion.nodes import engineer_features

from .nodes import apply_batch_encoder


def create_pipeline(**kwargs) -> Pipeline:
    """Preprocess a fresh raw batch for inference with the persisted encoder."""
    return Pipeline(
        [
            Node(
                func=engineer_features,
                inputs="raw_batch",
                outputs="batch_featured",
                name="engineer_batch_features_node",
            ),
            Node(
                func=apply_batch_encoder,
                inputs=["batch_featured", "onehot_encoder", "feature_columns"],
                outputs="batch_features",
                name="apply_batch_encoder_node",
            ),
        ]
    )
