"""ingestion pipeline definition.

Engineer MIT features -> promote the four subject feature groups to Hopsworks.
Reads the gated ``online_shoppers_validated`` (from ``data_unit_tests``); the whole
dataset is ingested (no hold-out). ``ingested_data`` is the engineered frame, used
both as the write source and by ``split_data`` for the seasonal drift windows.
"""

from __future__ import annotations

from kedro.pipeline import Node, Pipeline

from .nodes import engineer_features, write_feature_groups


def create_pipeline(**kwargs) -> Pipeline:
    """engineer MIT features -> promote the 4 subject feature groups to Hopsworks."""
    return Pipeline(
        [
            Node(
                func=engineer_features,
                inputs="online_shoppers_validated",
                outputs="ingested_data",
                name="engineer_features_node",
            ),
            Node(
                func=write_feature_groups,
                inputs=["ingested_data", "params:ingestion"],
                outputs="feature_store_manifest",
                name="write_feature_groups_node",
            ),
        ]
    )
