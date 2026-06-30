"""split_data pipeline definition: ingested features -> seasonal drift windows."""

from __future__ import annotations

from kedro.pipeline import Node, Pipeline

from .nodes import split_seasonal


def create_pipeline(**kwargs) -> Pipeline:
    """Split ingested features into reference (low season) vs current (holiday)."""
    return Pipeline(
        [
            Node(
                func=split_seasonal,
                inputs="ingested_data",
                outputs=["drift_reference", "drift_current"],
                name="split_seasonal_node",
            ),
        ]
    )
