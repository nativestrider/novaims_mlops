"""Orchestration / pipeline tests (req #6).

The brief requires modular pipelines that run *separately* and a working
__default__ chain. These tests assert the registry exposes every named
pipeline, that each is an independently constructable Pipeline object, and that
a representative pipeline (data_drift) wires its nodes into a runnable DAG. This
is the "at least one pipeline test" plus the orchestration contract.
"""

from kedro.pipeline import Pipeline

from online_shoppers.pipeline_registry import register_pipelines

# The REQUIRED modular pipelines the project is built from (brief's diagram).
REQUIRED_PIPELINES = {
    "data_unit_tests",
    "ingestion",
    "split_data",
    "data_cleaning",
    "data_split",
    "model_selection",
    "model_train",
    "model_predict",
    "data_drift",
}

# Optional creative extension (Optuna HPO); isolated, not in the default chain.
STRETCH_PIPELINES = {"model_optimisation"}

# Batch-inference preprocessing + the two named production composites
# (full train / full prediction process).
CLASS_PATTERN_PIPELINES = {
    "preprocessing_batch",
    "production_full_train_process",
    "production_full_prediction_process",
}

EXPECTED_PIPELINES = REQUIRED_PIPELINES | STRETCH_PIPELINES | CLASS_PATTERN_PIPELINES


def test_class_pattern_pipelines_registered():
    """The train/batch composites and batch preprocessing are registered."""
    pipelines = register_pipelines()
    assert CLASS_PATTERN_PIPELINES <= set(pipelines)


def test_all_required_pipelines_registered():
    """Every required modular pipeline is discoverable and runnable on its own."""
    pipelines = register_pipelines()
    missing = REQUIRED_PIPELINES - set(pipelines)
    assert not missing, f"Missing pipelines: {missing}"


def test_stretch_pipeline_registered():
    """The Optuna HPO extension is registered as an independent pipeline."""
    pipelines = register_pipelines()
    assert STRETCH_PIPELINES <= set(pipelines)


def test_default_pipeline_is_the_full_chain():
    """__default__ exists and aggregates the named pipelines (full kedro run)."""
    pipelines = register_pipelines()
    assert "__default__" in pipelines
    assert isinstance(pipelines["__default__"], Pipeline)
    assert len(pipelines["__default__"].nodes) > 0


def test_each_pipeline_is_independently_constructable():
    """Each named pipeline is a Pipeline with at least one node (separately runnable)."""
    pipelines = register_pipelines()
    for name in EXPECTED_PIPELINES:
        pipe = pipelines[name]
        assert isinstance(pipe, Pipeline), f"{name} is not a Pipeline"
        assert len(pipe.nodes) >= 1, f"{name} has no nodes"


def test_drift_windows_wired():
    """split_data produces the seasonal windows that data_drift consumes."""
    pipelines = register_pipelines()
    windows = {"drift_reference", "drift_current"}
    assert windows <= set(pipelines["split_data"].outputs())
    drift = pipelines["data_drift"]
    node_names = {n.name for n in drift.nodes}
    assert {"build_drift_report_node", "build_drift_table_node"} <= node_names
    assert windows <= set(drift.inputs())
