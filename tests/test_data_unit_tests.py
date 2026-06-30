"""Tests for the data_unit_tests pipeline."""

from pathlib import Path

import great_expectations as gx
import pandas as pd
from kedro.config import OmegaConfigLoader

from online_shoppers.pipelines.data_unit_tests.nodes import (
    build_expectation_suite,
    validate_raw_data,
)

_CONF = str(Path(__file__).parents[1] / "conf")


def _params() -> dict:
    """The real data_unit_tests contract from conf/base/parameters.yml."""
    return OmegaConfigLoader(conf_source=_CONF)["parameters"]["data_unit_tests"]


def _good_row() -> dict:
    """A single valid raw row carrying all 18 columns the suite checks."""
    return {
        "Administrative": 1,
        "Administrative_Duration": 0.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 10,
        "ProductRelated_Duration": 100.0,
        "BounceRates": 0.02,
        "ExitRates": 0.04,
        "PageValues": 10.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
        "Revenue": False,
    }


def _good_batch() -> pd.DataFrame:
    """A clean batch with a realistic ~20% buyer ratio (inside the gate range)."""
    rows = [_good_row() for _ in range(8)]
    buyer = _good_row()
    buyer["Revenue"] = True
    rows += [buyer, dict(buyer)]  # 2 buyers / 10 rows = 0.20
    return pd.DataFrame(rows)


def test_suite_has_at_least_six_expectations():
    """Brief requires >= 6 data asserts."""
    gx.get_context()  # GX 1.x needs an active context to read suite.expectations
    suite = build_expectation_suite(_params())
    assert len(suite.expectations) >= 6


def test_gate_passes_on_clean_data():
    """A clean batch passes the gate; the validated frame is returned unchanged."""
    df = _good_batch()
    out, results = validate_raw_data(df, _params())
    assert len(out) == 10
    # The results table has one row per expectation, all passing on clean data.
    assert len(results) >= 6
    assert results["success"].all()


def test_gate_fails_on_bad_visitor_type():
    """An out-of-set VisitorType must trip the gate (halt the pipeline)."""
    df = _good_batch()
    df["VisitorType"] = "Robot"  # otherwise-clean batch, only this is wrong
    try:
        validate_raw_data(df, _params())
    except ValueError:
        return  # expected
    raise AssertionError("Gate should have failed on bad VisitorType")
