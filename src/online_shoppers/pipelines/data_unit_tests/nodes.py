"""Nodes for the data_unit_tests pipeline.

Ephemeral GX context -> ExpectationSuite -> ValidationDefinition -> gate node.
Expectations are derived from the EDA of the raw Online Shoppers data, not
guessed: see the value sets / ranges below.
"""

from __future__ import annotations

import logging

import great_expectations as gx
import pandas as pd

logger = logging.getLogger(__name__)

# The data contract (valid value sets, ranges, required columns) lives in
# conf/base/parameters.yml -> data_unit_tests; build_expectation_suite turns it
# into GX expectations.


def build_expectation_suite(params: dict) -> gx.ExpectationSuite:
    """Build the Online Shoppers expectation suite from the data contract.

    ``params`` is the ``data_unit_tests`` block of parameters.yml (value sets,
    ranges, required columns). Each expectation encodes a contract learned from
    the EDA; if any breaks on a future batch, the gate node halts the pipeline.
    """
    suite = gx.ExpectationSuite(name="online_shoppers_quality_v1")

    expectations = [
        # Column presence: every column the pipeline relies on must exist
        # (a schema change upstream fails fast instead of silently later).
        gx.expectations.ExpectTableColumnsToMatchSet(
            column_set=params["required_columns"], exact_match=False
        ),
        # Buyer-ratio sanity range: the imbalanced target stays near its base
        # rate (a wild swing signals a broken/biased batch).
        gx.expectations.ExpectColumnMeanToBeBetween(
            column="Revenue",
            min_value=params["buyer_ratio"]["min"],
            max_value=params["buyer_ratio"]["max"],
        ),
        # Target invariants (fixed by the type, not tunable): only the two
        # boolean values, and never missing.
        gx.expectations.ExpectColumnDistinctValuesToBeInSet(
            column="Revenue", value_set=[True, False, "True", "False"]
        ),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="Revenue"),
        # Closed category sets (from the contract).
        gx.expectations.ExpectColumnDistinctValuesToBeInSet(
            column="VisitorType", value_set=params["valid_visitor_types"]
        ),
        gx.expectations.ExpectColumnDistinctValuesToBeInSet(
            column="Month", value_set=params["valid_months"]
        ),
        # SpecialDay is a closed code (closeness to a special day), not a free float.
        gx.expectations.ExpectColumnDistinctValuesToBeInSet(
            column="SpecialDay", value_set=params["valid_special_days"]
        ),
    ]
    # Numeric range checks (one per entry in the contract's ``ranges``).
    for column, bounds in params["ranges"].items():
        expectations.append(
            gx.expectations.ExpectColumnValuesToBeBetween(
                column=column,
                min_value=bounds.get("min"),
                max_value=bounds.get("max"),
            )
        )

    for expectation in expectations:
        suite.add_expectation(expectation)

    logger.info("Built suite with %d expectations.", len(expectations))
    return suite


def results_to_table(results) -> pd.DataFrame:
    """Flatten GX validation results into a tidy per-expectation table.

    A reporting artifact (``data_tests.csv``) the Streamlit app renders and the
    report can cite -- one row per expectation with its pass/fail and observed
    value.
    """
    result_dict = (
        results.to_json_dict() if hasattr(results, "to_json_dict") else results
    )
    rows = []
    for r in result_dict.get("results", []):
        cfg = r.get("expectation_config", {})
        res = r.get("result", {})
        rows.append(
            {
                "success": r.get("success"),
                "expectation": cfg.get("type", ""),
                "column": cfg.get("kwargs", {}).get("column", ""),
                "observed_value": res.get("observed_value", ""),
                "unexpected_count": res.get("unexpected_count", ""),
                "unexpected_percent": res.get("unexpected_percent", ""),
            }
        )
    return pd.DataFrame(rows)


def validate_raw_data(
    df_raw: pd.DataFrame, params: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the suite against the raw data and gate the pipeline.

    Returns ``(validated_df, results_table)``: the validated DataFrame (so
    downstream pipelines depend on this gate) and a tidy per-expectation results
    table for reporting. Raises if validation fails, halting ``kedro run``.
    """
    context = gx.get_context()  # ephemeral, in-memory context

    data_source = context.data_sources.add_pandas(name="online_shoppers_source")
    data_asset = data_source.add_dataframe_asset(name="raw_asset")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("raw_batch")

    suite = build_expectation_suite(params)
    context.suites.add(suite)

    validation_definition = context.validation_definitions.add(
        gx.core.validation_definition.ValidationDefinition(
            name="raw_validation",
            data=batch_definition,
            suite=suite,
        )
    )

    results = validation_definition.run(batch_parameters={"dataframe": df_raw})

    n_total = len(results.results)
    n_passed = sum(1 for r in results.results if r.success)
    logger.info("GX validation: %d/%d expectations passed.", n_passed, n_total)

    results_table = results_to_table(results)

    if not results.success:
        failed = [r.expectation_config.type for r in results.results if not r.success]
        raise ValueError(
            f"Data quality gate FAILED. {n_total - n_passed} expectation(s) "
            f"failed: {failed}. Halting pipeline."
        )

    logger.info("Data quality gate PASSED. Proceeding.")
    return df_raw, results_table
