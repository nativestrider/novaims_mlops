"""Tests for the data_drift nodes (req #5).

The seasonal split now lives in ``split_data`` (its wiring is covered by
``test_pipeline_registry.test_drift_windows_wired``). Here we protect the drift
table itself: given a reference and a current window, a feature that shifts hard
must be flagged as drifted, agreeing with Evidently's auto-selected test.
"""

import numpy as np
import pandas as pd

from online_shoppers.pipelines.data_drift.nodes import build_drift_table


def _reference_current(n: int = 400):
    """Two windows where PageValues shifts hard and BounceRates barely moves."""
    rng = np.random.default_rng(0)
    reference = pd.DataFrame(
        {"PageValues": rng.normal(2, 2, n), "BounceRates": rng.normal(0.1, 0.01, n)}
    )
    current = pd.DataFrame(
        {"PageValues": rng.normal(20, 2, n), "BounceRates": rng.normal(0.1, 0.01, n)}
    )
    return reference, current


def test_drift_table_flags_the_shifted_feature():
    """PageValues (shifted hard by construction) must be flagged as drifted.

    We assert on the ``drifted`` verdict rather than the raw score, because
    Evidently auto-selects the test (distance vs p-value) by column count, and the
    node normalises the direction -- the behaviour we want to protect.
    """
    reference, current = _reference_current()
    table = build_drift_table(reference, current).set_index("column")
    assert bool(table.loc["PageValues", "drifted"]) is True
    assert "BounceRates" in table.index
    assert table.loc["PageValues", "method"]  # method label populated
