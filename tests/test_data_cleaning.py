"""Tests for the data_cleaning structural transforms (req #6).

``assemble_model_input`` now reads the Gold Feature View from Hopsworks (an
integration concern, not unit-tested here). The unit-testable contract is the
STRUCTURAL transform: one-hot encoding via a fitted, reusable encoder, no nulls,
and the raw categoricals replaced by their indicators while binary columns stay
as 0/1. We test ``encode_with_fitted_encoder`` directly, on lowercase data as it
comes from the store.
"""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from online_shoppers.pipelines.data_cleaning.nodes import (
    ONE_HOT_COLS,
    encode_with_fitted_encoder,
)


def _featured() -> pd.DataFrame:
    """A featured, lowercase frame as it comes from the Gold Feature View."""
    return pd.DataFrame(
        {
            "pagevalues": [0.0, 12.5, 3.0], "bouncerates": [0.2, 0.0, 0.1],
            "operatingsystems": [2, 2, 3], "browser": [2, 2, 2],
            "region": [1, 1, 3], "traffictype": [2, 2, 4],
            "month": ["Feb", "Nov", "Nov"],
            "visitortype": ["New_Visitor", "Returning_Visitor", "Returning_Visitor"],
            "weekend": [1, 0, 1], "has_page_value": [0, 1, 1], "revenue": [0, 1, 0],
        }
    )


def _fit_encoder(df: pd.DataFrame):
    present = [c for c in ONE_HOT_COLS if c in df.columns]
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    encoder.fit(df[present])
    return encoder, present


def test_no_rows_lost_and_no_nulls():
    """Encoding preserves the row count and introduces no nulls."""
    df = _featured()
    encoder, present = _fit_encoder(df)
    out = encode_with_fitted_encoder(df.copy(), encoder, present)
    assert len(out) == len(df)
    assert not out.isnull().any().any()


def test_categoricals_one_hot_encoded():
    """Raw nominal columns are replaced by one-hot indicators; binaries stay 0/1."""
    df = _featured()
    encoder, present = _fit_encoder(df)
    out = encode_with_fitted_encoder(df.copy(), encoder, present)
    for col in present:
        assert col not in out.columns
    assert any(c.startswith("month_") for c in out.columns)
    assert any(c.startswith("visitortype_") for c in out.columns)
    assert "weekend" in out.columns and set(out["weekend"].unique()) <= {0, 1}


def test_returns_fitted_reusable_encoder():
    """The fitted encoder transforms an unseen-category batch (handle_unknown=ignore)."""
    df = _featured()
    encoder, present = _fit_encoder(df)
    check_is_fitted(encoder)  # raises if not fitted
    batch = df[present].head(1).copy()
    batch["month"] = ["Mar"]          # unseen here
    batch["visitortype"] = ["Other"]  # also unseen
    assert encoder.transform(batch[present]).shape[0] == 1
