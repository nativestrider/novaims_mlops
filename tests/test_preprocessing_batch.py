"""Tests for the preprocessing_batch node (train/batch skew control, req #6).

The lesson under test: a fresh batch must be encoded with the SAME fitted encoder
and aligned to the SAME trained schema, so a batch that is missing a category or
carries an unseen one still yields exactly the trained feature columns -- no
training/serving skew. We build the encoder directly (the same way ``data_cleaning``
does) instead of going through the Feature View, so the test needs no Hopsworks.
"""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from online_shoppers.pipelines.data_cleaning.nodes import (
    ONE_HOT_COLS,
    TARGET,
    encode_with_fitted_encoder,
)
from online_shoppers.pipelines.preprocessing_batch.nodes import apply_batch_encoder


def _row(month: str = "Nov", visitortype: str = "Returning_Visitor") -> dict:
    """A featured, lowercase row as it comes from the Gold Feature View."""
    return {
        "administrative": 1, "administrative_duration": 0.0,
        "informational": 0, "informational_duration": 0.0,
        "productrelated": 10, "productrelated_duration": 100.0,
        "total_pages": 11, "total_duration": 100.0, "avg_duration_per_page": 9.0,
        "product_depth_bin": 2, "bouncerates": 0.02, "exitrates": 0.04,
        "pagevalues": 10.0, "specialday": 0.0, "has_page_value": 1,
        "operatingsystems": 2, "browser": 2, "region": 1, "traffictype": 2,
        "visitortype": visitortype, "weekend": 0, "month": month, "revenue": 0,
    }


def _fitted_encoder_and_schema():
    """Fit the encoder + derive the trained-feature schema, as data_cleaning does."""
    months = ["Feb", "Nov", "May", "Dec"]
    visitor = ["New_Visitor", "Returning_Visitor"]
    df = pd.DataFrame([_row(months[i % 4], visitor[i % 2]) for i in range(8)])

    present = [c for c in ONE_HOT_COLS if c in df.columns]
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    encoder.fit(df[present])
    model_input = encode_with_fitted_encoder(df.copy(), encoder, present)
    schema = {"feature_columns": [c for c in model_input.columns if c != TARGET]}
    return encoder, schema


def test_batch_reproduces_training_schema():
    """A normal batch is aligned to exactly the trained feature columns, in order."""
    encoder, schema = _fitted_encoder_and_schema()
    batch = pd.DataFrame([_row(), _row()])
    out = apply_batch_encoder(batch, encoder, schema)
    assert list(out.columns) == schema["feature_columns"]
    assert len(out) == 2
    assert not out.isnull().any().any()


def test_unseen_category_is_absorbed_not_crashing():
    """An unseen month / visitortype (handle_unknown='ignore') yields the same schema."""
    encoder, schema = _fitted_encoder_and_schema()
    odd = _row(month="Jul", visitortype="Other")  # both unseen in the tiny train set
    out = apply_batch_encoder(pd.DataFrame([odd]), encoder, schema)
    assert list(out.columns) == schema["feature_columns"]
    assert not out.isnull().any().any()
