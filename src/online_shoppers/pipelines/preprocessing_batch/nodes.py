"""Nodes for the preprocessing_batch pipeline (batch inference preprocessing).

This is the *batch* half of the train/batch preprocessing split. Where
``data_cleaning`` FITS the OneHotEncoder on training data and persists it, this
pipeline RELOADS that same encoder and applies it to a fresh raw batch, so the
batch is encoded with the identical category->column mapping the model was
trained on. Aligning to the persisted ``feature_columns`` schema (the same
contract the serving API uses) then guarantees the batch frame has exactly the
trained columns, in order -- no training/serving skew, even if a batch is
missing a ``Month``/``VisitorType`` category or carries an unseen one.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from online_shoppers.pipelines.data_cleaning.nodes import (
    ONE_HOT_COLS,
    encode_with_fitted_encoder,
)

logger = logging.getLogger(__name__)


def apply_batch_encoder(
    featured: pd.DataFrame,
    onehot_encoder: OneHotEncoder,
    feature_columns: dict,
) -> pd.DataFrame:
    """Encode a featured batch with the persisted encoder + align to the schema.

    Args:
        featured: batch after ``engineer_features`` (raw + engineered columns).
        onehot_encoder: the encoder fitted on the training data.
        feature_columns: ``{"feature_columns": [...]}`` -- the exact trained schema.

    Returns:
        A frame with exactly the trained feature columns, in order, ready for the
        champion model (the same alignment the serving API performs over HTTP).
    """
    df = featured.copy()

    # Hopsworks lowercases column names, so the Feature View the encoder was fitted on
    # is lowercase; a raw CSV batch arrives capitalized (Month, VisitorType, ...).
    # Normalise to lowercase so the batch matches the trained schema (no name skew).
    df.columns = [c.lower() for c in df.columns]

    # Bool -> int (Weekend, and any boolean dtype) to match the trained dtypes.
    for col in df.select_dtypes(include="bool").columns:
        df[col] = df[col].astype(int)

    present = [c for c in ONE_HOT_COLS if c in df.columns]
    df = encode_with_fitted_encoder(df, onehot_encoder, present)

    # Align to the trained schema: add missing one-hot cols as 0, drop extras
    # (e.g. the target / helper columns the model never saw).
    if "revenue" in df.columns or "Revenue" in df.columns:
        logger.warning(
            "Batch carries a 'revenue' label -- dropping it; an inference batch "
            "should be unlabeled. Check the batch source."
        )
    cols = feature_columns["feature_columns"]
    for c in cols:
        if c not in df.columns:
            df[c] = 0
    aligned = df[cols]

    logger.info(
        "Batch preprocessed: %d rows aligned to %d trained feature columns.",
        len(aligned),
        len(cols),
    )
    return aligned
