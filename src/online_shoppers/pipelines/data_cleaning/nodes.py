"""Nodes for the data_cleaning pipeline (Feature View -> model-input frame).

Reads the **Gold layer** -- the ``online_shoppers_fv`` Feature View that joins the
four subject feature groups on ``index`` and marks ``revenue`` as the label. The
four feature groups are referenced only to DEFINE that join query (a one-time
setup of the Gold layer); the data itself is read from the Feature View via
``fv.training_data()``. We then apply STRUCTURAL, per-column transforms only:
  - one-hot encode ALL nominal categoricals (Month, VisitorType, and the
    integer-coded OperatingSystems / Browser / Region / TrafficType -- their codes
    are labels, not magnitudes),
  - cast the binary columns (Weekend, has_page_value) to integers,
  - drop the join key and the month encodings that are redundant with the
    one-hot of Month (month_num, is_holiday_season).

The one-hot step uses a FITTED ``OneHotEncoder`` persisted as the ``onehot_encoder``
artifact, so batch inference reproduces the exact training column set
(``handle_unknown="ignore"`` makes an unseen category an all-zero row). The
StandardScaler that learns *scale* stays in model_train, fit on TRAIN only -- no
leakage. We do NOT de-duplicate (the ~125 identical rows are legitimate repeat
sessions, per the EDA).
"""

from __future__ import annotations

import logging

import pandas as pd
from kedro.config import OmegaConfigLoader
from sklearn.preprocessing import OneHotEncoder

logger = logging.getLogger(__name__)

TARGET = "revenue"
FG_NAMES = {
    "page_engagement": "online_shoppers_page_engagement",
    "behaviour_rates": "online_shoppers_behaviour_rates",
    "context": "online_shoppers_context",
    "target": "online_shoppers_target",
}
# Nominal categoricals -> one-hot (integer codes are labels, not magnitudes).
ONE_HOT_COLS = ["operatingsystems", "browser", "region", "traffictype", "visitortype", "month"]
# Binary columns cast straight to int (no expansion).
BINARY_COLS = ["weekend", "has_page_value"]
# Join key + month encodings made redundant by the one-hot of `month`.
DROP_COLS = ["index", "month_num", "is_holiday_season"]


def _get_feature_store():
    """Log in to Hopsworks via ``conf/local/credentials.yml`` and return the FS."""
    import hopsworks  # noqa: PLC0415 (heavy optional import, kept local)

    creds = OmegaConfigLoader(conf_source="conf")["credentials"]["hopsworks"]
    project = hopsworks.login(api_key_value=creds["api_key"], project=creds["project"])
    return project.get_feature_store()


def _get_or_create_feature_view(fs):
    """The Gold layer: a Feature View joining the four subject groups on ``index``.

    The feature-group handles only DEFINE the join query; no data is read here.
    ``tgt.select(["revenue"])`` keeps a single ``index`` and a clean ``revenue`` label.
    """
    pe = fs.get_feature_group(FG_NAMES["page_engagement"], version=1)
    br = fs.get_feature_group(FG_NAMES["behaviour_rates"], version=1)
    ctx = fs.get_feature_group(FG_NAMES["context"], version=1)
    tgt = fs.get_feature_group(FG_NAMES["target"], version=1)
    query = (
        pe.select_except(["event_time"])
        .join(br.select_except(["index", "event_time"]))
        .join(ctx.select_except(["index", "event_time"]))
        .join(tgt.select(["revenue"]))
    )
    # Rebuild fresh each run so the view always points at the current feature
    # groups (ingestion may have just deleted + recreated them).
    try:
        fs.get_feature_view(name="online_shoppers_fv", version=1).delete()
    except Exception:  # noqa: BLE001 -- not created yet
        pass
    return fs.get_or_create_feature_view(
        name="online_shoppers_fv", version=1, query=query, labels=["revenue"]
    )


def encode_with_fitted_encoder(
    df: pd.DataFrame, encoder: OneHotEncoder, present: list[str]
) -> pd.DataFrame:
    """Apply an already-fitted OneHotEncoder, returning int dummy columns.

    Shared by training and batch inference so both produce the identical encoded
    schema. ``drop="first"`` avoids collinearity; ``handle_unknown="ignore"`` makes
    an unseen category an all-zero row instead of a crash or a new column.
    """
    encoded = encoder.transform(df[present])
    encoded_df = pd.DataFrame(
        encoded, columns=encoder.get_feature_names_out(present), index=df.index
    ).astype(int)
    return pd.concat([df.drop(columns=present), encoded_df], axis=1)


def assemble_model_input(manifest: dict) -> tuple[pd.DataFrame, OneHotEncoder]:
    """Read the Gold Feature View and encode it into a clean model-input frame.

    Args:
        manifest: the ingestion output (unused here; only orders this node after
            the feature groups have been written to the store).

    Returns:
        ``(model_input_table, fitted_encoder)`` -- numeric + binary features +
        one-hot categoricals + the integer target ``revenue``; the encoder is
        persisted for batch inference reuse.
    """
    fs = _get_feature_store()
    fv = _get_or_create_feature_view(fs)
    X, y = fv.training_data()  # the DATA read happens here, from the Feature View

    df = X.drop(columns=DROP_COLS, errors="ignore").copy()
    df[TARGET] = (y.squeeze() if hasattr(y, "squeeze") else y).astype(int)
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].astype(int)

    present = [c for c in ONE_HOT_COLS if c in df.columns]
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    encoder.fit(df[present])
    df = encode_with_fitted_encoder(df, encoder, present)

    if df.isnull().sum().sum():
        raise ValueError("Nulls present after cleaning.")
    logger.info(
        "Model-input from Feature View: %d rows x %d cols (target=%s, one-hot from %s).",
        df.shape[0],
        df.shape[1],
        TARGET,
        present,
    )
    return df, encoder
