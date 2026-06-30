"""Nodes for the split_data pipeline.

Split the engineered features into two seasonal windows for drift detection:
reference (low season) vs current (holiday rush). The EDA found the purchase rate
swings from ~1.6% to ~25% across the year, so the season alone is a real,
business-attributable distribution shift -- preferable to injecting synthetic
noise. ``data_drift`` then compares these two windows.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Excluded from the drift comparison:
#   Revenue           -> the target (label/concept drift, not data drift on features)
#   is_holiday_season -> the split key itself (would "drift" by construction)
#   Month / month_num -> we split BY month, so these are circular
_EXCLUDE_EXACT = {"Revenue", "is_holiday_season", "month_num", "Month"}


def split_seasonal(
    ingested_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split engineered features into seasonal reference vs current windows.

    Reference = low season (``is_holiday_season == 0``); current = holiday rush.
    Returns the feature subset only (drops the target + split-defining columns)
    so drift reflects genuine behavioural shift, not the split rule.
    """
    if "is_holiday_season" not in ingested_data.columns:
        raise KeyError("ingested_data must carry 'is_holiday_season' for the seasonal split.")

    feature_cols = [c for c in ingested_data.columns if c not in _EXCLUDE_EXACT]
    holiday = ingested_data["is_holiday_season"] == 1
    reference = ingested_data.loc[~holiday, feature_cols].reset_index(drop=True)
    current = ingested_data.loc[holiday, feature_cols].reset_index(drop=True)

    logger.info(
        "Seasonal split: reference (low season)=%d rows, current (holiday)=%d rows, %d features.",
        len(reference),
        len(current),
        len(feature_cols),
    )
    if reference.empty or current.empty:
        raise ValueError("One seasonal slice is empty; check is_holiday_season.")
    return reference, current
