"""Nodes for the ingestion pipeline.

Engineer the reusable, model-independent (MIT) features and promote **four
subject feature groups** to the Hopsworks feature store (the single source of
truth for features). The whole dataset is ingested -- there is no hold-out; the
"incoming batch" for serving/drift is sampled on demand from the store later.
Validation is a separate concern (``data_unit_tests``); this pipeline assumes the
data already passed the gate and reads ``online_shoppers_validated``.

The four subject groups (and their columns) match the Gold Feature View that
``data_cleaning`` reads, so the train pipeline runs end-to-end. A (free) Hopsworks
account + ``conf/local/credentials.yml`` is required; the pipeline rebuilds the
feature groups from the committed raw CSV, so a fresh account reproduces the result.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from kedro.config import OmegaConfigLoader

logger = logging.getLogger(__name__)

TARGET = "Revenue"
# Month string -> calendar number (the dataset uses "June", not "Jun").
MONTH_TO_INT = {
    "Feb": 2, "Mar": 3, "May": 5, "June": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}
# Synthetic, deterministic event_time base (the dataset has no real timestamp).
EVENT_TIME_BASE = datetime(2024, 1, 1, tzinfo=UTC)

# Four SUBJECT feature groups (lowercase columns, as stored). Mirrors the Gold
# Feature View consumed by data_cleaning, so ingestion <-> cleaning stay aligned.
KEY = ["index", "event_time"]
SUBJECT_GROUPS = {
    "online_shoppers_page_engagement": [
        "administrative", "administrative_duration", "informational",
        "informational_duration", "productrelated", "productrelated_duration",
        "total_pages", "total_duration", "avg_duration_per_page", "product_depth_bin",
    ],
    "online_shoppers_behaviour_rates": [
        "bouncerates", "exitrates", "pagevalues", "specialday", "has_page_value",
    ],
    "online_shoppers_context": [
        "operatingsystems", "browser", "region", "traffictype", "visitortype",
        "weekend", "month", "month_num", "is_holiday_season",
    ],
    "online_shoppers_target": ["revenue"],
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add reusable (MIT) behavioural/temporal features.

    All transforms are per-row (no fitting on the data), so they carry no leakage
    risk and the resulting features are reusable across models.
    """
    data = df.copy()
    data["month_num"] = data["Month"].map(MONTH_TO_INT).astype("Int64")
    data["is_holiday_season"] = data["Month"].isin(["Nov", "Dec"]).astype(int)
    data["total_pages"] = (
        data["Administrative"] + data["Informational"] + data["ProductRelated"]
    )
    data["total_duration"] = (
        data["Administrative_Duration"]
        + data["Informational_Duration"]
        + data["ProductRelated_Duration"]
    )
    data["has_page_value"] = (data["PageValues"] > 0).astype(int)
    data["avg_duration_per_page"] = data["total_duration"] / data[
        "total_pages"
    ].replace(0, np.nan)
    data["avg_duration_per_page"] = data["avg_duration_per_page"].fillna(0.0)
    data["product_depth_bin"] = pd.cut(
        data["ProductRelated"],
        bins=[-np.inf, 0, 5, 20, 50, np.inf],
        labels=[0, 1, 2, 3, 4],
    ).astype(int)
    logger.info("Engineered 7 MIT features; shape now %s.", data.shape)
    return data


def _get_feature_store():
    """Log in to Hopsworks via ``conf/local/credentials.yml`` and return the FS."""
    import hopsworks  # noqa: PLC0415 (heavy SDK, only needed when writing)

    creds = OmegaConfigLoader(conf_source="conf")["credentials"]["hopsworks"]
    project = hopsworks.login(api_key_value=creds["api_key"], project=creds["project"])
    return project.get_feature_store()


def build_feature_groups(
    featured: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Prepare the engineered frame for Hopsworks and map columns to the 4 groups.

    Adds the ``index`` primary key + a synthetic ``event_time``; casts booleans to
    int and pandas nullable ``Int64`` to ``int64`` (Avro-safe); lowercases feature
    names. Returns ``(prepared_df, {group_name: [index, event_time, *features]})``.
    """
    data = featured.reset_index(drop=True).copy()
    data["index"] = data.index.astype("int64")
    data["event_time"] = pd.to_datetime(EVENT_TIME_BASE) + pd.to_timedelta(
        data["index"], unit="s"
    )
    for col in ("Weekend", TARGET):
        if col in data.columns:
            data[col] = data[col].astype(int)
    for col in data.columns:  # Avro dislikes pandas nullable Int64
        if str(data[col].dtype) == "Int64":
            data[col] = data[col].astype("int64")
    data.columns = [c.lower() for c in data.columns]

    groups = {name: KEY + cols for name, cols in SUBJECT_GROUPS.items()}
    assigned = [c for cols in SUBJECT_GROUPS.values() for c in cols]
    missing = set(assigned) - set(data.columns)
    if missing:
        raise ValueError(f"Columns assigned to a group but absent from the data: {missing}")
    return data, groups


def write_feature_groups(featured: pd.DataFrame, params: dict) -> dict:
    """Write the four subject feature groups to Hopsworks; return a manifest.

    ``params["reset"]`` deletes + recreates the groups first (idempotent rebuild:
    no accumulating HUDI commits, no orphan rows). Groups are ``online_enabled``
    (HUDI) so they also serve online feature vectors later. ``insert(wait=True)``
    blocks until the offline materialization finishes, so downstream nodes can read
    the offline store immediately.
    """
    data, groups = build_feature_groups(featured)
    fs = _get_feature_store()

    if params.get("reset"):
        for name in groups:
            try:
                fs.get_feature_group(name, version=1).delete()
                logger.info("Deleted existing feature group %s.", name)
            except Exception as exc:  # noqa: BLE001 -- Hopsworks has no typed "not found"
                # A missing group is the expected first-run case; anything else (auth,
                # network, a real delete failure) must surface, not be swallowed.
                if "not found" in str(exc).lower() or "404" in str(exc):
                    logger.debug("Feature group %s did not exist yet (first run).", name)
                else:
                    raise

    manifest: dict[str, dict] = {}
    for name, cols in groups.items():
        fg = fs.get_or_create_feature_group(
            name=name,
            version=1,
            description=f"Online Shoppers {name.split('_', 2)[-1]} features (untransformed).",
            primary_key=["index"],
            event_time="event_time",
            online_enabled=True,
            stream=True,
            time_travel_format="HUDI",
        )
        fg.insert(data[cols], wait=True)  # wait -> offline materialized before downstream reads
        manifest[name] = {"version": 1, "rows": int(len(data)), "columns": cols}
        logger.info("Wrote + materialized feature group %s: %d cols.", name, len(cols))
    return manifest
