"""ingestion pipeline: validate-then-promote raw data to the Hopsworks feature store."""

from .pipeline import create_pipeline

__all__ = ["create_pipeline"]
