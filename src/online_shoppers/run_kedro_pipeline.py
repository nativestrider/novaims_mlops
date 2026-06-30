"""Programmatic Kedro pipeline runner (used by the Prefect flows).

Boots the Kedro project and
runs a named pipeline through a ``KedroSession``, with no ``sys.path``/cwd hacks.
``project_path`` defaults to the repo root (two levels up from this file), so it
works regardless of the caller's working directory.
"""

from __future__ import annotations

from pathlib import Path

from kedro.framework.project import configure_project
from kedro.framework.session import KedroSession

PROJECT_PATH = Path(__file__).resolve().parents[2]
PACKAGE_NAME = "online_shoppers"


def run_pipeline(pipeline_name: str = "__default__") -> None:
    """Run a single named Kedro pipeline in its own session."""
    configure_project(PACKAGE_NAME)
    with KedroSession.create(project_path=PROJECT_PATH) as session:
        session.run(pipeline_name=pipeline_name)
