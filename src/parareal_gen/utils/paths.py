from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def storage_root() -> Path:
    return project_root() / "storage"


def external_data_root() -> Path:
    override = os.environ.get("PARAREAL_DATA_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path("/data02/home/klz/parareal_store")


def runs_root() -> Path:
    return storage_root() / "runs"


def checkpoints_root() -> Path:
    return storage_root() / "checkpoints"


def datasets_root() -> Path:
    return storage_root() / "datasets"