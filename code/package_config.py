"""Load replication.yaml and expose package paths (no hardcoded analysis constants)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PACKAGE_ROOT / "config" / "replication.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def package_root() -> Path:
    return PACKAGE_ROOT


def data_dir() -> Path:
    cfg = load_config()
    return PACKAGE_ROOT / cfg["paths"]["data_dir"]


def results_dir() -> Path:
    cfg = load_config()
    return PACKAGE_ROOT / cfg["paths"]["results_dir"]


def sources_dir() -> Path:
    cfg = load_config()
    return PACKAGE_ROOT / cfg["paths"]["sources_dir"]


def levels_path() -> Path:
    cfg = load_config()
    return data_dir() / cfg["panel"]["levels_file"]


def differenced_path() -> Path:
    cfg = load_config()
    return data_dir() / cfg["panel"]["differenced_file"]


def diagnostics_dir() -> Path:
    cfg = load_config()
    return results_dir() / cfg["results_subdirs"]["diagnostics"]


def var_dir() -> Path:
    cfg = load_config()
    return results_dir() / cfg["results_subdirs"]["var"]


def robustness_dir() -> Path:
    cfg = load_config()
    return results_dir() / cfg["results_subdirs"]["robustness"]


def pipeline_scripts() -> list[str]:
    return list(load_config()["pipeline"]["scripts"])
