"""Configuration and project-path helpers for hotel_ml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_VERSION = "v1"


def get_project_root() -> Path:
    """Resolve repository root deterministically from this package path."""
    return Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def load_base_config() -> dict[str, Any]:
    return load_yaml(get_project_root() / "configs" / "base.yaml")


def load_task_config(task: str, version: str = DEFAULT_CONFIG_VERSION) -> dict[str, Any]:
    return load_yaml(get_project_root() / "configs" / task / version / "config.yaml")


def resolve_path(relative_or_abs: str | Path) -> Path:
    p = Path(relative_or_abs)
    return p if p.is_absolute() else get_project_root() / p


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_artifacts_dir(task: str | None = None) -> Path:
    base = get_project_root() / "artifacts"
    return ensure_dir(base / task if task else base)


def get_outputs_dir(task: str) -> Path:
    return ensure_dir(get_project_root() / "outputs" / task)


def get_tables_dir() -> Path:
    return ensure_dir(get_project_root() / "reports" / "tables")


def get_figures_dir() -> Path:
    return ensure_dir(get_project_root() / "reports" / "figures")
