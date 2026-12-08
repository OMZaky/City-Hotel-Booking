"""Export reproducible evaluation CSV tables and JSON experiment reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hotel_ml.config import get_outputs_dir, get_tables_dir


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON dictionary to a single target path, creating parents if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def save_comparison_table(
    df: pd.DataFrame,
    task: str,
    filename: str,
) -> tuple[Path, Path]:
    """Save table to both `outputs/<task>/` and tracked `reports/tables/`."""
    out_path = get_outputs_dir(task) / filename
    rep_path = get_tables_dir() / f"{task}_{filename}"
    df.to_csv(out_path, index=False)
    df.to_csv(rep_path, index=False)
    return out_path, rep_path


def save_json_report(
    payload: dict[str, Any],
    task: str,
    filename: str,
) -> tuple[Path, Path]:
    """Save JSON metadata/tuning summary to both `outputs/<task>/` and tracked `reports/tables/`."""
    out_path = get_outputs_dir(task) / filename
    rep_path = get_tables_dir() / f"{task}_{filename}"
    text = json.dumps(payload, indent=2, default=_json_default)
    out_path.write_text(text, encoding="utf-8")
    rep_path.write_text(text, encoding="utf-8")
    return out_path, rep_path
