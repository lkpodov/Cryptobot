from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


SUPPORTED_TASKS = ("binary_up_down", "binary_significant_move")


def resolve_active_task(cfg: Dict[str, Any]) -> str:
    tasks_cfg = ((cfg or {}).get("modeling", {}) or {}).get("tasks", {}) or {}
    enabled = [name for name in SUPPORTED_TASKS if bool(tasks_cfg.get(name, False))]
    if not enabled:
        return "binary_up_down"
    if len(enabled) > 1:
        raise ValueError(f"Exactly one supported task must be enabled, got {enabled}")
    return str(enabled[0])


def prepare_task_labeled_frame(df: pd.DataFrame, cfg: Dict[str, Any], task_name: str) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    work = df.copy()
    work["ret_next"] = pd.to_numeric(work.get("ret_next"), errors="coerce")
    total_candidate_rows = int(work["ret_next"].notna().sum())
    if task_name == "binary_up_down":
        labeled = work[work["ret_next"].notna()].copy().reset_index(drop=True)
        y = (labeled["ret_next"].to_numpy(dtype=float) > 0).astype(int)
        meta = {
            "task_name": task_name,
            "threshold": None,
            "total_candidate_rows": total_candidate_rows,
            "retained_rows": int(len(labeled)),
            "retained_row_frac": float(len(labeled) / total_candidate_rows) if total_candidate_rows else 0.0,
        }
        return labeled, y, meta

    if task_name != "binary_significant_move":
        raise ValueError(f"Unsupported task: {task_name}")

    sig_cfg = ((cfg or {}).get("modeling", {}) or {}).get("significant_move", {}) or {}
    threshold = float(sig_cfg.get("threshold", 0.0025) or 0.0025)
    labeled = work[work["ret_next"].notna()].copy()
    labeled = labeled[labeled["ret_next"].abs() >= threshold].copy().reset_index(drop=True)
    y = (labeled["ret_next"].to_numpy(dtype=float) > 0).astype(int)
    meta = {
        "task_name": task_name,
        "threshold": threshold,
        "total_candidate_rows": total_candidate_rows,
        "retained_rows": int(len(labeled)),
        "retained_row_frac": float(len(labeled) / total_candidate_rows) if total_candidate_rows else 0.0,
    }
    return labeled, y, meta


def validate_significant_move_guardrails(
    *,
    cfg: Dict[str, Any],
    task_meta: Dict[str, Any],
    holdout_rows: int,
) -> None:
    if str(task_meta.get("task_name")) != "binary_significant_move":
        return
    sig_cfg = ((cfg or {}).get("modeling", {}) or {}).get("significant_move", {}) or {}
    min_total_row_frac = float(sig_cfg.get("min_total_row_frac", 0.2) or 0.2)
    min_holdout_rows = int(sig_cfg.get("min_holdout_rows", 1000) or 1000)
    retained_frac = float(task_meta.get("retained_row_frac", 0.0) or 0.0)
    if retained_frac < min_total_row_frac:
        raise ValueError(
            f"binary_significant_move retained too few rows: frac={retained_frac:.4f} < min_total_row_frac={min_total_row_frac:.4f}"
        )
    if int(holdout_rows) < min_holdout_rows:
        raise ValueError(
            f"binary_significant_move retained too few holdout rows: holdout_rows={holdout_rows} < min_holdout_rows={min_holdout_rows}"
        )
