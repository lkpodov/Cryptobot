from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from cryptobot.utils import atomic_write_text, ensure_dir


REGISTRY_COLUMNS = [
    "run_id",
    "created_at_utc",
    "task_name",
    "experiment_name",
    "experiment_family",
    "experiment_stage",
    "config_path",
    "run_dir",
    "summary_path",
    "dataset_path",
    "rows_labeled",
    "task_retained_row_frac",
    "dataset_filter_kind",
    "dataset_filter_axis",
    "dataset_filter_buckets",
    "dataset_filter_status",
    "retained_total_row_frac",
    "retained_holdout_rows",
    "dataset_feature_count",
    "model_feature_count",
    "active_sources",
    "best_model",
    "best_model_logloss",
    "best_model_roc_auc",
    "best_model_accuracy",
    "best_baseline",
    "best_baseline_logloss",
    "best_baseline_accuracy",
    "ensemble_cv_logloss",
    "ensemble_holdout_logloss",
]


def _active_feature_groups(cfg: Dict[str, Any]) -> str:
    feature_groups = ((cfg or {}).get("features", {}) or {}).get("feature_groups", {}) or {}
    enabled = [str(name) for name, group_cfg in feature_groups.items() if ((group_cfg or {}).get("enabled", True))]
    return ",".join(sorted(enabled))


def _registry_path(artifacts_dir: str | Path) -> Path:
    return ensure_dir(Path(artifacts_dir) / "experiments") / "registry.csv"


def load_experiment_registry(artifacts_dir: str | Path) -> pd.DataFrame:
    path = _registry_path(artifacts_dir)
    if not path.exists():
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    for col in REGISTRY_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[REGISTRY_COLUMNS].copy()


def write_experiment_registry(artifacts_dir: str | Path, df: pd.DataFrame) -> Path:
    path = _registry_path(artifacts_dir)
    out = df.copy()
    for col in REGISTRY_COLUMNS:
        if col not in out.columns:
            out[col] = None
    out = out[REGISTRY_COLUMNS].sort_values(["created_at_utc", "run_id"], ascending=[True, True], na_position="last")
    atomic_write_text(out.to_csv(index=False), path)
    return path


def _pick_best(df: pd.DataFrame, *, split: str, entry_type: str) -> Dict[str, Any]:
    if df.empty:
        return {}
    sub = df.copy()
    if "split" in sub.columns:
        sub = sub[sub["split"] == split]
    if "entry_type" in sub.columns:
        sub = sub[sub["entry_type"] == entry_type]
    if sub.empty:
        return {}
    sub = sub.sort_values("logloss")
    return sub.iloc[0].to_dict()


def build_experiment_registry_entry(
    cfg: Dict[str, Any],
    payload: Dict[str, Any],
    report_result: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    exp = cfg.get("experiment", {}) or {}
    if not exp:
        return None

    leaderboard = pd.DataFrame(payload.get("leaderboard", []))
    best_model = _pick_best(leaderboard, split="holdout", entry_type="model")
    best_baseline = _pick_best(leaderboard, split="holdout", entry_type="baseline")

    ensemble_cv = {}
    ensemble_hold = {}
    if not leaderboard.empty and "model" in leaderboard.columns:
        ens = leaderboard[leaderboard["model"] == "ensemble"]
        if not ens.empty:
            ensemble_cv = _pick_best(ens, split="cv_mean", entry_type="model")
            ensemble_hold = _pick_best(ens, split="holdout", entry_type="model")

    sources = payload.get("data_manifest", {}).get("source_diagnostics", []) or []
    active_sources = ",".join(sorted(str(row.get("source")) for row in sources if row.get("source")))
    if not active_sources:
        active_sources = _active_feature_groups(cfg)
    params = payload.get("parameters", {}) or {}
    dataset_filter = params.get("dataset_filter", {}) or {}
    return {
        "run_id": payload.get("metadata", {}).get("run_id"),
        "created_at_utc": payload.get("metadata", {}).get("created_at_utc"),
        "task_name": payload.get("metadata", {}).get("task_name"),
        "experiment_name": exp.get("name"),
        "experiment_family": exp.get("family"),
        "experiment_stage": exp.get("stage"),
        "config_path": cfg.get("_config_path"),
        "run_dir": payload.get("paths", {}).get("run_dir"),
        "summary_path": report_result.get("summary_path"),
        "dataset_path": payload.get("paths", {}).get("dataset_path"),
        "rows_labeled": payload.get("rows_labeled"),
        "task_retained_row_frac": params.get("task", {}).get("retained_row_frac"),
        "dataset_filter_kind": dataset_filter.get("kind"),
        "dataset_filter_axis": dataset_filter.get("axis"),
        "dataset_filter_buckets": ",".join(dataset_filter.get("include_buckets", []) or []),
        "dataset_filter_status": dataset_filter.get("status"),
        "retained_total_row_frac": dataset_filter.get("retained_total_row_frac"),
        "retained_holdout_rows": dataset_filter.get("retained_holdout_rows"),
        "dataset_feature_count": params.get("dataset_feature_count"),
        "model_feature_count": params.get("model_feature_count"),
        "active_sources": active_sources,
        "best_model": best_model.get("model"),
        "best_model_logloss": best_model.get("logloss"),
        "best_model_roc_auc": best_model.get("roc_auc"),
        "best_model_accuracy": best_model.get("accuracy"),
        "best_baseline": best_baseline.get("model"),
        "best_baseline_logloss": best_baseline.get("logloss"),
        "best_baseline_accuracy": best_baseline.get("accuracy"),
        "ensemble_cv_logloss": ensemble_cv.get("logloss"),
        "ensemble_holdout_logloss": ensemble_hold.get("logloss"),
    }


def upsert_experiment_registry_entry(artifacts_dir: str | Path, entry: Dict[str, Any]) -> Path:
    if not entry:
        raise ValueError("Empty experiment registry entry")
    df = load_experiment_registry(artifacts_dir)
    run_id = str(entry.get("run_id"))
    if not df.empty and "run_id" in df.columns:
        df = df[df["run_id"].astype(str) != run_id].copy()
    df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
    return write_experiment_registry(artifacts_dir, df)


def find_best_experiment_run(
    artifacts_dir: str | Path,
    *,
    experiment_name: str,
    stage: Optional[str] = None,
) -> Optional[str]:
    df = load_experiment_registry(artifacts_dir)
    if df.empty:
        return None
    sub = df[df["experiment_name"].astype(str) == str(experiment_name)].copy()
    if stage:
        sub = sub[sub["experiment_stage"].astype(str) == str(stage)]
    if sub.empty:
        return None
    sub["best_model_logloss"] = pd.to_numeric(sub["best_model_logloss"], errors="coerce")
    sub["created_at_utc_dt"] = pd.to_datetime(sub["created_at_utc"], utc=True, errors="coerce")
    sub = sub.sort_values(["best_model_logloss", "created_at_utc_dt"], ascending=[True, False], na_position="last")
    return str(sub.iloc[0]["run_id"])


def load_full_run_payload(run_dir: str | Path) -> Dict[str, Any]:
    path = Path(run_dir) / "reports" / "FULL_RUN.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
