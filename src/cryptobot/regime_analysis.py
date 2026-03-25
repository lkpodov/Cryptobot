from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from cryptobot.experiment_utils import find_best_experiment_run
from cryptobot.modeling.metrics import binary_metrics, monthly_binary_metrics
from cryptobot.utils import atomic_write_json, atomic_write_text, ensure_dir


REGIME_AXIS_BUCKETS: Dict[str, List[str]] = {
    "volatility_regime": ["low_vol", "mid_vol", "high_vol"],
    "trend_regime": ["trend_up", "trend_down", "chop"],
    "session_regime": ["asia", "europe", "us", "late"],
    "microstructure_regime": ["sell_pressure", "neutral_pressure", "buy_pressure"],
    "macro_risk_regime": ["risk_off", "risk_on", "neutral"],
}

REGIME_REQUIRED_COLUMNS: Dict[str, List[str]] = {
    "volatility_regime": ["rv_z_24"],
    "trend_regime": ["trend_flag", "log_ret_mean_24"],
    "session_regime": ["ts"],
    "microstructure_regime": ["taker_imbalance_z_20"],
    "macro_risk_regime": ["macro_vix_z_24", "macro_sp500_z_24"],
}

DEFAULT_REGIME_ANALYSIS_CFG: Dict[str, Any] = {
    "min_bucket_rows": 120,
    "min_month_rows": 40,
    "min_followup_total_row_frac": 0.25,
    "min_followup_holdout_rows": 600,
    "focus_models": ["lightgbm", "xgboost", "ensemble"],
}


class DatasetFilterGuardrailError(RuntimeError):
    def __init__(self, message: str, *, meta: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.meta = dict(meta or {})


def _regime_md_table(df: pd.DataFrame, max_rows: int = 50) -> str:
    if df.empty:
        return "(empty)\n"
    use = df.head(max_rows).copy()
    cols = list(use.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in use.iterrows():
        values: List[str] = []
        for col in cols:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def get_regime_analysis_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    reporting_cfg = ((cfg or {}).get("reporting", {}) or {}).get("regime_analysis", {}) or {}
    merged = dict(DEFAULT_REGIME_ANALYSIS_CFG)
    merged.update(reporting_cfg)
    merged["min_bucket_rows"] = int(merged.get("min_bucket_rows", 120) or 120)
    merged["min_month_rows"] = int(merged.get("min_month_rows", 40) or 40)
    merged["min_followup_total_row_frac"] = float(merged.get("min_followup_total_row_frac", 0.25) or 0.25)
    merged["min_followup_holdout_rows"] = int(merged.get("min_followup_holdout_rows", 600) or 600)
    merged["focus_models"] = [str(x) for x in merged.get("focus_models", DEFAULT_REGIME_ANALYSIS_CFG["focus_models"]) if str(x).strip()]
    return merged


def regime_required_columns() -> List[str]:
    cols = {"ts"}
    for items in REGIME_REQUIRED_COLUMNS.values():
        cols.update(items)
    return sorted(cols)


def _axis_unavailable_series(index: pd.Index) -> pd.Series:
    return pd.Series(["unavailable"] * len(index), index=index, dtype="object")


def _normalize_ts(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def _label_volatility(df: pd.DataFrame) -> pd.Series:
    values = pd.to_numeric(df["rv_z_24"], errors="coerce")
    out = pd.Series("unknown", index=df.index, dtype="object")
    out.loc[values.notna() & (values <= -0.5)] = "low_vol"
    out.loc[values.notna() & (values >= 0.5)] = "high_vol"
    out.loc[values.notna() & (values > -0.5) & (values < 0.5)] = "mid_vol"
    return out


def _label_trend(df: pd.DataFrame) -> pd.Series:
    trend_flag = pd.to_numeric(df["trend_flag"], errors="coerce")
    mean_24 = pd.to_numeric(df["log_ret_mean_24"], errors="coerce")
    out = pd.Series("unknown", index=df.index, dtype="object")
    valid = trend_flag.notna() & mean_24.notna()
    out.loc[valid] = "chop"
    out.loc[valid & (trend_flag == 1) & (mean_24 > 0)] = "trend_up"
    out.loc[valid & (trend_flag == 1) & (mean_24 < 0)] = "trend_down"
    return out


def _label_session(df: pd.DataFrame) -> pd.Series:
    ts = _normalize_ts(df["ts"])
    hours = ts.dt.hour
    out = pd.Series("unknown", index=df.index, dtype="object")
    out.loc[hours.notna() & hours.between(0, 7, inclusive="both")] = "asia"
    out.loc[hours.notna() & hours.between(8, 13, inclusive="both")] = "europe"
    out.loc[hours.notna() & hours.between(14, 20, inclusive="both")] = "us"
    out.loc[hours.notna() & hours.between(21, 23, inclusive="both")] = "late"
    return out


def _label_microstructure(df: pd.DataFrame) -> pd.Series:
    values = pd.to_numeric(df["taker_imbalance_z_20"], errors="coerce")
    out = pd.Series("unknown", index=df.index, dtype="object")
    out.loc[values.notna() & (values <= -0.5)] = "sell_pressure"
    out.loc[values.notna() & (values >= 0.5)] = "buy_pressure"
    out.loc[values.notna() & (values > -0.5) & (values < 0.5)] = "neutral_pressure"
    return out


def _label_macro_risk(df: pd.DataFrame) -> pd.Series:
    vix = pd.to_numeric(df["macro_vix_z_24"], errors="coerce")
    spx = pd.to_numeric(df["macro_sp500_z_24"], errors="coerce")
    out = pd.Series("unknown", index=df.index, dtype="object")
    valid = vix.notna() & spx.notna()
    out.loc[valid] = "neutral"
    out.loc[valid & ((vix >= 0.5) | (spx <= -0.5))] = "risk_off"
    out.loc[valid & (vix <= -0.5) & (spx >= 0.0)] = "risk_on"
    return out


def build_regime_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    labels = pd.DataFrame(index=df.index)
    availability: Dict[str, Dict[str, Any]] = {}
    builders = {
        "volatility_regime": _label_volatility,
        "trend_regime": _label_trend,
        "session_regime": _label_session,
        "microstructure_regime": _label_microstructure,
        "macro_risk_regime": _label_macro_risk,
    }
    for axis, builder in builders.items():
        required = REGIME_REQUIRED_COLUMNS[axis]
        missing = [col for col in required if col not in df.columns]
        if missing:
            labels[axis] = _axis_unavailable_series(df.index)
            availability[axis] = {
                "available": False,
                "reason": f"missing columns: {', '.join(missing)}",
                "required_columns": required,
            }
            continue
        try:
            labels[axis] = builder(df)
            availability[axis] = {
                "available": True,
                "reason": None,
                "required_columns": required,
            }
        except Exception as exc:  # pragma: no cover - defensive
            labels[axis] = _axis_unavailable_series(df.index)
            availability[axis] = {
                "available": False,
                "reason": str(exc),
                "required_columns": required,
            }
    return labels, availability


def apply_regime_dataset_filter(
    df: pd.DataFrame,
    y: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    filter_cfg = ((cfg or {}).get("modeling", {}) or {}).get("dataset_filter", {}) or {}
    if not filter_cfg:
        return df, y, {"kind": None, "status": "disabled", "applied": False}
    kind = str(filter_cfg.get("kind", "")).strip().lower()
    if kind != "regime":
        return df, y, {"kind": kind or None, "status": "unsupported", "applied": False}

    axis = str(filter_cfg.get("axis", "")).strip()
    include_buckets = [str(x) for x in filter_cfg.get("include_buckets", []) if str(x).strip()]
    labels, availability = build_regime_labels(df)
    axis_info = availability.get(axis) or {"available": False, "reason": f"unknown axis={axis}"}
    meta: Dict[str, Any] = {
        "kind": "regime",
        "axis": axis,
        "include_buckets": list(include_buckets),
        "available": bool(axis_info.get("available", False)),
        "availability_reason": axis_info.get("reason"),
        "applied": False,
        "status": "pending",
        "retained_rows": 0,
        "total_rows": int(len(df)),
        "retained_total_row_frac": 0.0,
        "retained_holdout_rows": None,
    }
    if not axis_info.get("available", False):
        meta["status"] = "skipped_unavailable_axis"
        raise DatasetFilterGuardrailError(
            f"dataset_filter regime axis unavailable: axis={axis} reason={axis_info.get('reason')}",
            meta=meta,
        )
    if not include_buckets:
        meta["status"] = "skipped_missing_buckets"
        raise DatasetFilterGuardrailError("dataset_filter regime include_buckets is empty", meta=meta)

    bucket_labels = labels[axis].astype(str)
    keep_mask = bucket_labels.isin(include_buckets).to_numpy()
    retained_rows = int(keep_mask.sum())
    retained_frac = float(retained_rows / len(df)) if len(df) else 0.0
    meta.update(
        {
            "applied": True,
            "status": "ok",
            "retained_rows": retained_rows,
            "retained_total_row_frac": retained_frac,
            "retained_row_frac": retained_frac,
        }
    )
    regime_cfg = get_regime_analysis_config(cfg)
    if retained_frac < float(regime_cfg["min_followup_total_row_frac"]):
        meta["status"] = "skipped_small_sample"
        raise DatasetFilterGuardrailError(
            (
                "dataset_filter regime retained too few rows: "
                f"axis={axis} buckets={include_buckets} retained_frac={retained_frac:.4f} "
                f"< min_followup_total_row_frac={float(regime_cfg['min_followup_total_row_frac']):.4f}"
            ),
            meta=meta,
        )
    filtered_df = df.loc[keep_mask].copy().reset_index(drop=True)
    filtered_y = np.asarray(y)[keep_mask]
    return filtered_df, filtered_y, meta


def validate_regime_filter_guardrails(
    *,
    cfg: Dict[str, Any],
    dataset_filter_meta: Dict[str, Any],
    holdout_rows: int,
) -> Dict[str, Any]:
    if not dataset_filter_meta or str(dataset_filter_meta.get("kind")) != "regime":
        return dataset_filter_meta
    meta = dict(dataset_filter_meta)
    meta["retained_holdout_rows"] = int(holdout_rows)
    regime_cfg = get_regime_analysis_config(cfg)
    min_holdout_rows = int(regime_cfg["min_followup_holdout_rows"])
    if int(holdout_rows) < min_holdout_rows:
        meta["status"] = "skipped_small_sample"
        raise DatasetFilterGuardrailError(
            (
                "dataset_filter regime retained too few holdout rows: "
                f"holdout_rows={int(holdout_rows)} < min_followup_holdout_rows={min_holdout_rows}"
            ),
            meta=meta,
        )
    meta.setdefault("status", "ok")
    return meta


def _read_dataset_subset(dataset_path: Path, columns: Iterable[str]) -> pd.DataFrame:
    usecols = set(str(col) for col in columns)
    compression = "gzip" if str(dataset_path).endswith(".gz") else None
    return pd.read_csv(dataset_path, compression=compression, usecols=lambda col: col in usecols)


def _available_focus_models(cfg: Dict[str, Any], payload: Dict[str, Any], holdout_predictions: pd.DataFrame) -> List[str]:
    preferred = get_regime_analysis_config(cfg)["focus_models"]
    available = [name for name in preferred if name in holdout_predictions.columns]
    if available:
        return available
    leaderboard = pd.DataFrame(payload.get("leaderboard", []))
    if leaderboard.empty:
        return []
    sub = leaderboard[(leaderboard.get("split") == "holdout") & (leaderboard.get("entry_type") == "model")].copy()
    candidates = [str(x) for x in sub.sort_values("logloss")["model"].tolist()]
    return [name for name in candidates if name in holdout_predictions.columns][:3]


def _available_baselines(payload: Dict[str, Any], holdout_predictions: pd.DataFrame) -> List[str]:
    leaderboard = pd.DataFrame(payload.get("leaderboard", []))
    if leaderboard.empty:
        return []
    sub = leaderboard[(leaderboard.get("split") == "holdout") & (leaderboard.get("entry_type") == "baseline")].copy()
    return [str(name) for name in sub["model"].astype(str).tolist() if str(name) in holdout_predictions.columns]


def _bucket_order(axis: str, present: Iterable[str]) -> List[str]:
    present_set = set(str(x) for x in present)
    ordered = [bucket for bucket in REGIME_AXIS_BUCKETS.get(axis, []) if bucket in present_set]
    extras = sorted(x for x in present_set if x not in REGIME_AXIS_BUCKETS.get(axis, []) and x not in {"unavailable"})
    return ordered + extras


def _metric_row(
    *,
    axis: str,
    bucket: str,
    model: str,
    entry_type: str,
    count: int,
    coverage: float,
    positive_rate: float,
    metrics: Dict[str, Any],
    baseline_logloss_delta: float,
) -> Dict[str, Any]:
    return {
        "axis": axis,
        "bucket": bucket,
        "model": model,
        "entry_type": entry_type,
        "count": int(count),
        "coverage": float(coverage),
        "positive_rate": float(positive_rate),
        "logloss": float(metrics.get("logloss", float("nan"))),
        "roc_auc": float(metrics.get("roc_auc", float("nan"))),
        "accuracy": float(metrics.get("accuracy", float("nan"))),
        "balanced_accuracy": float(metrics.get("balanced_accuracy", float("nan"))),
        "baseline_logloss_delta": float(baseline_logloss_delta) if pd.notna(baseline_logloss_delta) else float("nan"),
    }


def _temporal_summary_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for (axis, bucket, model, entry_type), sub in df.groupby(["axis", "bucket", "model", "entry_type"], dropna=False):
        work = sub.sort_values("month").copy()
        above = int((pd.to_numeric(work["roc_auc"], errors="coerce") > 0.5).sum())
        total = int(len(work))
        if total <= 0:
            continue
        worst = work.sort_values("roc_auc").iloc[0]
        best = work.sort_values("roc_auc", ascending=False).iloc[0]
        rows.append(
            {
                "axis": axis,
                "bucket": bucket,
                "model": model,
                "entry_type": entry_type,
                "months": total,
                "months_roc_auc_gt_0_5": above,
                "stable_month_ratio": float(above / total),
                "best_month": best["month"],
                "best_month_roc_auc": float(best["roc_auc"]),
                "worst_month": worst["month"],
                "worst_month_roc_auc": float(worst["roc_auc"]),
                "worst_month_gap_vs_0_5": float(worst["roc_auc"]) - 0.5,
                "best_to_worst_month_spread": float(best["roc_auc"]) - float(worst["roc_auc"]),
            }
        )
    return pd.DataFrame(rows)


def _build_regime_metrics(
    *,
    cfg: Dict[str, Any],
    payload: Dict[str, Any],
    joined: pd.DataFrame,
    availability: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics_rows: List[Dict[str, Any]] = []
    bucket_rows: List[Dict[str, Any]] = []
    temporal_rows: List[Dict[str, Any]] = []
    focus_models = _available_focus_models(cfg, payload, joined)
    baseline_models = _available_baselines(payload, joined)
    min_bucket_rows = int(get_regime_analysis_config(cfg)["min_bucket_rows"])
    min_month_rows = int(get_regime_analysis_config(cfg)["min_month_rows"])
    total_rows = int(len(joined))

    for axis, axis_info in availability.items():
        if not axis_info.get("available", False):
            bucket_rows.append(
                {
                    "axis": axis,
                    "bucket": "unavailable",
                    "count": 0,
                    "coverage": 0.0,
                    "status": "unavailable",
                    "reason": axis_info.get("reason"),
                }
            )
            continue
        bucket_labels = joined[axis].astype(str)
        for bucket in _bucket_order(axis, bucket_labels.unique()):
            bucket_mask = bucket_labels.eq(bucket)
            bucket_count = int(bucket_mask.sum())
            bucket_rows.append(
                {
                    "axis": axis,
                    "bucket": bucket,
                    "count": bucket_count,
                    "coverage": float(bucket_count / total_rows) if total_rows else 0.0,
                    "status": "ok",
                    "reason": None,
                }
            )
            if bucket_count <= 0:
                continue
            bucket_df = joined.loc[bucket_mask].copy()
            baseline_metric_cache: Dict[str, Dict[str, Any]] = {}
            best_baseline_logloss = float("nan")
            for baseline_model in baseline_models:
                if baseline_model not in bucket_df.columns:
                    continue
                probs = pd.to_numeric(bucket_df[baseline_model], errors="coerce")
                valid = probs.notna().to_numpy()
                if int(valid.sum()) < 10:
                    continue
                metrics = binary_metrics(bucket_df.loc[valid, "y_true"].to_numpy(dtype=int), probs.loc[valid].to_numpy(dtype=float))
                baseline_metric_cache[baseline_model] = metrics
            if baseline_metric_cache:
                best_baseline_logloss = min(float(item["logloss"]) for item in baseline_metric_cache.values())
            for baseline_model, metrics in baseline_metric_cache.items():
                baseline_delta = float(best_baseline_logloss - float(metrics["logloss"])) if pd.notna(best_baseline_logloss) else float("nan")
                metrics_rows.append(
                    _metric_row(
                        axis=axis,
                        bucket=bucket,
                        model=baseline_model,
                        entry_type="baseline",
                        count=bucket_count,
                        coverage=float(bucket_count / total_rows) if total_rows else 0.0,
                        positive_rate=float(bucket_df["y_true"].mean()),
                        metrics=metrics,
                        baseline_logloss_delta=baseline_delta,
                    )
                )

            for model_name in focus_models:
                if model_name not in bucket_df.columns:
                    continue
                probs = pd.to_numeric(bucket_df[model_name], errors="coerce")
                valid = probs.notna().to_numpy()
                valid_count = int(valid.sum())
                if valid_count < 10:
                    continue
                y_true = bucket_df.loc[valid, "y_true"].to_numpy(dtype=int)
                model_probs = probs.loc[valid].to_numpy(dtype=float)
                metrics = binary_metrics(y_true, model_probs)
                baseline_delta = float(best_baseline_logloss - float(metrics["logloss"])) if pd.notna(best_baseline_logloss) else float("nan")
                metrics_rows.append(
                    _metric_row(
                        axis=axis,
                        bucket=bucket,
                        model=model_name,
                        entry_type="model",
                        count=valid_count,
                        coverage=float(valid_count / total_rows) if total_rows else 0.0,
                        positive_rate=float(np.mean(y_true)),
                        metrics=metrics,
                        baseline_logloss_delta=baseline_delta,
                    )
                )
                if valid_count >= min_bucket_rows:
                    month_df = monthly_binary_metrics(bucket_df.loc[valid, "ts"], y_true, model_probs)
                    if not month_df.empty:
                        month_df = month_df[month_df["count"].astype(int) >= min_month_rows].copy()
                        if not month_df.empty:
                            month_df["axis"] = axis
                            month_df["bucket"] = bucket
                            month_df["model"] = model_name
                            month_df["entry_type"] = "model"
                            temporal_rows.extend(month_df.to_dict(orient="records"))

            if bucket_count >= min_bucket_rows:
                for baseline_model in baseline_models:
                    if baseline_model not in bucket_df.columns:
                        continue
                    probs = pd.to_numeric(bucket_df[baseline_model], errors="coerce")
                    valid = probs.notna().to_numpy()
                    valid_count = int(valid.sum())
                    if valid_count < min_bucket_rows:
                        continue
                    month_df = monthly_binary_metrics(
                        bucket_df.loc[valid, "ts"],
                        bucket_df.loc[valid, "y_true"].to_numpy(dtype=int),
                        probs.loc[valid].to_numpy(dtype=float),
                    )
                    if not month_df.empty:
                        month_df = month_df[month_df["count"].astype(int) >= min_month_rows].copy()
                        if not month_df.empty:
                            month_df["axis"] = axis
                            month_df["bucket"] = bucket
                            month_df["model"] = baseline_model
                            month_df["entry_type"] = "baseline"
                            temporal_rows.extend(month_df.to_dict(orient="records"))

    metrics_df = pd.DataFrame(metrics_rows)
    if not metrics_df.empty:
        metrics_df = metrics_df.sort_values(["axis", "bucket", "entry_type", "logloss", "model"]).reset_index(drop=True)
    bucket_df = pd.DataFrame(bucket_rows)
    if not bucket_df.empty:
        bucket_df = bucket_df.sort_values(["axis", "bucket"]).reset_index(drop=True)
    temporal_df = pd.DataFrame(temporal_rows)
    if not temporal_df.empty:
        temporal_df = temporal_df.sort_values(["axis", "bucket", "model", "month"]).reset_index(drop=True)
    return metrics_df, bucket_df, temporal_df


def _build_regime_hypotheses(
    *,
    cfg: Dict[str, Any],
    metrics_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
    availability: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()
    focus_models = set(get_regime_analysis_config(cfg)["focus_models"])
    temporal_summary = _temporal_summary_rows(temporal_df)
    candidates = metrics_df[
        (metrics_df["entry_type"].astype(str) == "model")
        & (metrics_df["model"].astype(str).isin(focus_models))
        & (metrics_df["bucket"].astype(str) != "unknown")
        & (metrics_df["bucket"].astype(str) != "unavailable")
    ].copy()
    if candidates.empty:
        return pd.DataFrame()
    if not temporal_summary.empty:
        candidates = candidates.merge(
            temporal_summary,
            on=["axis", "bucket", "model", "entry_type"],
            how="left",
        )
    else:
        candidates["months"] = 0
        candidates["months_roc_auc_gt_0_5"] = 0
        candidates["stable_month_ratio"] = float("nan")
        candidates["best_month"] = None
        candidates["best_month_roc_auc"] = float("nan")
        candidates["worst_month"] = None
        candidates["worst_month_roc_auc"] = float("nan")
        candidates["worst_month_gap_vs_0_5"] = float("nan")
        candidates["best_to_worst_month_spread"] = float("nan")

    rows: List[Dict[str, Any]] = []
    for _, row in candidates.iterrows():
        axis = str(row["axis"])
        available = bool((availability.get(axis) or {}).get("available", False))
        stable_ratio = pd.to_numeric(pd.Series([row.get("stable_month_ratio")]), errors="coerce").iloc[0]
        delta = pd.to_numeric(pd.Series([row.get("baseline_logloss_delta")]), errors="coerce").iloc[0]
        roc_auc = pd.to_numeric(pd.Series([row.get("roc_auc")]), errors="coerce").iloc[0]
        worst_gap = pd.to_numeric(pd.Series([row.get("worst_month_gap_vs_0_5")]), errors="coerce").iloc[0]
        spread = pd.to_numeric(pd.Series([row.get("best_to_worst_month_spread")]), errors="coerce").iloc[0]
        if pd.notna(delta) and delta > 0 and pd.notna(roc_auc) and roc_auc > 0.5:
            hypothesis_type = "positive"
        elif (pd.notna(delta) and delta < 0) or (pd.notna(roc_auc) and roc_auc < 0.5):
            hypothesis_type = "negative"
        else:
            hypothesis_type = "neutral"
        if not available:
            verdict = "unavailable"
        elif pd.notna(stable_ratio) and stable_ratio >= 0.67 and pd.notna(delta) and delta > 0:
            verdict = "stable_edge"
        elif pd.notna(worst_gap) and worst_gap < -0.03:
            verdict = "unstable"
        elif pd.notna(delta) and delta < 0:
            verdict = "baseline_beats_model"
        else:
            verdict = "mixed"
        rows.append(
            {
                **row.to_dict(),
                "hypothesis_type": hypothesis_type,
                "regime_verdict": verdict,
                "summary_line": (
                    f"{axis}:{row['bucket']} -> model={row['model']} "
                    f"logloss_delta={float(delta) if pd.notna(delta) else float('nan'):+.6f} "
                    f"roc_auc={float(roc_auc) if pd.notna(roc_auc) else float('nan'):.4f} "
                    f"stable_ratio={float(stable_ratio) if pd.notna(stable_ratio) else float('nan'):.2f}"
                ),
                "regime_priority_score": float(delta) if pd.notna(delta) else float("-inf"),
                "regime_risk_score": float(spread) if pd.notna(spread) else float("nan"),
            }
        )
    hyp_df = pd.DataFrame(rows)
    if hyp_df.empty:
        return hyp_df
    positive = hyp_df[hyp_df["hypothesis_type"] == "positive"].sort_values(
        ["baseline_logloss_delta", "roc_auc", "stable_month_ratio", "count"],
        ascending=[False, False, False, False],
    )
    negative = hyp_df[hyp_df["hypothesis_type"] == "negative"].sort_values(
        ["baseline_logloss_delta", "roc_auc", "count"],
        ascending=[True, True, False],
    )
    neutral = hyp_df[hyp_df["hypothesis_type"] == "neutral"].sort_values(
        ["baseline_logloss_delta", "roc_auc"],
        ascending=[False, False],
    )
    ordered = pd.concat([positive, negative, neutral], ignore_index=True)
    ordered["hypothesis_rank"] = np.arange(1, len(ordered) + 1)
    return ordered


def build_regime_report_data(
    cfg: Dict[str, Any],
    payload: Dict[str, Any],
    *,
    holdout_predictions_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    task_name = str(payload.get("metadata", {}).get("task_name") or payload.get("parameters", {}).get("task", {}).get("task_name") or "binary_up_down")
    if task_name != "binary_up_down":
        return {
            "enabled": False,
            "metrics_df": pd.DataFrame(),
            "bucket_summary_df": pd.DataFrame(),
            "temporal_df": pd.DataFrame(),
            "hypotheses_df": pd.DataFrame(),
            "availability": {},
        }
    dataset_path = Path(payload.get("paths", {}).get("dataset_path", ""))
    if not dataset_path.exists():
        return {
            "enabled": False,
            "metrics_df": pd.DataFrame(),
            "bucket_summary_df": pd.DataFrame(),
            "temporal_df": pd.DataFrame(),
            "hypotheses_df": pd.DataFrame(),
            "availability": {},
        }
    if holdout_predictions_df is None:
        holdout_path = Path(payload.get("paths", {}).get("run_dir", "")) / "reports" / "tables" / "holdout_predictions.csv"
        if not holdout_path.exists():
            return {
                "enabled": False,
                "metrics_df": pd.DataFrame(),
                "bucket_summary_df": pd.DataFrame(),
                "temporal_df": pd.DataFrame(),
                "hypotheses_df": pd.DataFrame(),
                "availability": {},
            }
        holdout_predictions_df = pd.read_csv(holdout_path)

    holdout_predictions = holdout_predictions_df.copy()
    holdout_predictions["ts"] = pd.to_datetime(holdout_predictions["ts"], utc=True, errors="coerce")
    holdout_predictions = holdout_predictions.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    dataset_df = _read_dataset_subset(dataset_path, regime_required_columns())
    dataset_df["ts"] = pd.to_datetime(dataset_df["ts"], utc=True, errors="coerce")
    dataset_df = dataset_df.dropna(subset=["ts"]).sort_values("ts").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
    joined = holdout_predictions.merge(dataset_df, on="ts", how="left", sort=False)
    labels, availability = build_regime_labels(joined)
    joined = pd.concat([joined, labels], axis=1)
    metrics_df, bucket_df, temporal_df = _build_regime_metrics(cfg=cfg, payload=payload, joined=joined, availability=availability)
    hypotheses_df = _build_regime_hypotheses(cfg=cfg, metrics_df=metrics_df, temporal_df=temporal_df, availability=availability)
    positive = hypotheses_df[hypotheses_df["hypothesis_type"] == "positive"].head(3).copy() if not hypotheses_df.empty else pd.DataFrame()
    negative = hypotheses_df[hypotheses_df["hypothesis_type"] == "negative"].head(3).copy() if not hypotheses_df.empty else pd.DataFrame()
    unavailable_axes = [
        {"axis": axis, **info}
        for axis, info in availability.items()
        if not bool(info.get("available", False))
    ]
    return {
        "enabled": True,
        "joined_holdout_df": joined,
        "metrics_df": metrics_df,
        "bucket_summary_df": bucket_df,
        "temporal_df": temporal_df,
        "hypotheses_df": hypotheses_df,
        "top_positive_df": positive,
        "top_negative_df": negative,
        "availability": availability,
        "unavailable_axes": unavailable_axes,
    }


def build_regime_analysis_report(artifacts_dir: str | Path, *, logger=None) -> Dict[str, Any]:
    artifacts_dir = Path(artifacts_dir)
    reports_dir = ensure_dir(artifacts_dir / "experiments" / "reports")
    comparison_csv = reports_dir / "regime_followup_comparison.csv"
    family_json = reports_dir / "regime_followup_family.json"
    out_md = reports_dir / "regime_analysis.md"
    out_json = reports_dir / "regime_analysis.json"

    comp_df = pd.read_csv(comparison_csv) if comparison_csv.exists() else pd.DataFrame()
    family_payload: Dict[str, Any] = {}
    if family_json.exists():
        try:
            family_payload = json.loads(family_json.read_text(encoding="utf-8"))
        except Exception:
            family_payload = {}

    baseline_run_id = str(family_payload.get("baseline_run_id") or "")
    if not baseline_run_id:
        baseline_run_id = str(find_best_experiment_run(artifacts_dir, experiment_name="price_plus_macro", stage="ablation") or "")
    baseline_hypotheses = pd.DataFrame()
    if baseline_run_id:
        hyp_path = artifacts_dir / "runs" / baseline_run_id / "reports" / "tables" / "regime_hypotheses.csv"
        if hyp_path.exists():
            baseline_hypotheses = pd.read_csv(hyp_path)
    positive = baseline_hypotheses[baseline_hypotheses["hypothesis_type"].astype(str) == "positive"].head(3) if not baseline_hypotheses.empty else pd.DataFrame()
    negative = baseline_hypotheses[baseline_hypotheses["hypothesis_type"].astype(str) == "negative"].head(3) if not baseline_hypotheses.empty else pd.DataFrame()

    decision = "no_regime_promotion"
    experimental_profile = None
    candidate_row: Dict[str, Any] = {}
    baseline_row: Dict[str, Any] = {}
    if not comp_df.empty:
        comp_df["best_model_logloss"] = pd.to_numeric(comp_df["best_model_logloss"], errors="coerce")
        comp_df["stable_month_ratio"] = pd.to_numeric(comp_df["stable_month_ratio"], errors="coerce")
        comp_df["baseline_logloss_delta"] = pd.to_numeric(comp_df["baseline_logloss_delta"], errors="coerce")
        comp_df["retained_total_row_frac"] = pd.to_numeric(comp_df.get("retained_total_row_frac"), errors="coerce")
        comp_df["retained_holdout_rows"] = pd.to_numeric(comp_df.get("retained_holdout_rows"), errors="coerce")
        base = comp_df[comp_df["profile"].astype(str) == "price_plus_macro"].copy()
        if not base.empty:
            baseline_row = base.sort_values("best_model_logloss").iloc[0].to_dict()
            followups = comp_df[comp_df["profile"].astype(str) != "price_plus_macro"].copy()
            if not followups.empty:
                eligible = followups[
                    (followups["best_model_logloss"] <= float(baseline_row["best_model_logloss"]) - 0.001)
                    & (followups["stable_month_ratio"] >= 0.67)
                    & (followups["baseline_logloss_delta"] >= float(baseline_row.get("baseline_logloss_delta", float("-inf"))))
                    & (followups["retained_total_row_frac"] >= 0.25)
                    & (followups["retained_holdout_rows"] >= 600)
                ].copy()
                if not eligible.empty:
                    best = eligible.sort_values(["best_model_logloss", "stable_month_ratio"], ascending=[True, False]).iloc[0]
                    candidate_row = best.to_dict()
                    experimental_profile = str(best["profile"])
                    decision = "experimental_regime_candidate"

    payload = {
        "baseline_run_id": baseline_run_id,
        "decision": decision,
        "experimental_profile": experimental_profile,
        "baseline_row": baseline_row,
        "candidate_row": candidate_row,
        "positive_hypotheses": positive.to_dict(orient="records") if not positive.empty else [],
        "negative_hypotheses": negative.to_dict(orient="records") if not negative.empty else [],
        "skipped_profiles": family_payload.get("skipped_profiles", []),
    }
    atomic_write_json(payload, out_json)

    lines = [
        "# Regime Analysis",
        "",
        f"- baseline_run_id: {baseline_run_id or 'N/A'}",
        f"- decision: {decision}",
        f"- experimental_profile: {experimental_profile or 'N/A'}",
        "",
        "## Positive Hypotheses",
        _regime_md_table(positive, max_rows=10),
        "",
        "## Negative Hypotheses",
        _regime_md_table(negative, max_rows=10),
        "",
        "## Follow-up Results",
        _regime_md_table(comp_df, max_rows=20),
    ]
    skipped_profiles = family_payload.get("skipped_profiles", []) or []
    if skipped_profiles:
        lines.extend(["", "## Skipped Profiles"])
        for item in skipped_profiles:
            lines.append(f"- {item.get('profile')}: {item.get('reason')}")
    atomic_write_text("\n".join(lines) + "\n", out_md)
    if logger:
        logger.info(f"Regime analysis report written: {out_md}")
    return {
        "report_path": str(out_md),
        "json_path": str(out_json),
        "decision": decision,
        "experimental_profile": experimental_profile,
    }
