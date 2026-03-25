from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, proba_up: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(proba_up).astype(float), 1e-6, 1 - 1e-6)
    bins = np.linspace(0.0, 1.0, int(max(2, n_bins)) + 1)
    idx = np.digitize(p, bins) - 1
    ece = 0.0
    n = len(p)
    if n == 0:
        return float("nan")
    for b in range(len(bins) - 1):
        m = idx == b
        if not np.any(m):
            continue
        acc = y[m].mean()
        conf = p[m].mean()
        ece += float(np.abs(acc - conf) * (m.sum() / n))
    return float(ece)


def calibration_bins(y_true: np.ndarray, proba_up: np.ndarray, n_bins: int = 10) -> List[Dict[str, Any]]:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(proba_up).astype(float), 1e-6, 1 - 1e-6)
    bins = np.linspace(0.0, 1.0, int(max(2, n_bins)) + 1)
    idx = np.digitize(p, bins) - 1
    out: List[Dict[str, Any]] = []
    for b in range(len(bins) - 1):
        m = idx == b
        if not np.any(m):
            continue
        out.append(
            {
                "bin_left": float(bins[b]),
                "bin_right": float(bins[b + 1]),
                "count": int(m.sum()),
                "confidence_mean": float(p[m].mean()),
                "accuracy_mean": float(y[m].mean()),
            }
        )
    return out


def binary_metrics(y_true: np.ndarray, proba_up: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    proba_up = np.clip(np.asarray(proba_up).astype(float), 1e-6, 1 - 1e-6)
    y_pred = (proba_up >= 0.5).astype(int)

    out: Dict[str, Any] = {}
    out["logloss"] = float(log_loss(y_true, np.column_stack([1 - proba_up, proba_up])))
    out["brier"] = float(brier_score_loss(y_true, proba_up))
    out["ece"] = float(expected_calibration_error(y_true, proba_up, n_bins=10))
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, proba_up))
    except Exception:
        out["roc_auc"] = float("nan")
    try:
        out["pr_auc"] = float(average_precision_score(y_true, proba_up))
    except Exception:
        out["pr_auc"] = float("nan")
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    out["calibration_bins"] = calibration_bins(y_true, proba_up, n_bins=10)
    return out


def multiclass_metrics(y_true: np.ndarray, proba: np.ndarray, labels: List[int]) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba).astype(float)
    out: Dict[str, Any] = {}
    out["logloss"] = float(log_loss(y_true, proba, labels=labels))
    y_pred = np.argmax(proba, axis=1)
    out["macro_f1"] = float(f1_score(y_true, y_pred, average="macro"))
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out


def _rolling_metric_block(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y_pred = (p >= 0.5).astype(int)
    out = {
        "logloss": float(log_loss(y, np.column_stack([1 - p, p]))),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, y_pred)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y, p))
    except Exception:
        out["roc_auc"] = float("nan")
    return out


def rolling_binary_metrics(
    ts: np.ndarray,
    y_true: np.ndarray,
    proba_up: np.ndarray,
    windows: List[int],
) -> pd.DataFrame:
    ts = pd.to_datetime(ts, utc=True)
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(proba_up).astype(float), 1e-6, 1 - 1e-6)
    rows: List[Dict[str, Any]] = []

    for w in windows:
        w = int(w)
        if w <= 2:
            continue
        for i in range(w - 1, len(y)):
            ys = y[i - w + 1 : i + 1]
            ps = p[i - w + 1 : i + 1]
            block = _rolling_metric_block(ys, ps)
            row = {"ts": ts[i], "window": int(w)}
            row.update(block)
            rows.append(row)
    return pd.DataFrame(rows)


def monthly_binary_metrics(
    ts: np.ndarray,
    y_true: np.ndarray,
    proba_up: np.ndarray,
) -> pd.DataFrame:
    ts_idx = pd.to_datetime(ts, utc=True, errors="coerce")
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(proba_up).astype(float), 1e-6, 1 - 1e-6)
    df = pd.DataFrame({"ts": ts_idx, "y_true": y, "proba_up": p}).dropna(subset=["ts"]).copy()
    if df.empty:
        return pd.DataFrame()
    # Avoid dropping timezone info via Period conversion; month labels are enough here.
    df["month"] = df["ts"].dt.strftime("%Y-%m")
    rows: List[Dict[str, Any]] = []
    for month, sub in df.groupby("month", sort=True):
        block = _rolling_metric_block(
            sub["y_true"].to_numpy(dtype=int),
            sub["proba_up"].to_numpy(dtype=float),
        )
        rows.append(
            {
                "month": str(month),
                "month_start_utc": pd.Timestamp(sub["ts"].min()).isoformat(),
                "month_end_utc": pd.Timestamp(sub["ts"].max()).isoformat(),
                "count": int(len(sub)),
                "positive_rate": float(sub["y_true"].mean()),
                **block,
            }
        )
    return pd.DataFrame(rows)


def confidence_vs_outcome(
    y_true: np.ndarray,
    proba_up: np.ndarray,
    thresholds: List[float],
) -> List[Dict[str, Any]]:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(proba_up).astype(float), 1e-6, 1 - 1e-6)
    conf = np.abs(p - 0.5)
    out: List[Dict[str, Any]] = []
    for t in thresholds:
        m = conf > float(t)
        coverage = float(m.mean()) if len(m) else 0.0
        row: Dict[str, Any] = {"threshold": float(t), "coverage": coverage, "count": int(m.sum())}
        if m.sum() < 10:
            row.update({"accuracy": float("nan"), "logloss": float("nan"), "brier": float("nan"), "roc_auc": float("nan"), "status": "too_few_samples"})
        else:
            block = _rolling_metric_block(y[m], p[m])
            row.update(block)
            row["status"] = "ok"
        out.append(row)
    return out
