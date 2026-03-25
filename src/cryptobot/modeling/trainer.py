from __future__ import annotations

import copy
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from cryptobot.experiment_utils import (
    build_experiment_registry_entry,
    find_best_experiment_run,
    upsert_experiment_registry_entry,
)
from cryptobot.logging_utils import attach_file_handler
from cryptobot.modeling.calibration import make_calibrator
from cryptobot.modeling.ensemble import EnsemblePredictor, fit_stacking_meta, weights_from_metric_losses
from cryptobot.modeling.metrics import binary_metrics, confidence_vs_outcome, monthly_binary_metrics, rolling_binary_metrics
from cryptobot.modeling.models import make_models
from cryptobot.modeling.optuna_tuning import tune_lightgbm_binary, tune_xgboost_binary
from cryptobot.modeling.splits import make_walk_forward_folds
from cryptobot.modeling.tasks import prepare_task_labeled_frame, resolve_active_task, validate_significant_move_guardrails
from cryptobot.regime_analysis import (
    DatasetFilterGuardrailError,
    apply_regime_dataset_filter,
    validate_regime_filter_guardrails,
)
from cryptobot.reporting.plots import save_binary_model_plots, save_feature_importance
from cryptobot.reporting.report import write_json, write_leaderboard, write_metrics_by_fold, write_table
from cryptobot.reporting.run_report import generate_run_reports
from cryptobot.self_check import run_self_check
from cryptobot.utils import atomic_write_json, ensure_dir, file_metadata, utc_now, write_latest_run_pointer


METRIC_COLUMNS = ["logloss", "brier", "ece", "roc_auc", "pr_auc", "accuracy", "balanced_accuracy"]


@dataclass
class BinaryFitBundle:
    name: str
    model: Any
    calibrator: Any
    calibration_method: str
    val_raw: np.ndarray
    val_cal: np.ndarray
    test_raw: Optional[np.ndarray]
    test_cal: Optional[np.ndarray]
    feature_importance: Optional[np.ndarray]


@dataclass
class EnsembleState:
    strategy_requested: str
    strategy_used: str
    weights: Dict[str, float]
    meta_model: Any
    member_order: List[str]
    validation_losses: Dict[str, float]


def _interval_to_timedelta(interval: str) -> pd.Timedelta:
    interval = str(interval).strip().lower()
    if interval.endswith("m"):
        return pd.Timedelta(minutes=int(interval[:-1]))
    if interval.endswith("h"):
        return pd.Timedelta(hours=int(interval[:-1]))
    if interval.endswith("d"):
        return pd.Timedelta(days=int(interval[:-1]))
    raise ValueError(f"Unsupported interval: {interval}")


def _steps_for_days(interval: str, days: int) -> int:
    td = _interval_to_timedelta(interval)
    steps = int(round(pd.Timedelta(days=int(days)) / td))
    return max(1, steps)


def _clip_proba(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 1e-6, 1 - 1e-6)


def _pip_freeze() -> str:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=False,
        )
        return (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    except Exception as e:
        return f"pip freeze failed: {e}"


def _write_env_snapshot(env_dir: Path) -> Dict[str, str]:
    ensure_dir(env_dir)
    python_file = env_dir / "python.txt"
    platform_file = env_dir / "platform.txt"
    pip_freeze_file = env_dir / "pip_freeze.txt"
    python_file.write_text(sys.version + "\n", encoding="utf-8")
    platform_file.write_text(platform.platform() + "\n", encoding="utf-8")
    pip_freeze_file.write_text(_pip_freeze(), encoding="utf-8")
    return {
        "python_file": str(python_file),
        "platform_file": str(platform_file),
        "pip_freeze_file": str(pip_freeze_file),
    }


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_calibration_method(cfg: Dict[str, Any], n_samples: int) -> str:
    cal_cfg = cfg.get("modeling", {}).get("calibration", {}) or {}
    method = str(cal_cfg.get("method", "platt")).strip().lower()
    min_samples_isotonic = int(cal_cfg.get("min_samples_isotonic", 5000) or 5000)
    if method == "auto":
        return "isotonic" if n_samples >= min_samples_isotonic else "platt"
    if method == "isotonic" and n_samples < min_samples_isotonic:
        return "platt"
    return method


def _safe_make_calibrator(method: str, y_true: np.ndarray, logger=None):
    y = np.asarray(y_true).astype(int)
    if len(y) < 20 or np.unique(y).size < 2:
        return None, "none"
    try:
        return make_calibrator(method), method
    except Exception as e:
        if logger:
            logger.warning(f"Unable to construct calibrator {method}: {e}")
        return None, "none"


def _fit_binary_member(
    *,
    model_spec,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: Optional[np.ndarray],
    cfg: Dict[str, Any],
    logger=None,
) -> BinaryFitBundle:
    fit_result = model_spec.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    val_raw = _clip_proba(model_spec.predict_proba(X_val)[:, 1])

    calibrator = None
    calibration_method = "none"
    method = _resolve_calibration_method(cfg, len(y_val))
    calibrator, calibration_method = _safe_make_calibrator(method, y_val, logger=logger)
    if calibrator is not None:
        try:
            calibrator.fit(val_raw, y_val)
            val_cal = _clip_proba(calibrator.transform(val_raw))
        except Exception as e:
            if logger:
                logger.warning(f"Calibration failed for {model_spec.name}, falling back to raw probabilities: {e}")
            calibrator = None
            calibration_method = "none"
            val_cal = val_raw
    else:
        val_cal = val_raw

    test_raw = None
    test_cal = None
    if X_test is not None and len(X_test) > 0:
        test_raw = _clip_proba(model_spec.predict_proba(X_test)[:, 1])
        test_cal = _clip_proba(calibrator.transform(test_raw)) if calibrator is not None else test_raw

    return BinaryFitBundle(
        name=str(model_spec.name),
        model=fit_result.model,
        calibrator=calibrator,
        calibration_method=calibration_method,
        val_raw=val_raw,
        val_cal=val_cal,
        test_raw=test_raw,
        test_cal=test_cal,
        feature_importance=model_spec.feature_importance(),
    )


def _metric_row(
    *,
    task: str,
    model: str,
    split: str,
    metrics: Dict[str, Any],
    primary_metric: str,
    entry_type: str = "model",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {"task": task, "model": model, "split": split, "entry_type": entry_type}
    for col in METRIC_COLUMNS:
        row[col] = float(metrics.get(col, float("nan")))
    row["score"] = float(row.get(primary_metric, row["logloss"]))
    if extra:
        row.update(extra)
    return row


def _aggregate_metric_rows(rows: List[Dict[str, Any]], *, split: str, primary_metric: str) -> List[Dict[str, Any]]:
    if not rows:
        return []
    df = pd.DataFrame(rows)
    group_cols = ["task", "model", "entry_type"]
    agg = df.groupby(group_cols, dropna=False)[METRIC_COLUMNS].mean(numeric_only=True).reset_index()
    agg["split"] = split
    agg["score"] = agg[primary_metric] if primary_metric in agg.columns else agg["logloss"]
    return agg.to_dict(orient="records")


def _select_ensemble_members(cv_summary_rows: List[Dict[str, Any]], top_k: int) -> List[str]:
    if not cv_summary_rows:
        return []
    df = pd.DataFrame(cv_summary_rows)
    if df.empty:
        return []
    df = df[(df["entry_type"] == "model") & (df["model"] != "ensemble")].sort_values("logloss")
    if df.empty:
        return []
    top_k = max(1, int(top_k or len(df)))
    return df["model"].astype(str).tolist()[:top_k]


def _build_ensemble_state(
    *,
    member_results: Dict[str, BinaryFitBundle],
    selected_members: List[str],
    y_val: np.ndarray,
    strategy_requested: str,
    random_state: int,
    logger=None,
) -> EnsembleState:
    member_names = [name for name in selected_members if name in member_results]
    if not member_names:
        member_names = sorted(member_results.keys())
    if not member_names:
        raise RuntimeError("No ensemble members available")

    validation_losses = {
        name: float(binary_metrics(y_val, member_results[name].val_raw)["logloss"])
        for name in member_names
    }
    weights = weights_from_metric_losses(validation_losses)

    strategy_requested = str(strategy_requested or "weighted_average").strip().lower()
    strategy_used = "weighted_average"
    meta_model = None
    if strategy_requested == "stacking" and len(member_names) >= 2:
        try:
            oof_df = pd.DataFrame({"y": np.asarray(y_val).astype(int)})
            for name in member_names:
                oof_df[name] = member_results[name].val_cal
            meta_model = fit_stacking_meta(oof_df, member_names, random_state=random_state)
            if meta_model is not None:
                strategy_used = "stacking"
        except Exception as e:
            if logger:
                logger.warning(f"Stacking meta-model failed, falling back to weighted average: {e}")

    return EnsembleState(
        strategy_requested=strategy_requested,
        strategy_used=strategy_used,
        weights=weights,
        meta_model=meta_model,
        member_order=list(member_names),
        validation_losses=validation_losses,
    )


def _combine_member_probabilities(
    member_predictions: Dict[str, np.ndarray],
    ensemble_state: EnsembleState,
) -> np.ndarray:
    names = [name for name in ensemble_state.member_order if name in member_predictions]
    if not names:
        names = list(member_predictions.keys())
    if not names:
        raise RuntimeError("No member predictions available")

    mat = np.column_stack([_clip_proba(member_predictions[name]) for name in names])
    if ensemble_state.strategy_used == "stacking" and ensemble_state.meta_model is not None:
        idx = [names.index(name) for name in ensemble_state.member_order if name in names]
        if idx:
            return _clip_proba(ensemble_state.meta_model.predict_proba(mat[:, idx])[:, 1])

    weights = ensemble_state.weights or {}
    if weights:
        w = np.asarray([float(weights.get(name, 0.0)) for name in names], dtype=float)
        if float(w.sum()) > 0:
            w = w / w.sum()
            return _clip_proba(np.average(mat, axis=1, weights=w))
    return _clip_proba(np.mean(mat, axis=1))


def _baseline_probabilities(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    reporting_cfg = cfg.get("reporting", {}) or {}
    pos = float(reporting_cfg.get("baseline_positive_proba", 0.55) or 0.55)
    neg = float(reporting_cfg.get("baseline_negative_proba", 0.45) or 0.45)
    neutral = 0.5

    def signal_to_proba(signal: pd.Series) -> np.ndarray:
        sig = pd.to_numeric(signal, errors="coerce")
        out = np.full(len(sig), neutral, dtype=float)
        out[sig >= 0] = pos
        out[sig < 0] = neg
        return _clip_proba(out)

    result: Dict[str, np.ndarray] = {
        "always_up": _clip_proba(np.full(len(df), pos, dtype=float)),
    }

    if "log_ret" in df.columns:
        prev_signal = pd.Series(df["log_ret"], index=df.index)
    elif "close" in df.columns:
        prev_signal = pd.Series(pd.to_numeric(df["close"], errors="coerce"), index=df.index).pct_change()
    else:
        prev_signal = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    result["prev_bar_sign"] = signal_to_proba(prev_signal)

    if "log_ret_mean_5" in df.columns:
        momentum_signal = pd.Series(df["log_ret_mean_5"], index=df.index)
    else:
        lag_cols = [c for c in ["log_ret", "log_ret_lag_1", "log_ret_lag_2", "log_ret_lag_3"] if c in df.columns]
        if lag_cols:
            momentum_signal = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in lag_cols}).mean(axis=1)
        else:
            momentum_signal = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    result["short_momentum_sign"] = signal_to_proba(momentum_signal)
    return result


def _prepare_effective_cfg(
    cfg: Dict[str, Any],
    *,
    X_tune_train: np.ndarray,
    y_tune_train: np.ndarray,
    X_tune_val: np.ndarray,
    y_tune_val: np.ndarray,
    logger=None,
) -> Dict[str, Any]:
    effective_cfg = copy.deepcopy(cfg)
    tuning_cfg = effective_cfg.get("modeling", {}).get("tuning", {}) or {}
    if not bool(tuning_cfg.get("enabled", False)):
        return effective_cfg

    n_trials = int(tuning_cfg.get("n_trials", 10) or 10)
    timeout_sec = int(tuning_cfg.get("timeout_sec", 300) or 300)
    models_cfg = effective_cfg["modeling"]["models"]

    if models_cfg.get("xgboost", {}).get("enabled", False):
        models_cfg["xgboost"] = tune_xgboost_binary(
            X_tune_train,
            y_tune_train,
            X_tune_val,
            y_tune_val,
            base_cfg=models_cfg["xgboost"],
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            logger=logger,
        )
    if models_cfg.get("lightgbm", {}).get("enabled", False):
        models_cfg["lightgbm"] = tune_lightgbm_binary(
            X_tune_train,
            y_tune_train,
            X_tune_val,
            y_tune_val,
            base_cfg=models_cfg["lightgbm"],
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            logger=logger,
        )
    return effective_cfg


def _fit_members_for_split(
    *,
    cfg: Dict[str, Any],
    feature_cols: List[str],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: Optional[np.ndarray],
    logger=None,
) -> Dict[str, BinaryFitBundle]:
    members: Dict[str, BinaryFitBundle] = {}
    for model_spec in make_models(cfg, n_classes=2, feature_names=feature_cols):
        try:
            bundle = _fit_binary_member(
                model_spec=model_spec,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                cfg=cfg,
                logger=logger,
            )
            members[bundle.name] = bundle
            if logger:
                logger.info(f"Fitted model {bundle.name}")
        except Exception as e:
            if logger:
                logger.warning(f"Model {getattr(model_spec, 'name', '<unknown>')} failed and will be skipped: {e}")
    if not members:
        raise RuntimeError("No models were successfully fitted.")
    return members


def _roll_windows(cfg: Dict[str, Any]) -> List[int]:
    values = cfg.get("reporting", {}).get("rolling_windows", [168, 720, 2160])
    out = []
    for value in values:
        try:
            ivalue = int(value)
        except Exception:
            continue
        if ivalue > 2:
            out.append(ivalue)
    return out or [168, 720, 2160]


def _confidence_thresholds(cfg: Dict[str, Any]) -> List[float]:
    values = cfg.get("reporting", {}).get("confidence_thresholds", [0.05, 0.1, 0.15])
    out = []
    for value in values:
        try:
            fvalue = float(value)
        except Exception:
            continue
        if fvalue >= 0:
            out.append(fvalue)
    return out or [0.05, 0.1, 0.15]


def _resolve_feature_selection(
    *,
    cfg: Dict[str, Any],
    artifacts_dir: Path,
    feature_cols: List[str],
    logger=None,
) -> tuple[List[str], Dict[str, Any], pd.DataFrame]:
    fs_cfg = cfg.get("feature_selection", {}) or {}
    if not bool(fs_cfg.get("enabled", False)):
        return list(feature_cols), {"enabled": False, "top_n": None}, pd.DataFrame()

    top_n = int(fs_cfg.get("top_n", 0) or 0)
    if top_n <= 0:
        return list(feature_cols), {"enabled": False, "top_n": None}, pd.DataFrame()

    source_run_id = fs_cfg.get("source_run_id")
    if not source_run_id and fs_cfg.get("source_experiment"):
        source_run_id = find_best_experiment_run(
            artifacts_dir,
            experiment_name=str(fs_cfg.get("source_experiment")),
            stage=str(fs_cfg.get("source_stage")) if fs_cfg.get("source_stage") else None,
        )
    if not source_run_id:
        raise FileNotFoundError("feature_selection enabled but no source_run_id/source_experiment could be resolved")

    fi_path = artifacts_dir / "runs" / str(source_run_id) / "reports" / "tables" / "feature_importance.csv"
    if not fi_path.exists():
        raise FileNotFoundError(f"Missing feature importance source: {fi_path}")

    fi_df = pd.read_csv(fi_path)
    if fi_df.empty:
        raise ValueError(f"Feature importance source is empty: {fi_path}")

    model_names = [str(x) for x in fs_cfg.get("models", ["lightgbm", "xgboost"]) if str(x).strip()]
    if model_names:
        fi_df = fi_df[fi_df["model"].astype(str).isin(model_names)].copy()
    if fi_df.empty:
        raise ValueError(f"No feature importance rows matched requested models in {fi_path}")

    agg_rows: List[pd.DataFrame] = []
    for model_name, sub in fi_df.groupby("model"):
        work = sub.copy()
        work["importance"] = pd.to_numeric(work["importance"], errors="coerce")
        work = work.dropna(subset=["importance"]).sort_values("importance", ascending=False).reset_index(drop=True)
        if work.empty:
            continue
        n = len(work)
        work["rank"] = np.arange(1, n + 1)
        work["rank_score"] = (n - work["rank"] + 1) / max(1, n)
        max_importance = float(work["importance"].max()) if n else 0.0
        work["importance_norm"] = work["importance"] / max(1e-12, max_importance)
        work["score"] = 0.7 * work["rank_score"] + 0.3 * work["importance_norm"]
        work["support"] = 1
        agg_rows.append(work[["feature", "score", "support"]])

    if not agg_rows:
        raise ValueError(f"Unable to derive feature selection scores from {fi_path}")

    scored = pd.concat(agg_rows, ignore_index=True)
    scored = (
        scored.groupby("feature", as_index=False)
        .agg(score=("score", "mean"), support=("support", "sum"))
        .sort_values(["support", "score", "feature"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    scored["selected_rank"] = np.arange(1, len(scored) + 1)
    selected = [f for f in scored["feature"].astype(str).tolist() if f in feature_cols][:top_n]
    if not selected:
        raise ValueError("Feature selection resolved zero usable features for current dataset")

    selected_df = scored[scored["feature"].astype(str).isin(selected)].copy().reset_index(drop=True)
    meta = {
        "enabled": True,
        "top_n": int(top_n),
        "source_run_id": str(source_run_id),
        "source_experiment": fs_cfg.get("source_experiment"),
        "source_stage": fs_cfg.get("source_stage"),
        "models": model_names,
        "selected_count": int(len(selected)),
        "source_path": str(fi_path),
    }
    if logger:
        logger.info(
            f"Feature selection active: selected {len(selected)} / {len(feature_cols)} features "
            f"from {source_run_id} using models={model_names}"
        )
    return selected, meta, selected_df


def _save_model_bundle(model_dir: Path, bundle: BinaryFitBundle) -> Dict[str, Any]:
    ensure_dir(model_dir)
    model_path = model_dir / "model.joblib"
    meta_path = model_dir / "meta.json"
    joblib.dump(bundle.model, model_path)
    calibrator_path = None
    if bundle.calibrator is not None:
        calibrator_path = model_dir / "calibrator.joblib"
        joblib.dump(bundle.calibrator, calibrator_path)
    meta = {
        "name": bundle.name,
        "calibration_method": bundle.calibration_method,
        "has_calibrator": bundle.calibrator is not None,
        "model_path": str(model_path),
        "calibrator_path": str(calibrator_path) if calibrator_path else None,
    }
    atomic_write_json(meta, meta_path)
    return meta


def _fit_deployment_members(
    *,
    cfg: Dict[str, Any],
    feature_cols: List[str],
    X_all: np.ndarray,
    y_all: np.ndarray,
    calib_size: int,
    logger=None,
) -> Dict[str, BinaryFitBundle]:
    calib_size = int(max(1, calib_size))
    if len(y_all) <= calib_size:
        raise ValueError("Not enough rows to fit deployment models with a calibration tail.")
    deploy_train_end = len(y_all) - calib_size
    return _fit_members_for_split(
        cfg=cfg,
        feature_cols=feature_cols,
        X_train=X_all[:deploy_train_end],
        y_train=y_all[:deploy_train_end],
        X_val=X_all[deploy_train_end:],
        y_val=y_all[deploy_train_end:],
        X_test=None,
        logger=logger,
    )


def train_all(
    cfg: Dict[str, Any],
    mode: str = "default",
    logger=None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    task_name = resolve_active_task(cfg)

    run_id = run_id or utc_now().strftime("%Y%m%d_%H%M%S")
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    data_dir = Path(cfg["paths"]["data_dir"])
    run_dir = ensure_dir(artifacts_dir / "runs" / run_id)
    reports_dir = ensure_dir(run_dir / "reports")
    tables_dir = ensure_dir(reports_dir / "tables")
    models_dir = ensure_dir(run_dir / "models" / task_name)
    plots_dir = ensure_dir(run_dir / "plots" / task_name)
    env_dir = ensure_dir(run_dir / "env")
    logs_dir = ensure_dir(run_dir / "logs")

    if logger:
        attach_file_handler(logger, logs_dir / "run.log", level="INFO")
        logger.info(f"Training run started: run_id={run_id}, mode={mode}")

    env_files = _write_env_snapshot(env_dir)
    dataset_path = data_dir / "processed" / cfg["features"].get("output_filename", "dataset_features.csv.gz")
    manifest_path = dataset_path.with_name(dataset_path.name.replace(".csv.gz", ".manifest.json").replace(".csv", ".manifest.json"))

    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset: {dataset_path}. Run features first.")

    df = pd.read_csv(dataset_path, compression="gzip" if str(dataset_path).endswith(".gz") else None)
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
    labeled, y_all, task_meta = prepare_task_labeled_frame(df, cfg, task_name)
    if labeled.empty:
        raise ValueError(f"Feature dataset has no labeled rows for task={task_name}.")
    labeled, y_all, dataset_filter_meta = apply_regime_dataset_filter(labeled, y_all, cfg)
    if labeled.empty:
        raise DatasetFilterGuardrailError(
            f"Dataset empty after dataset_filter for task={task_name}",
            meta=dict(dataset_filter_meta or {}),
        )

    dataset_feature_cols = [c for c in labeled.columns if c not in ("ts", "ret_next")]
    feature_cols, feature_selection_meta, selected_feature_df = _resolve_feature_selection(
        cfg=cfg,
        artifacts_dir=artifacts_dir,
        feature_cols=dataset_feature_cols,
        logger=logger,
    )
    X_all = labeled[feature_cols].to_numpy(dtype=float)
    X_all[~np.isfinite(X_all)] = np.nan
    ts_all = pd.to_datetime(labeled["ts"], utc=True).to_numpy()

    interval = str(cfg["data"]["interval"])
    holdout_days = int(cfg["modeling"]["holdout"].get("days", 180) or 180)
    final_calib_days = int(cfg["modeling"]["holdout"].get("final_calibration_days", 30) or 30)
    holdout_size = _steps_for_days(interval, holdout_days)
    final_calib_size = _steps_for_days(interval, final_calib_days)
    if holdout_size <= final_calib_size:
        raise ValueError("holdout.days must be greater than holdout.final_calibration_days")
    if len(labeled) <= holdout_size:
        raise ValueError("Not enough labeled rows for requested holdout split.")

    train_eval_end = len(labeled) - holdout_size
    hold_cal_start = train_eval_end
    hold_test_start = hold_cal_start + final_calib_size
    if hold_test_start >= len(labeled):
        raise ValueError("Final holdout test split is empty.")

    X_train_eval = X_all[:train_eval_end]
    y_train_eval = y_all[:train_eval_end]
    ts_train_eval = ts_all[:train_eval_end]

    X_hold_train = X_all[:train_eval_end]
    y_hold_train = y_all[:train_eval_end]
    X_hold_cal = X_all[hold_cal_start:hold_test_start]
    y_hold_cal = y_all[hold_cal_start:hold_test_start]
    X_hold_test = X_all[hold_test_start:]
    y_hold_test = y_all[hold_test_start:]
    ts_hold_test = ts_all[hold_test_start:]
    holdout_test_df = labeled.iloc[hold_test_start:].copy().reset_index(drop=True)
    validate_significant_move_guardrails(cfg=cfg, task_meta=task_meta, holdout_rows=len(y_hold_test))
    dataset_filter_meta = validate_regime_filter_guardrails(
        cfg=cfg,
        dataset_filter_meta=dataset_filter_meta,
        holdout_rows=len(y_hold_test),
    )

    effective_cfg = _prepare_effective_cfg(
        cfg,
        X_tune_train=X_hold_train,
        y_tune_train=y_hold_train,
        X_tune_val=X_hold_cal,
        y_tune_val=y_hold_cal,
        logger=logger,
    )

    primary_metric = str(effective_cfg["modeling"].get("selection", {}).get("primary_metric", "logloss"))
    top_k_for_ensemble = int(effective_cfg["modeling"].get("selection", {}).get("top_k_for_ensemble", 3) or 3)
    ensemble_strategy_requested = str(
        effective_cfg["modeling"].get("ensemble", {}).get("strategy", "weighted_average")
    ).strip().lower()
    seed = int(effective_cfg.get("project", {}).get("seed", 42) or 42)

    cv_cfg = effective_cfg["modeling"]["cv"]
    folds = make_walk_forward_folds(
        n_samples=len(X_train_eval),
        n_folds=int(cv_cfg.get("n_folds", 5) or 5),
        val_size=_steps_for_days(interval, int(cv_cfg.get("val_size_days", 30) or 30)),
        test_size=_steps_for_days(interval, int(cv_cfg.get("test_size_days", 30) or 30)),
        min_train_size=_steps_for_days(interval, int(cv_cfg.get("min_train_days", 365) or 365)),
    )
    if not folds:
        raise ValueError("Unable to construct walk-forward folds with current dataset and config.")

    fold_rows: List[Dict[str, Any]] = []
    fold_caches: List[Dict[str, Any]] = []
    for fold in folds:
        if logger:
            logger.info(f"CV fold {fold.fold}: train={len(fold.train_idx)} val={len(fold.val_idx)} test={len(fold.test_idx)}")
        fold_members = _fit_members_for_split(
            cfg=effective_cfg,
            feature_cols=feature_cols,
            X_train=X_train_eval[fold.train_idx],
            y_train=y_train_eval[fold.train_idx],
            X_val=X_train_eval[fold.val_idx],
            y_val=y_train_eval[fold.val_idx],
            X_test=X_train_eval[fold.test_idx],
            logger=logger,
        )

        for name, bundle in fold_members.items():
            if bundle.test_cal is None:
                continue
            metrics = binary_metrics(y_train_eval[fold.test_idx], bundle.test_cal)
            fold_rows.append(
                _metric_row(
                    task=task_name,
                    model=name,
                    split=f"fold_{fold.fold}",
                    metrics=metrics,
                    primary_metric=primary_metric,
                    entry_type="model",
                    extra={"fold": int(fold.fold), "calibration_method": bundle.calibration_method},
                )
            )

        baseline_map = _baseline_probabilities(labeled.iloc[fold.test_idx], effective_cfg)
        for name, probs in baseline_map.items():
            metrics = binary_metrics(y_train_eval[fold.test_idx], probs)
            fold_rows.append(
                _metric_row(
                    task=task_name,
                    model=name,
                    split=f"fold_{fold.fold}",
                    metrics=metrics,
                    primary_metric=primary_metric,
                    entry_type="baseline",
                    extra={"fold": int(fold.fold), "calibration_method": "baseline"},
                )
            )

        fold_caches.append(
            {
                "fold": fold,
                "member_results": fold_members,
                "y_val": y_train_eval[fold.val_idx],
                "y_test": y_train_eval[fold.test_idx],
                "ts_test": ts_train_eval[fold.test_idx],
            }
        )

    cv_base_rows = [row for row in fold_rows if row["entry_type"] == "model"]
    cv_base_summary = _aggregate_metric_rows(cv_base_rows, split="cv_mean", primary_metric=primary_metric)
    selected_members = _select_ensemble_members(cv_base_summary, top_k_for_ensemble)
    if logger:
        logger.info(f"Selected ensemble members from CV: {selected_members}")

    for cache in fold_caches:
        member_results = cache["member_results"]
        ensemble_state = _build_ensemble_state(
            member_results=member_results,
            selected_members=selected_members,
            y_val=cache["y_val"],
            strategy_requested=ensemble_strategy_requested,
            random_state=seed,
            logger=logger,
        )
        member_predictions = {
            name: bundle.test_cal
            for name, bundle in member_results.items()
            if bundle.test_cal is not None and name in ensemble_state.member_order
        }
        ensemble_proba = _combine_member_probabilities(member_predictions, ensemble_state)
        metrics = binary_metrics(cache["y_test"], ensemble_proba)
        fold_rows.append(
            _metric_row(
                task=task_name,
                model="ensemble",
                split=f"fold_{cache['fold'].fold}",
                metrics=metrics,
                primary_metric=primary_metric,
                entry_type="model",
                extra={
                    "fold": int(cache["fold"].fold),
                    "calibration_method": "member_calibrated",
                    "ensemble_strategy": ensemble_state.strategy_used,
                },
            )
        )

    cv_summary_rows = _aggregate_metric_rows(fold_rows, split="cv_mean", primary_metric=primary_metric)

    holdout_members = _fit_members_for_split(
        cfg=effective_cfg,
        feature_cols=feature_cols,
        X_train=X_hold_train,
        y_train=y_hold_train,
        X_val=X_hold_cal,
        y_val=y_hold_cal,
        X_test=X_hold_test,
        logger=logger,
    )
    holdout_state = _build_ensemble_state(
        member_results=holdout_members,
        selected_members=selected_members,
        y_val=y_hold_cal,
        strategy_requested=ensemble_strategy_requested,
        random_state=seed,
        logger=logger,
    )

    holdout_rows: List[Dict[str, Any]] = []
    calibration_rows: List[Dict[str, Any]] = []
    confidence_rows: List[Dict[str, Any]] = []
    feature_importance_rows: List[Dict[str, Any]] = []
    monthly_rows: List[Dict[str, Any]] = []
    rolling_metric_tables: Dict[str, str] = {}
    plot_manifest: Dict[str, Dict[str, str]] = {}
    holdout_predictions = pd.DataFrame({"ts": pd.to_datetime(ts_hold_test, utc=True), "y_true": y_hold_test})

    rolling_windows = _roll_windows(effective_cfg)
    thresholds = _confidence_thresholds(effective_cfg)
    top_features = int(effective_cfg.get("reporting", {}).get("top_features", 20) or 20)

    for name, bundle in holdout_members.items():
        if bundle.test_cal is None:
            continue
        metrics = binary_metrics(y_hold_test, bundle.test_cal)
        holdout_rows.append(
            _metric_row(
                task=task_name,
                model=name,
                split="holdout",
                metrics=metrics,
                primary_metric=primary_metric,
                entry_type="model",
                extra={"calibration_method": bundle.calibration_method},
            )
        )
        holdout_predictions[name] = bundle.test_cal

        raw_val_metrics = binary_metrics(y_hold_cal, bundle.val_raw)
        cal_val_metrics = binary_metrics(y_hold_cal, bundle.val_cal)
        calibration_rows.append(
            {
                "task": task_name,
                "model": name,
                "calibration_method": bundle.calibration_method,
                "split": "holdout_calibration",
                "n_rows": int(len(y_hold_cal)),
                "raw_logloss": float(raw_val_metrics["logloss"]),
                "calibrated_logloss": float(cal_val_metrics["logloss"]),
                "raw_brier": float(raw_val_metrics["brier"]),
                "calibrated_brier": float(cal_val_metrics["brier"]),
                "raw_ece": float(raw_val_metrics["ece"]),
                "calibrated_ece": float(cal_val_metrics["ece"]),
            }
        )

        for row in confidence_vs_outcome(y_hold_test, bundle.test_cal, thresholds):
            confidence_rows.append({"model": name, **row})
        monthly_df = monthly_binary_metrics(ts_hold_test, y_hold_test, bundle.test_cal)
        if not monthly_df.empty:
            monthly_df["model"] = name
            monthly_df["entry_type"] = "model"
            monthly_rows.extend(monthly_df.to_dict(orient="records"))

        rolling_df = rolling_binary_metrics(ts_hold_test, y_hold_test, bundle.test_cal, rolling_windows)
        rolling_path = tables_dir / f"rolling_{name}.csv"
        write_table(rolling_df, rolling_path)
        rolling_metric_tables[name] = str(rolling_path)

        model_plot_dir = plots_dir / name
        plot_manifest[name] = save_binary_model_plots(
            y_hold_test,
            bundle.test_cal,
            rolling_df,
            model_plot_dir,
            title_prefix=f"{name}: ",
        )
        if bundle.feature_importance is not None:
            save_feature_importance(
                feature_cols,
                np.asarray(bundle.feature_importance, dtype=float),
                model_plot_dir / "feature_importance.png",
                title=f"{name}: feature importance",
                top_n=top_features,
            )
            plot_manifest[name]["feature_importance"] = str(model_plot_dir / "feature_importance.png")
            for feature, importance in zip(feature_cols, np.asarray(bundle.feature_importance, dtype=float)):
                feature_importance_rows.append(
                    {
                        "task": task_name,
                        "model": name,
                        "feature": feature,
                        "importance": float(importance),
                    }
                )

    holdout_member_predictions = {
        name: bundle.test_cal
        for name, bundle in holdout_members.items()
        if bundle.test_cal is not None and name in holdout_state.member_order
    }
    holdout_ensemble_proba = _combine_member_probabilities(holdout_member_predictions, holdout_state)
    holdout_predictions["ensemble"] = holdout_ensemble_proba
    ensemble_metrics = binary_metrics(y_hold_test, holdout_ensemble_proba)
    holdout_rows.append(
        _metric_row(
            task=task_name,
            model="ensemble",
            split="holdout",
            metrics=ensemble_metrics,
            primary_metric=primary_metric,
            entry_type="model",
            extra={
                "calibration_method": "member_calibrated",
                "ensemble_strategy": holdout_state.strategy_used,
            },
        )
    )
    for row in confidence_vs_outcome(y_hold_test, holdout_ensemble_proba, thresholds):
        confidence_rows.append({"model": "ensemble", **row})
    ensemble_monthly = monthly_binary_metrics(ts_hold_test, y_hold_test, holdout_ensemble_proba)
    if not ensemble_monthly.empty:
        ensemble_monthly["model"] = "ensemble"
        ensemble_monthly["entry_type"] = "model"
        monthly_rows.extend(ensemble_monthly.to_dict(orient="records"))
    ensemble_rolling = rolling_binary_metrics(ts_hold_test, y_hold_test, holdout_ensemble_proba, rolling_windows)
    ensemble_rolling_path = tables_dir / "rolling_ensemble.csv"
    write_table(ensemble_rolling, ensemble_rolling_path)
    rolling_metric_tables["ensemble"] = str(ensemble_rolling_path)
    plot_manifest["ensemble"] = save_binary_model_plots(
        y_hold_test,
        holdout_ensemble_proba,
        ensemble_rolling,
        plots_dir / "ensemble",
        title_prefix="ensemble: ",
    )

    holdout_baselines = _baseline_probabilities(holdout_test_df, effective_cfg)
    for name, probs in holdout_baselines.items():
        holdout_predictions[name] = probs
        metrics = binary_metrics(y_hold_test, probs)
        holdout_rows.append(
            _metric_row(
                task=task_name,
                model=name,
                split="holdout",
                metrics=metrics,
                primary_metric=primary_metric,
                entry_type="baseline",
                extra={"calibration_method": "baseline"},
            )
        )
        for row in confidence_vs_outcome(y_hold_test, probs, thresholds):
            confidence_rows.append({"model": name, **row})
        baseline_monthly = monthly_binary_metrics(ts_hold_test, y_hold_test, probs)
        if not baseline_monthly.empty:
            baseline_monthly["model"] = name
            baseline_monthly["entry_type"] = "baseline"
            monthly_rows.extend(baseline_monthly.to_dict(orient="records"))

    leaderboard_rows = cv_summary_rows + holdout_rows
    leaderboard_df = pd.DataFrame(leaderboard_rows)
    if not leaderboard_df.empty:
        leaderboard_df = leaderboard_df.sort_values(["split", "score", "model"], na_position="last")

    fold_df = pd.DataFrame(fold_rows)
    if not fold_df.empty:
        fold_df = fold_df.sort_values(["fold", "entry_type", "model"])

    feature_importance_df = pd.DataFrame(feature_importance_rows)
    if not feature_importance_df.empty:
        feature_importance_df = feature_importance_df.sort_values(["model", "importance"], ascending=[True, False])
    monthly_df = pd.DataFrame(monthly_rows)
    if not monthly_df.empty:
        monthly_df = monthly_df.sort_values(["model", "month"])

    calibration_df = pd.DataFrame(calibration_rows)
    if not calibration_df.empty:
        calibration_df = calibration_df.sort_values(["model"])

    confidence_df = pd.DataFrame(confidence_rows)
    if not confidence_df.empty:
        confidence_df = confidence_df.sort_values(["model", "threshold"])
    holdout_predictions = holdout_predictions.sort_values("ts").reset_index(drop=True)

    write_leaderboard(leaderboard_df.to_dict(orient="records"), tables_dir / "leaderboard.csv")
    write_metrics_by_fold(fold_df.to_dict(orient="records"), tables_dir / "fold_metrics.csv")
    write_table(feature_importance_df, tables_dir / "feature_importance.csv")
    write_table(monthly_df, tables_dir / "monthly_metrics.csv")
    write_table(calibration_df, tables_dir / "calibration_summary.csv")
    write_table(confidence_df, tables_dir / "confidence_summary.csv")
    write_table(holdout_predictions, tables_dir / "holdout_predictions.csv")
    if not selected_feature_df.empty:
        write_table(selected_feature_df, tables_dir / "selected_features.csv")

    deployment_members = _fit_deployment_members(
        cfg=effective_cfg,
        feature_cols=feature_cols,
        X_all=X_all,
        y_all=y_all,
        calib_size=final_calib_size,
        logger=logger,
    )
    deployment_state = _build_ensemble_state(
        member_results=deployment_members,
        selected_members=selected_members,
        y_val=y_all[len(y_all) - final_calib_size :],
        strategy_requested=ensemble_strategy_requested,
        random_state=seed,
        logger=logger,
    )

    saved_model_meta: Dict[str, Any] = {}
    for name, bundle in deployment_members.items():
        saved_model_meta[name] = _save_model_bundle(models_dir / name, bundle)

    deployment_ensemble = EnsemblePredictor(
        members=[
            {
                "name": name,
                "model": deployment_members[name].model,
                "calibrator": deployment_members[name].calibrator,
            }
            for name in deployment_state.member_order
            if name in deployment_members
        ],
        strategy=deployment_state.strategy_used,
        weights=deployment_state.weights,
        meta_model=deployment_state.meta_model,
        member_order=deployment_state.member_order,
        feature_columns=list(feature_cols),
    )
    ensemble_dir = ensure_dir(models_dir / "ensemble")
    ensemble_model_path = ensemble_dir / "model.joblib"
    joblib.dump(deployment_ensemble, ensemble_model_path)
    atomic_write_json(
        {
            "strategy_requested": deployment_state.strategy_requested,
            "strategy_used": deployment_state.strategy_used,
            "weights": deployment_state.weights,
            "member_order": deployment_state.member_order,
            "validation_losses": deployment_state.validation_losses,
            "feature_columns": feature_cols,
        },
        ensemble_dir / "meta.json",
    )

    metrics_summary = {
        "run_id": run_id,
        "created_at_utc": utc_now().isoformat(),
        "task_name": task_name,
        "task_threshold": task_meta.get("threshold"),
        "task_retained_row_frac": task_meta.get("retained_row_frac"),
        "task_total_candidate_rows": task_meta.get("total_candidate_rows"),
        "dataset_filter_kind": dataset_filter_meta.get("kind"),
        "dataset_filter_axis": dataset_filter_meta.get("axis"),
        "dataset_filter_status": dataset_filter_meta.get("status"),
        "dataset_filter_retained_total_row_frac": dataset_filter_meta.get("retained_total_row_frac"),
        "dataset_filter_retained_holdout_rows": dataset_filter_meta.get("retained_holdout_rows"),
        "rows_labeled": int(len(labeled)),
        "rows_train_eval": int(train_eval_end),
        "rows_holdout_calibration": int(len(y_hold_cal)),
        "rows_holdout_test": int(len(y_hold_test)),
        "selected_ensemble_members": selected_members,
        "holdout_ensemble_strategy": holdout_state.strategy_used,
        "deployment_ensemble_strategy": deployment_state.strategy_used,
        "deployment_ensemble_weights": deployment_state.weights,
        "best_holdout_model": leaderboard_df[
            (leaderboard_df["split"] == "holdout") & (leaderboard_df["entry_type"] == "model")
        ].sort_values("logloss").head(1).to_dict(orient="records"),
        "best_holdout_baseline": leaderboard_df[
            (leaderboard_df["split"] == "holdout") & (leaderboard_df["entry_type"] == "baseline")
        ].sort_values("logloss").head(1).to_dict(orient="records"),
    }
    write_json(metrics_summary, tables_dir / "metrics_summary.json")

    feature_manifest = _read_json(manifest_path)
    data_manifest = dict(feature_manifest)
    data_manifest["run_id"] = run_id
    data_manifest["dataset"] = file_metadata(dataset_path)
    data_manifest["feature_manifest_path"] = str(manifest_path)
    data_manifest["data_start_utc"] = data_manifest.get("ts_start_utc")
    data_manifest["data_end_utc"] = data_manifest.get("ts_end_utc")

    payload: Dict[str, Any] = {
        "metadata": {
            "run_id": run_id,
            "created_at_utc": utc_now().isoformat(),
            "mode": mode,
            "symbol": cfg["data"]["symbol"],
            "interval": cfg["data"]["interval"],
            "task_name": task_name,
            "experiment": effective_cfg.get("experiment", {}) or {},
        },
        "paths": {
            "run_dir": str(run_dir),
            "dataset_path": str(dataset_path),
            "tables_dir": str(tables_dir),
            "models_dir": str(models_dir),
            "plots_dir": str(plots_dir),
        },
        "env_files": env_files,
        "parameters": {
            "holdout_days": holdout_days,
            "final_calib_days": final_calib_days,
            "calibration_method_default": str(effective_cfg["modeling"].get("calibration", {}).get("method", "platt")),
            "ensemble_strategy_requested": ensemble_strategy_requested,
            "ensemble_strategy_used": holdout_state.strategy_used,
            "deployment_ensemble_strategy": deployment_state.strategy_used,
            "ensemble_weights": holdout_state.weights,
            "deployment_ensemble_weights": deployment_state.weights,
            "ensemble_member_order": holdout_state.member_order,
            "top_k_for_ensemble": top_k_for_ensemble,
            "n_folds": len(folds),
            "dataset_feature_count": int(len(dataset_feature_cols)),
            "model_feature_count": int(len(feature_cols)),
            "feature_columns_used": list(feature_cols),
            "feature_selection": feature_selection_meta,
            "task": task_meta,
            "dataset_filter": dataset_filter_meta,
        },
        "rows_labeled": int(len(labeled)),
        "split_sizes": {
            "train_eval": int(train_eval_end),
            "holdout_calibration": int(len(y_hold_cal)),
            "holdout_test": int(len(y_hold_test)),
        },
        "data_manifest": data_manifest,
        "leaderboard": leaderboard_df.to_dict(orient="records"),
        "fold_metrics": fold_df.to_dict(orient="records"),
        "feature_importance_summary": feature_importance_df.to_dict(orient="records"),
        "monthly_metrics_summary": monthly_df.to_dict(orient="records"),
        "calibration_summary": calibration_df.to_dict(orient="records"),
        "confidence_summary": confidence_df.to_dict(orient="records"),
        "rolling_metric_tables": rolling_metric_tables,
        "plots": plot_manifest,
        "saved_models": {
            "members": saved_model_meta,
            "ensemble": {
                "model_path": str(ensemble_model_path),
                "members": deployment_state.member_order,
                "weights": deployment_state.weights,
                "strategy": deployment_state.strategy_used,
            },
        },
    }

    full_run_path = reports_dir / "FULL_RUN.json"
    atomic_write_json(payload, full_run_path)
    report_result = generate_run_reports(effective_cfg, run_id=run_id, payload=payload, logger=logger)
    registry_entry = build_experiment_registry_entry(effective_cfg, payload, report_result)
    if registry_entry:
        upsert_experiment_registry_entry(artifacts_dir, registry_entry)

    if task_name == "binary_up_down":
        write_latest_run_pointer(artifacts_dir, run_id)
    self_check = run_self_check(
        effective_cfg,
        run_id=run_id,
        logger=logger,
        require_latest_prediction=False,
        task_name=task_name,
    )
    if not self_check["ok"]:
        raise RuntimeError(f"Self-check failed for run {run_id}")

    result = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "reports_dir": str(reports_dir),
        "models_dir": str(models_dir),
        "plots_dir": str(plots_dir),
        "task_name": task_name,
        "summary_path": report_result["summary_path"],
        "master_report_path": report_result["master_report_path"],
        "self_check_ok": bool(self_check["ok"]),
    }
    if logger:
        logger.info(f"Training run complete: {result}")
    return result
