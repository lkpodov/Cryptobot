from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from cryptobot.utils import atomic_write_json, atomic_write_text, ensure_dir, find_latest_run_id, utc_now


def _append_recent_prediction(csv_path: Path, row: Dict[str, Any], max_rows: int = 500) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame([row])
    if csv_path.exists():
        try:
            old = pd.read_csv(csv_path)
            out = pd.concat([old, df_new], ignore_index=True)
        except Exception:
            out = df_new
    else:
        out = df_new
    if len(out) > max_rows:
        out = out.tail(max_rows).reset_index(drop=True)
    out.to_csv(csv_path, index=False)


def _predict_from_legacy_bundle(bundle: Dict[str, Any], X) -> tuple[float, Dict[str, float]]:
    member_probs: Dict[str, float] = {}
    probs_for_ens = []
    ens_members = set(bundle.get("ensemble", {}).get("members", []))
    for mem in bundle["members"]:
        name = mem["name"]
        model = mem["model"]
        calibrator = mem.get("calibrator")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X has feature names, but .* was fitted without feature names",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names, but .* was fitted with feature names",
                category=UserWarning,
            )
            p = model.predict_proba(X)[:, 1]
        p_cal = calibrator.transform(p) if calibrator is not None else p
        member_probs[name] = float(p_cal[0])
        if not ens_members or name in ens_members:
            probs_for_ens.append(float(p_cal[0]))
    if not probs_for_ens:
        probs_for_ens = list(member_probs.values())
    return float(np.mean(probs_for_ens)), member_probs


def predict_next(cfg: Dict[str, Any], run_id: Optional[str] = None, logger=None) -> Dict[str, Any]:
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    if run_id is None:
        run_id = find_latest_run_id(artifacts_dir)
    if run_id is None:
        raise FileNotFoundError(f"No runs found under {artifacts_dir / 'runs'}. Run train first.")

    run_dir = artifacts_dir / "runs" / run_id
    full_run_path = run_dir / "reports" / "FULL_RUN.json"
    task_name = "binary_up_down"
    if full_run_path.exists():
        try:
            payload = json.loads(full_run_path.read_text(encoding="utf-8"))
            task_name = str(
                payload.get("metadata", {}).get("task_name")
                or payload.get("parameters", {}).get("task", {}).get("task_name")
                or "binary_up_down"
            )
        except Exception:
            task_name = "binary_up_down"
    if task_name != "binary_up_down":
        raise ValueError(
            f"predict_next only supports binary_up_down production prediction; run {run_id} uses task={task_name}"
        )

    modern_model = run_dir / "models" / "binary_up_down" / "ensemble" / "model.joblib"
    legacy_bundle = run_dir / "models" / "binary_ensemble.joblib"
    if not modern_model.exists() and not legacy_bundle.exists():
        raise FileNotFoundError(f"Missing ensemble model for run {run_id}")

    data_dir = Path(cfg["paths"]["data_dir"])
    ds_path = data_dir / "processed" / cfg["features"].get("output_filename", "dataset_features.csv.gz")
    df = pd.read_csv(ds_path, compression="gzip" if str(ds_path).endswith(".gz") else None)
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts").drop_duplicates(subset=["ts"], keep="last")
    last = df.tail(1).iloc[0]
    asof = pd.to_datetime(last["ts"], utc=True)
    predict_for = asof + pd.Timedelta(hours=1)

    strategy = "legacy_mean"
    weights = None
    if modern_model.exists():
        ens_model = joblib.load(modern_model)
        feature_cols = getattr(ens_model, "feature_columns", None) or [c for c in df.columns if c not in ("ts", "ret_next")]
        X = last[feature_cols].to_frame().T.apply(pd.to_numeric, errors="coerce")
        p_up = float(ens_model.predict_up(X)[0])
        mem_map = ens_model.predict_member_map(X)
        member_probs = {k: float(v[0]) for k, v in mem_map.items()}
        strategy = str(getattr(ens_model, "strategy", "weighted_average"))
        weights = getattr(ens_model, "weights", None)
    else:
        bundle = joblib.load(legacy_bundle)
        feature_cols = bundle["feature_columns"]
        X = last[feature_cols].to_frame().T.apply(pd.to_numeric, errors="coerce")
        p_up, member_probs = _predict_from_legacy_bundle(bundle, X)

    p_up = float(np.clip(p_up, 1e-6, 1 - 1e-6))
    p_down = float(1.0 - p_up)
    pred = "UP" if p_up >= 0.5 else "DOWN"

    out = {
        "created_at_utc": utc_now().isoformat(),
        "run_id": run_id,
        "symbol": cfg["data"]["symbol"],
        "interval": cfg["data"]["interval"],
        "asof_utc": asof.isoformat(),
        "predict_for_utc": predict_for.isoformat(),
        "current_close": float(last.get("close", float("nan"))),
        "task": task_name,
        "proba": {"DOWN": p_down, "UP": p_up},
        "predicted": pred,
        "members": member_probs,
        "ensemble": {"strategy": strategy, "weights": weights},
        "source_dataset": str(ds_path),
        "run_dir": str(run_dir),
    }

    predictions_dir = ensure_dir(artifacts_dir / "predictions")
    atomic_write_json(out, predictions_dir / "latest.json")
    atomic_write_text(run_id + "\n", predictions_dir / "latest_run_id.txt")

    run_pred_dir = ensure_dir(run_dir / "predictions")
    atomic_write_json(out, run_pred_dir / "next.json")

    recent_row = {
        "created_at_utc": out["created_at_utc"],
        "run_id": run_id,
        "asof_utc": out["asof_utc"],
        "predict_for_utc": out["predict_for_utc"],
        "current_close": out["current_close"],
        "proba_down": out["proba"]["DOWN"],
        "proba_up": out["proba"]["UP"],
        "predicted": out["predicted"],
    }
    _append_recent_prediction(
        run_pred_dir / "recent_predictions.csv",
        recent_row,
        max_rows=int(cfg.get("predict", {}).get("recent_predictions_keep", 500)),
    )

    if logger:
        logger.info(f"Prediction saved to {predictions_dir / 'latest.json'}")
        logger.info(json.dumps(out, ensure_ascii=False, indent=2))
    return out
