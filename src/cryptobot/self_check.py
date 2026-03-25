from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd


def _check_file_non_empty(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def _resolve_report_path(reports_dir: Path, value: str | None) -> Path | None:
    if not value:
        return None
    p = Path(value)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    return reports_dir / p


def _load_probe_matrix(ds_path: Path) -> Tuple[pd.DataFrame | None, List[str]]:
    if not ds_path.exists():
        return None, []
    df = pd.read_csv(ds_path, compression="gzip" if str(ds_path).endswith(".gz") else None)
    feature_cols = [c for c in df.columns if c not in ("ts", "ret_next")]
    if len(df) < 10 or not feature_cols:
        return None, feature_cols
    x10 = df[feature_cols].head(10).apply(pd.to_numeric, errors="coerce")
    return x10, feature_cols


def run_self_check(
    cfg: Dict[str, Any],
    run_id: str,
    logger=None,
    require_latest_prediction: bool = False,
    task_name: str | None = None,
) -> Dict[str, Any]:
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    data_dir = Path(cfg["paths"]["data_dir"])
    run_dir = artifacts_dir / "runs" / run_id
    reports_dir = run_dir / "reports"
    tables_dir = reports_dir / "tables"
    models_root = run_dir / "models" / "binary_up_down"
    plots_root = run_dir / "plots" / "binary_up_down"
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str = ""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if logger:
            level = logger.info if ok else logger.error
            level(f"[self-check] {name}: {'OK' if ok else 'FAIL'} {detail}")

    add("run_dir_exists", run_dir.exists(), str(run_dir))
    add("run_dir_non_empty", run_dir.exists() and any(run_dir.rglob("*")), str(run_dir))

    ds_path = data_dir / "processed" / cfg["features"].get("output_filename", "dataset_features.csv.gz")
    x10_full, dataset_feature_cols = _load_probe_matrix(ds_path)
    x10 = x10_full
    add("dataset_for_probe_ready", x10 is not None, str(ds_path))

    full_run_path = reports_dir / "FULL_RUN.json"
    summary_path = reports_dir / "SUMMARY.md"
    master_path = reports_dir / "MASTER_REPORT.md"
    add("summary_report_exists", _check_file_non_empty(summary_path), str(summary_path))
    add("master_report_exists", _check_file_non_empty(master_path), str(master_path))
    add("full_run_exists", _check_file_non_empty(full_run_path), str(full_run_path))

    full_payload: Dict[str, Any] = {}
    if full_run_path.exists():
        try:
            full_payload = json.loads(full_run_path.read_text(encoding="utf-8"))
            add("full_run_parse", True, f"keys={list(full_payload.keys())[:8]}")
            payload_run_id = str(full_payload.get("metadata", {}).get("run_id"))
            add("full_run_run_id_matches", payload_run_id == str(run_id), f"payload_run_id={payload_run_id}")
            payload_task_name = str(
                task_name
                or full_payload.get("metadata", {}).get("task_name")
                or full_payload.get("parameters", {}).get("task", {}).get("task_name")
                or "binary_up_down"
            )
            models_root = run_dir / "models" / payload_task_name
            plots_root = run_dir / "plots" / payload_task_name
            add("full_run_task_name", True, payload_task_name)
            selected_feature_cols = full_payload.get("parameters", {}).get("feature_columns_used") or dataset_feature_cols
            if x10_full is not None:
                missing_probe = [c for c in selected_feature_cols if c not in x10_full.columns]
                if missing_probe:
                    add("dataset_probe_feature_subset", False, f"missing={missing_probe[:5]}")
                    x10 = None
                else:
                    x10 = x10_full[selected_feature_cols].copy()
                    add("dataset_probe_feature_subset", True, f"features={len(selected_feature_cols)}")
        except Exception as e:
            add("full_run_parse", False, str(e))

    for table_name in [
        "leaderboard.csv",
        "fold_metrics.csv",
        "feature_importance.csv",
        "monthly_metrics.csv",
        "calibration_summary.csv",
        "confidence_summary.csv",
        "holdout_predictions.csv",
        "metrics_summary.json",
    ]:
        table_path = tables_dir / table_name
        add(f"table:{table_name}", _check_file_non_empty(table_path), str(table_path))
    if full_payload.get("parameters", {}).get("feature_selection", {}).get("enabled"):
        selected_path = tables_dir / "selected_features.csv"
        add("table:selected_features.csv", _check_file_non_empty(selected_path), str(selected_path))

    if models_root.exists():
        model_dirs = sorted([p for p in models_root.iterdir() if p.is_dir()])
        add("models_root_exists", True, str(models_root))
        for model_dir in model_dirs:
            mname = model_dir.name
            model_path = model_dir / "model.joblib"
            add(f"model_file:{mname}", _check_file_non_empty(model_path), str(model_path))
            if model_path.exists() and x10 is not None:
                try:
                    model = joblib.load(model_path)
                    if hasattr(model, "predict_proba"):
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
                            proba = model.predict_proba(x10)
                        ok = hasattr(proba, "shape") and tuple(proba.shape) == (10, 2)
                        add(f"predict_proba:{mname}", ok, f"shape={getattr(proba, 'shape', None)}")
                    else:
                        add(f"predict_proba:{mname}", False, "object has no predict_proba")
                    if mname == "ensemble":
                        feat_cols = getattr(model, "feature_columns", None) or []
                        subset_ok = bool(feat_cols) and set(map(str, feat_cols)).issubset(set(map(str, dataset_feature_cols)))
                        selected_cols = full_payload.get("parameters", {}).get("feature_columns_used") or dataset_feature_cols
                        add(
                            "ensemble_feature_columns",
                            subset_ok and len(feat_cols) == len(selected_cols),
                            f"ensemble={len(feat_cols)} selected={len(selected_cols)} dataset={len(dataset_feature_cols)}",
                        )
                except Exception as e:
                    add(f"predict_proba:{mname}", False, str(e))

            plot_dir = plots_root / mname
            png_count = len(list(plot_dir.glob("*.png"))) if plot_dir.exists() else 0
            add(f"plots_count:{mname}", png_count >= 3, f"count={png_count}")
    else:
        add("models_root_exists", False, str(models_root))

    if full_payload:
        report_payload = full_payload.get("reports", {}) or {}
        summary_ref = _resolve_report_path(reports_dir, report_payload.get("summary_md"))
        master_ref = _resolve_report_path(reports_dir, report_payload.get("master_report_md"))
        add(
            "full_run_summary_ref",
            summary_ref is not None and summary_ref.exists(),
            str(summary_ref) if summary_ref is not None else "missing",
        )
        add(
            "full_run_master_ref",
            master_ref is not None and master_ref.exists(),
            str(master_ref) if master_ref is not None else "missing",
        )
        figure_paths = report_payload.get("figure_paths", {}) or {}
        if figure_paths:
            missing = []
            for _, rel_path in figure_paths.items():
                fig_path = _resolve_report_path(reports_dir, rel_path)
                if fig_path is None or not fig_path.exists():
                    missing.append(str(rel_path))
            add("full_run_figures_exist", len(missing) == 0, "missing=" + ", ".join(missing[:5]) if missing else f"count={len(figure_paths)}")
        else:
            add("full_run_figures_exist", False, "no figure_paths in FULL_RUN")

    if require_latest_prediction:
        latest_json = artifacts_dir / "predictions" / "latest.json"
        latest_run_ptr = artifacts_dir / "predictions" / "latest_run_id.txt"
        add("latest_prediction_file", _check_file_non_empty(latest_json), str(latest_json))
        add("latest_run_pointer_file", _check_file_non_empty(latest_run_ptr), str(latest_run_ptr))

        if latest_json.exists():
            try:
                latest_payload = json.loads(latest_json.read_text(encoding="utf-8"))
                add(
                    "latest_prediction_run_matches",
                    str(latest_payload.get("run_id")) == str(run_id),
                    f"run_id={latest_payload.get('run_id')}",
                )
            except Exception as e:
                add("latest_prediction_parse", False, str(e))

        if latest_run_ptr.exists():
            ptr_run_id = latest_run_ptr.read_text(encoding="utf-8").strip()
            add("latest_run_pointer_matches", ptr_run_id == str(run_id), f"pointer={ptr_run_id}")

        run_prediction = run_dir / "predictions" / "next.json"
        add("run_prediction_exists", _check_file_non_empty(run_prediction), str(run_prediction))

    overall = all(c["ok"] for c in checks)
    return {"ok": overall, "run_id": run_id, "checks": checks}
