from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from cryptobot.regime_analysis import build_regime_report_data
from cryptobot.reporting.plots import (
    save_confidence_coverage_plot,
    save_feature_importance_summary_plot,
    save_generalization_gap_plot,
    save_model_leaderboard_plot,
    save_monthly_stability_plot,
    save_nan_summary_plot,
    save_regime_bucket_coverage_plot,
    save_regime_metric_heatmap,
    save_regime_monthly_stability_plot,
    save_rolling_metrics_plot,
    save_source_coverage_plot,
)
from cryptobot.reporting.report import write_master_report, write_summary_report
from cryptobot.utils import atomic_write_json, ensure_dir, utc_now


def _read_csv_if_exists(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def _relative_to_report_dir(path: Path, report_dir: Path) -> str:
    try:
        return str(path.relative_to(report_dir)).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def _leaderboard_df(payload: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(payload.get("leaderboard", []))


def _source_diag_df(payload: Dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(payload.get("data_manifest", {}).get("source_diagnostics", []))
    if not df.empty and "staleness_hours" in df.columns:
        df["staleness_hours"] = pd.to_numeric(df["staleness_hours"], errors="coerce").clip(lower=0)
    return df


def _nan_top_df(payload: Dict[str, Any], top_n: int) -> pd.DataFrame:
    nan_map = payload.get("data_manifest", {}).get("nan_by_column", {}) or {}
    rows = [{"column": k, "nan_frac": v} for k, v in sorted(nan_map.items(), key=lambda kv: kv[1], reverse=True)[:top_n]]
    return pd.DataFrame(rows)


def _monthly_df(payload: Dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(payload.get("monthly_metrics_summary", []))
    if df.empty:
        return df
    if "roc_auc" in df.columns:
        df["roc_auc"] = pd.to_numeric(df["roc_auc"], errors="coerce")
    if "accuracy" in df.columns:
        df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    return df


def _focus_models(holdout_table: pd.DataFrame) -> List[str]:
    if holdout_table.empty:
        return []
    sub = holdout_table[holdout_table["entry_type"] == "model"].copy()
    if sub.empty:
        return []
    ordered = sub.sort_values("logloss")["model"].astype(str).tolist()
    picks: List[str] = []
    for candidate in ordered:
        if candidate not in picks:
            picks.append(candidate)
        if len(picks) >= 3:
            break
    if "ensemble" in ordered and "ensemble" not in picks:
        picks.append("ensemble")
    return picks[:3] if len(picks) > 3 else picks


def _temporal_summary(monthly_df: pd.DataFrame, focus_models: List[str]) -> pd.DataFrame:
    if monthly_df.empty:
        return pd.DataFrame()
    sub = monthly_df[monthly_df["model"].astype(str).isin([str(x) for x in focus_models])].copy()
    if sub.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for model, mdf in sub.groupby("model"):
        mdf = mdf.sort_values("month")
        above = int((pd.to_numeric(mdf["roc_auc"], errors="coerce") > 0.5).sum())
        total = int(len(mdf))
        worst = mdf.sort_values("roc_auc").head(1).iloc[0]
        best = mdf.sort_values("roc_auc", ascending=False).head(1).iloc[0]
        ratio = float(above / total) if total else 0.0
        if ratio >= 0.67:
            heuristic = "stable"
        elif ratio >= 0.5:
            heuristic = "borderline"
        else:
            heuristic = "unstable"
        rows.append(
            {
                "model": model,
                "months": total,
                "months_roc_auc_gt_0_5": above,
                "stable_month_ratio": ratio,
                "best_month": best["month"],
                "best_month_roc_auc": float(best["roc_auc"]),
                "worst_month": worst["month"],
                "worst_month_roc_auc": float(worst["roc_auc"]),
                "worst_month_gap_vs_0_5": float(worst["roc_auc"]) - 0.5,
                "best_to_worst_month_spread": float(best["roc_auc"]) - float(worst["roc_auc"]),
                "stability_heuristic": heuristic,
            }
        )
    return pd.DataFrame(rows).sort_values(["stability_heuristic", "best_month_roc_auc"], ascending=[True, False])


def _read_recommendations(artifacts_dir: Path) -> Dict[str, Any]:
    path = artifacts_dir / "experiments" / "reports" / "recommended_profiles.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _classify_run_verdict(
    *,
    experiment_name: str | None,
    feature_count: int,
    best_model: Optional[pd.Series],
    best_baseline: Optional[pd.Series],
    temporal_row: Optional[pd.Series],
) -> str:
    delta = 0.0
    if best_model is not None and best_baseline is not None:
        delta = float(best_baseline["logloss"]) - float(best_model["logloss"])
    if temporal_row is None:
        if feature_count >= 220 and delta < 0.004:
            return "overbuilt"
        return "weak_but_stable"
    worst_gap = float(temporal_row.get("worst_month_gap_vs_0_5", 0.0) or 0.0)
    spread = float(temporal_row.get("best_to_worst_month_spread", 0.0) or 0.0)
    ratio = float(temporal_row.get("stable_month_ratio", 0.0) or 0.0)
    if feature_count >= 220 and delta < 0.004:
        return "overbuilt"
    if worst_gap < -0.03 or spread > 0.10 or ratio < 0.5:
        return "unstable_edge"
    if delta >= 0.007 and ratio >= 0.67:
        return "stable_edge"
    return "weak_but_stable"


def _best_row(df: pd.DataFrame, *, split: str, entry_type: str, metric: str, ascending: bool) -> Optional[pd.Series]:
    if df.empty:
        return None
    sub = df.copy()
    if "split" in sub.columns:
        sub = sub[sub["split"] == split]
    if "entry_type" in sub.columns:
        sub = sub[sub["entry_type"] == entry_type]
    if sub.empty or metric not in sub.columns:
        return None
    sub = sub.sort_values(metric, ascending=ascending)
    return sub.iloc[0]


def _build_verdicts(leaderboard: pd.DataFrame, source_df: pd.DataFrame) -> List[str]:
    verdicts: List[str] = []
    best_model = _best_row(leaderboard, split="holdout", entry_type="model", metric="logloss", ascending=True)
    best_baseline = _best_row(leaderboard, split="holdout", entry_type="baseline", metric="logloss", ascending=True)
    ensemble_cv = None
    ensemble_hold = None
    if not leaderboard.empty:
        rows = leaderboard[leaderboard["model"] == "ensemble"]
        if not rows.empty:
            cv = rows[rows["split"] == "cv_mean"]
            hold = rows[rows["split"] == "holdout"]
            if not cv.empty:
                ensemble_cv = cv.iloc[0]
            if not hold.empty:
                ensemble_hold = hold.iloc[0]

    if best_model is not None:
        verdicts.append(f"Best non-baseline by holdout logloss: {best_model['model']} ({best_model['logloss']:.6f})")
    if best_baseline is not None:
        verdicts.append(f"Best baseline by holdout logloss: {best_baseline['model']} ({best_baseline['logloss']:.6f})")
    if best_model is not None and best_baseline is not None:
        logloss_delta = float(best_baseline["logloss"]) - float(best_model["logloss"])
        acc_delta = float(best_model["accuracy"]) - float(best_baseline["accuracy"])
        verdicts.append(f"Best model vs best baseline: logloss delta={logloss_delta:+.6f}, accuracy delta={acc_delta:+.4f}")
    if ensemble_cv is not None and ensemble_hold is not None:
        verdicts.append(
            f"Ensemble generalization gap: CV logloss {float(ensemble_cv['logloss']):.6f} -> holdout {float(ensemble_hold['logloss']):.6f}"
        )
    if not source_df.empty:
        limited = source_df[source_df["limited_history"] == True]["source"].tolist()
        if limited:
            verdicts.append(f"Limited-history sources retained: {', '.join(map(str, limited[:5]))}")
        weak = source_df.sort_values("recent_non_nan_frac").head(3)
        if not weak.empty:
            verdicts.append(
                "Weakest recent coverage: "
                + ", ".join(f"{row.source} ({float(row.recent_non_nan_frac):.2f})" for row in weak.itertuples())
            )
        stale = source_df.dropna(subset=["staleness_hours"]).sort_values("staleness_hours", ascending=False).head(3)
        if not stale.empty:
            verdicts.append(
                "Stalest source observations: "
                + ", ".join(f"{row.source} ({float(row.staleness_hours):.1f}h)" for row in stale.itertuples())
            )
    return verdicts


def generate_run_reports(
    cfg: Dict[str, Any],
    run_id: str,
    payload: Optional[Dict[str, Any]] = None,
    logger=None,
) -> Dict[str, Any]:
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    run_dir = artifacts_dir / "runs" / run_id
    reports_dir = ensure_dir(run_dir / "reports")
    figures_dir = ensure_dir(reports_dir / "figures")
    full_run_path = reports_dir / "FULL_RUN.json"

    if payload is None:
        if not full_run_path.exists():
            raise FileNotFoundError(f"Missing full run payload: {full_run_path}")
        payload = json.loads(full_run_path.read_text(encoding="utf-8"))

    reporting_cfg = cfg.get("reporting", {}) or {}
    top_features = int(reporting_cfg.get("top_features", 20) or 20)
    top_nan_features = int(reporting_cfg.get("top_nan_features", 20) or 20)
    top_sources = int(reporting_cfg.get("top_sources", 12) or 12)

    leaderboard = _leaderboard_df(payload)
    holdout_table = leaderboard[leaderboard["split"] == "holdout"].copy() if not leaderboard.empty else pd.DataFrame()
    holdout_table = holdout_table.sort_values("logloss") if not holdout_table.empty else holdout_table

    source_df = _source_diag_df(payload)
    if not source_df.empty:
        source_df = source_df.sort_values(["recent_only", "recent_non_nan_frac", "global_non_nan_frac"], ascending=[True, False, False])
        source_table = source_df.head(top_sources).copy()
    else:
        source_table = pd.DataFrame()

    nan_top = _nan_top_df(payload, top_nan_features)
    confidence_df = pd.DataFrame(payload.get("confidence_summary", []))
    fi_df = pd.DataFrame(payload.get("feature_importance_summary", []))
    monthly_df = _monthly_df(payload)
    focus_models = _focus_models(holdout_table)
    monthly_focus = monthly_df[monthly_df["model"].astype(str).isin(focus_models)].copy() if not monthly_df.empty else pd.DataFrame()
    temporal_table = _temporal_summary(monthly_df, focus_models)
    holdout_predictions_df = _read_csv_if_exists(run_dir / "reports" / "tables" / "holdout_predictions.csv")
    regime_data = build_regime_report_data(cfg, payload, holdout_predictions_df=holdout_predictions_df)
    regime_metrics_df = regime_data.get("metrics_df", pd.DataFrame())
    regime_bucket_summary_df = regime_data.get("bucket_summary_df", pd.DataFrame())
    regime_temporal_df = regime_data.get("temporal_df", pd.DataFrame())
    regime_hypotheses_df = regime_data.get("hypotheses_df", pd.DataFrame())
    regime_positive_df = regime_data.get("top_positive_df", pd.DataFrame())
    regime_negative_df = regime_data.get("top_negative_df", pd.DataFrame())
    unavailable_axes = regime_data.get("unavailable_axes", []) or []
    tables_dir = reports_dir / "tables"
    if regime_data.get("enabled"):
        regime_metrics_path = tables_dir / "regime_metrics.csv"
        regime_bucket_path = tables_dir / "regime_bucket_summary.csv"
        regime_temporal_path = tables_dir / "regime_temporal_summary.csv"
        regime_hyp_path = tables_dir / "regime_hypotheses.csv"
        regime_metrics_df.to_csv(regime_metrics_path, index=False)
        regime_bucket_summary_df.to_csv(regime_bucket_path, index=False)
        regime_temporal_df.to_csv(regime_temporal_path, index=False)
        regime_hypotheses_df.to_csv(regime_hyp_path, index=False)
    recommendations = _read_recommendations(artifacts_dir)

    figures: List[Dict[str, Any]] = []
    fig_specs = [
        ("Holdout leaderboard", figures_dir / "leaderboard_holdout.png", lambda p: save_model_leaderboard_plot(holdout_table, p)),
        ("CV vs holdout gap", figures_dir / "cv_vs_holdout.png", lambda p: save_generalization_gap_plot(leaderboard, p)),
        ("Source coverage", figures_dir / "source_coverage.png", lambda p: save_source_coverage_plot(source_table, p)),
        ("Top sparse features", figures_dir / "top_nan_features.png", lambda p: save_nan_summary_plot(nan_top, p)),
        ("Confidence vs coverage", figures_dir / "confidence_vs_coverage.png", lambda p: save_confidence_coverage_plot(confidence_df, p)),
        ("Top features across models", figures_dir / "feature_importance_summary.png", lambda p: save_feature_importance_summary_plot(fi_df, p, top_n=top_features)),
    ]
    if not monthly_focus.empty:
        fig_specs.append(
            (
                "Monthly stability",
                figures_dir / "monthly_stability.png",
                lambda p: save_monthly_stability_plot(monthly_focus, p, title="Monthly stability"),
            )
        )
    if not regime_metrics_df.empty:
        fig_specs.extend(
            [
                (
                    "Regime logloss heatmap",
                    figures_dir / "regime_logloss_heatmap.png",
                    lambda p: save_regime_metric_heatmap(
                        regime_metrics_df,
                        p,
                        metric="logloss",
                        title="Regime logloss heatmap",
                    ),
                ),
                (
                    "Regime ROC AUC heatmap",
                    figures_dir / "regime_auc_heatmap.png",
                    lambda p: save_regime_metric_heatmap(
                        regime_metrics_df,
                        p,
                        metric="roc_auc",
                        title="Regime ROC AUC heatmap",
                        value_range=(0.35, 0.75),
                    ),
                ),
                (
                    "Regime baseline delta",
                    figures_dir / "regime_baseline_delta.png",
                    lambda p: save_regime_metric_heatmap(
                        regime_metrics_df,
                        p,
                        metric="baseline_logloss_delta",
                        title="Regime baseline logloss delta",
                    ),
                ),
            ]
        )
    if not regime_bucket_summary_df.empty:
        fig_specs.append(
            (
                "Regime bucket coverage",
                figures_dir / "regime_bucket_coverage.png",
                lambda p: save_regime_bucket_coverage_plot(
                    regime_bucket_summary_df,
                    p,
                    title="Regime bucket coverage",
                ),
            )
        )
    if not regime_temporal_df.empty and not regime_positive_df.empty:
        top_keys = regime_positive_df[["axis", "bucket", "model"]].drop_duplicates().head(3)
        regime_temporal_focus = regime_temporal_df.merge(top_keys, on=["axis", "bucket", "model"], how="inner")
        if not regime_temporal_focus.empty:
            fig_specs.append(
                (
                    "Regime monthly stability",
                    figures_dir / "regime_monthly_stability.png",
                    lambda p: save_regime_monthly_stability_plot(
                        regime_temporal_focus,
                        p,
                        title="Regime monthly stability",
                    ),
                )
            )

    ensemble_rolling_path = payload.get("rolling_metric_tables", {}).get("ensemble")
    if ensemble_rolling_path:
        fig_specs.append(
            (
                "Ensemble rolling stability",
                figures_dir / "rolling_ensemble.png",
                lambda p: save_rolling_metrics_plot(_read_csv_if_exists(ensemble_rolling_path), p, title="Ensemble rolling stability"),
            )
        )

    for title, path, render in fig_specs:
        try:
            render(path)
            figures.append({"title": title, "path": _relative_to_report_dir(path, reports_dir)})
        except Exception as e:
            if logger:
                logger.warning(f"Failed to render figure {title}: {e}")

    verdicts = _build_verdicts(leaderboard, source_df)
    if not regime_positive_df.empty:
        top_positive = regime_positive_df.iloc[0]
        verdicts.append(
            "Best regime bucket: "
            f"{top_positive['axis']}:{top_positive['bucket']} "
            f"via {top_positive['model']} "
            f"(baseline logloss delta={float(top_positive['baseline_logloss_delta']):+.6f})"
        )
    if not regime_negative_df.empty:
        top_negative = regime_negative_df.iloc[0]
        verdicts.append(
            "Weakest regime bucket: "
            f"{top_negative['axis']}:{top_negative['bucket']} "
            f"via {top_negative['model']} "
            f"(baseline logloss delta={float(top_negative['baseline_logloss_delta']):+.6f})"
        )
    if unavailable_axes:
        verdicts.append(
            "Unavailable regime axes: "
            + ", ".join(f"{item.get('axis')} ({item.get('reason')})" for item in unavailable_axes)
        )
    best_model_row = _best_row(leaderboard, split="holdout", entry_type="model", metric="logloss", ascending=True)
    best_baseline_row = _best_row(leaderboard, split="holdout", entry_type="baseline", metric="logloss", ascending=True)
    best_temporal = None
    if not temporal_table.empty:
        if best_model_row is not None and str(best_model_row["model"]) in temporal_table["model"].astype(str).tolist():
            best_temporal = temporal_table[temporal_table["model"].astype(str) == str(best_model_row["model"])].iloc[0]
        else:
            best_temporal = temporal_table.iloc[0]
        verdicts.append(
            "Temporal stability heuristic: "
            f"{best_temporal['model']} is {best_temporal['stability_heuristic']} "
            f"({int(best_temporal['months_roc_auc_gt_0_5'])}/{int(best_temporal['months'])} months with ROC AUC > 0.50)"
        )
    run_verdict = _classify_run_verdict(
        experiment_name=str(payload.get("metadata", {}).get("experiment", {}).get("name") or ""),
        feature_count=int(payload.get("parameters", {}).get("model_feature_count", 0) or 0),
        best_model=best_model_row,
        best_baseline=best_baseline_row,
        temporal_row=best_temporal,
    )
    verdicts.append(f"Run verdict: {run_verdict}")
    if recommendations.get("recommended_profile"):
        verdicts.append(f"Recommended profile from experiment comparison: {recommendations.get('recommended_profile')}")
    notes = []
    continuity_cleanup = payload.get("data_manifest", {}).get("continuity", {}).get("cleanup", {}) or {}
    stale_actions = payload.get("data_manifest", {}).get("stale_source_actions", []) or []
    feature_selection = payload.get("parameters", {}).get("feature_selection", {}) or {}
    if not holdout_table.empty:
        notes.append(f"Holdout rows: {len(holdout_table)} leaderboard entries")
    if not source_df.empty:
        notes.append(f"Tracked source diagnostics: {len(source_df)} sources")
    notes.append(
        "Feature counts: "
        f"model={int(payload.get('parameters', {}).get('model_feature_count', 0) or 0)}, "
        f"dataset={int(payload.get('parameters', {}).get('dataset_feature_count', 0) or 0)}"
    )
    if feature_selection.get("enabled"):
        notes.append(
            "Feature selection: "
            f"top_n={int(feature_selection.get('top_n', 0) or 0)} "
            f"from_run={feature_selection.get('source_run_id')}"
        )
    if continuity_cleanup.get("enabled"):
        notes.append(
            "Spot cleanup: "
            f"dropped_rows={int(continuity_cleanup.get('dropped_rows', 0))}, "
            f"bars_after_gap={int(continuity_cleanup.get('bars_after_gap', 0))}"
        )
    if stale_actions:
        stale_sources = ", ".join(str(x.get("source")) for x in stale_actions[:5] if x.get("source"))
        notes.append(f"Skipped stale sources: {stale_sources}")
    if not regime_positive_df.empty:
        positive_lines = "; ".join(str(x) for x in regime_positive_df["summary_line"].head(3).tolist())
        notes.append(f"Top positive regime hypotheses: {positive_lines}")
    if not regime_negative_df.empty:
        negative_lines = "; ".join(str(x) for x in regime_negative_df["summary_line"].head(3).tolist())
        notes.append(f"Top negative regime hypotheses: {negative_lines}")
    notes.append("Baselines are reported alongside trained models for holdout interpretation.")

    summary_payload = {
        "run_id": run_id,
        "created_at_utc": payload.get("metadata", {}).get("created_at_utc", utc_now().isoformat()),
        "mode": payload.get("metadata", {}).get("mode"),
        "data_start_utc": payload.get("data_manifest", {}).get("dataset", {}).get("ts_start_utc", payload.get("data_manifest", {}).get("data_start_utc", payload.get("data_manifest", {}).get("ts_start_utc", payload.get("metadata", {}).get("data_start_utc")))) or payload.get("metadata", {}).get("data_start_utc") or payload.get("data_manifest", {}).get("data_start_utc"),
        "data_end_utc": payload.get("data_manifest", {}).get("dataset", {}).get("ts_end_utc", payload.get("data_manifest", {}).get("data_end_utc", payload.get("metadata", {}).get("data_end_utc"))) or payload.get("metadata", {}).get("data_end_utc"),
        "rows_labeled": payload.get("rows_labeled", payload.get("data_manifest", {}).get("rows_labeled", "N/A")),
        "holdout_days": payload.get("parameters", {}).get("holdout_days"),
        "task_name": payload.get("metadata", {}).get("task_name") or payload.get("parameters", {}).get("task", {}).get("task_name"),
        "recommended_profile": recommendations.get("recommended_profile"),
        "recommended_compact_profile": recommendations.get("recommended_compact_profile"),
        "run_verdict": run_verdict,
        "verdicts": verdicts,
        "holdout_table": holdout_table[["model", "entry_type", "logloss", "roc_auc", "accuracy", "balanced_accuracy"]] if not holdout_table.empty else pd.DataFrame(),
        "source_table": source_table[["source", "feature_count", "global_non_nan_frac", "recent_non_nan_frac", "effective_age_days", "last_observation_utc", "staleness_hours", "recent_only", "limited_history", "match_rate"]] if not source_table.empty else pd.DataFrame(),
        "temporal_table": temporal_table,
        "regime_best_table": regime_positive_df,
        "regime_worst_table": regime_negative_df,
        "regime_hypotheses": regime_hypotheses_df.head(10) if not regime_hypotheses_df.empty else pd.DataFrame(),
        "notes": notes,
        "figures": figures,
        "artifacts": [
            "FULL_RUN.json",
            "MASTER_REPORT.md",
            "tables/leaderboard.csv",
            "tables/metrics_summary.json",
            "tables/monthly_metrics.csv",
            "tables/regime_metrics.csv",
            "tables/regime_bucket_summary.csv",
            "tables/regime_temporal_summary.csv",
            "tables/regime_hypotheses.csv",
        ],
    }
    write_summary_report(reports_dir / "SUMMARY.md", summary_payload)

    master_payload = {
        "run_id": run_id,
        "symbol": payload.get("metadata", {}).get("symbol"),
        "interval": payload.get("metadata", {}).get("interval"),
        "data_start_utc": payload.get("data_manifest", {}).get("data_start_utc", summary_payload["data_start_utc"]),
        "data_end_utc": payload.get("data_manifest", {}).get("data_end_utc", summary_payload["data_end_utc"]),
        "rows_labeled": payload.get("rows_labeled", summary_payload["rows_labeled"]),
        "holdout_days": payload.get("parameters", {}).get("holdout_days"),
        "task_name": payload.get("metadata", {}).get("task_name") or payload.get("parameters", {}).get("task", {}).get("task_name"),
        "run_verdict": run_verdict,
        "recommended_profile": recommendations.get("recommended_profile"),
        "recommended_compact_profile": recommendations.get("recommended_compact_profile"),
        "continuity": payload.get("data_manifest", {}).get("continuity", {}),
        "leaderboard": leaderboard,
        "source_table": source_table,
        "nan_top": nan_top,
        "calibration_summary": pd.DataFrame(payload.get("calibration_summary", [])),
        "confidence_summary": confidence_df,
        "monthly_table": monthly_focus,
        "temporal_table": temporal_table,
        "regime_metrics": regime_metrics_df,
        "regime_bucket_summary": regime_bucket_summary_df,
        "regime_temporal": regime_temporal_df,
        "regime_hypotheses": regime_hypotheses_df,
        "figures": figures,
        "assumptions": [
            "Binary research pipeline only; no execution logic in scope",
            "Final holdout must not be used for ensemble weight selection",
            "default mode is optimized for laptop-friendly runtime",
        ],
        "artifacts": [
            "SUMMARY.md",
            "FULL_RUN.json",
            "tables/leaderboard.csv",
            "tables/fold_metrics.csv",
            "figures/",
        ],
    }
    write_master_report(reports_dir / "MASTER_REPORT.md", master_payload)

    payload.setdefault("reports", {})
    payload["reports"]["summary_md"] = str(reports_dir / "SUMMARY.md")
    payload["reports"]["master_report_md"] = str(reports_dir / "MASTER_REPORT.md")
    payload["reports"]["figure_paths"] = {fig["title"]: fig["path"] for fig in figures}
    atomic_write_json(payload, full_run_path)

    result = {
        "run_id": run_id,
        "summary_path": str(reports_dir / "SUMMARY.md"),
        "master_report_path": str(reports_dir / "MASTER_REPORT.md"),
        "figure_paths": payload["reports"]["figure_paths"],
    }
    if logger:
        logger.info(f"Run reports refreshed: {result['summary_path']}")
    return result
