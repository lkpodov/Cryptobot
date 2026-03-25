from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from cryptobot.utils import atomic_write_json, atomic_write_text, ensure_dir


def write_json(obj: Any, out_path: Path) -> None:
    atomic_write_json(obj, out_path)


def write_table(df: pd.DataFrame, out_csv: Path) -> None:
    ensure_dir(out_csv.parent)
    df.to_csv(out_csv, index=False)


def write_leaderboard(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    write_table(pd.DataFrame(rows), out_csv)


def write_metrics_by_fold(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    write_table(pd.DataFrame(rows), out_csv)


def _to_df(table: Any) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        return table
    if table is None:
        return pd.DataFrame()
    if isinstance(table, list):
        return pd.DataFrame(table)
    if isinstance(table, dict):
        return pd.DataFrame(table)
    return pd.DataFrame()


def _fmt_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _md_table(df: pd.DataFrame, max_rows: int = 50) -> str:
    if df.empty:
        return "(empty)\n"
    d = df.copy().head(max_rows)
    cols = list(d.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(_fmt_value(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _figure_lines(figures: Iterable[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    for fig in figures:
        title = str(fig.get("title", "")).strip() or "Figure"
        path = str(fig.get("path", "")).strip()
        if not path:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"![{title}]({path})")
        lines.append("")
    return lines


def write_summary_report(out_path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(out_path.parent)
    holdout_table = _to_df(payload.get("holdout_table"))
    source_table = _to_df(payload.get("source_table"))
    temporal_table = _to_df(payload.get("temporal_table"))
    regime_best_table = _to_df(payload.get("regime_best_table"))
    regime_worst_table = _to_df(payload.get("regime_worst_table"))
    regime_hypotheses = _to_df(payload.get("regime_hypotheses"))
    verdicts = list(payload.get("verdicts", []))
    notes = list(payload.get("notes", []))
    figures = list(payload.get("figures", []))
    artifacts = list(payload.get("artifacts", []))

    lines = [
        f"# SUMMARY ({payload.get('run_id', '')})",
        "",
        "## Run",
        f"- run_id: {payload.get('run_id')}",
        f"- created_at_utc: {payload.get('created_at_utc')}",
        f"- mode: {payload.get('mode')}",
        f"- task_name: {payload.get('task_name')}",
        f"- data_range_utc: {payload.get('data_start_utc')} -> {payload.get('data_end_utc')}",
        f"- rows_labeled: {payload.get('rows_labeled')}",
        f"- holdout_days: {payload.get('holdout_days')}",
        f"- run_verdict: {payload.get('run_verdict')}",
        "",
        "## Verdicts",
    ]
    for item in verdicts:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Holdout Results",
            _md_table(holdout_table, max_rows=20),
            "",
            "## Source Coverage",
            _md_table(source_table, max_rows=20),
        ]
    )

    if not temporal_table.empty:
        lines.extend(
            [
                "",
                "## Temporal Stability",
                _md_table(temporal_table, max_rows=20),
            ]
        )
    if not regime_best_table.empty:
        lines.extend(
            [
                "",
                "## Regime Strengths",
                _md_table(regime_best_table, max_rows=10),
            ]
        )
    if not regime_worst_table.empty:
        lines.extend(
            [
                "",
                "## Regime Weaknesses",
                _md_table(regime_worst_table, max_rows=10),
            ]
        )
    if not regime_hypotheses.empty:
        lines.extend(
            [
                "",
                "## Regime Hypotheses",
                _md_table(regime_hypotheses, max_rows=10),
            ]
        )

    if notes:
        lines.extend(["", "## Notes"])
        for item in notes:
            lines.append(f"- {item}")
    if payload.get("recommended_profile") or payload.get("recommended_compact_profile"):
        lines.extend(["", "## Recommendations"])
        if payload.get("recommended_profile"):
            lines.append(f"- recommended_profile: {payload.get('recommended_profile')}")
        if payload.get("recommended_compact_profile"):
            lines.append(f"- recommended_compact_profile: {payload.get('recommended_compact_profile')}")

    if figures:
        lines.extend(["", "## Figures"])
        lines.extend(_figure_lines(figures))

    if artifacts:
        lines.extend(["", "## Artifacts"])
        for item in artifacts:
            lines.append(f"- {item}")

    atomic_write_text("\n".join(lines) + "\n", out_path)


def write_master_report(out_path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(out_path.parent)
    leaderboard = _to_df(payload.get("leaderboard"))
    source_table = _to_df(payload.get("source_table"))
    nan_table = _to_df(payload.get("nan_top"))
    calibration = _to_df(payload.get("calibration_summary"))
    confidence = _to_df(payload.get("confidence_summary"))
    monthly_table = _to_df(payload.get("monthly_table"))
    temporal_table = _to_df(payload.get("temporal_table"))
    regime_metrics = _to_df(payload.get("regime_metrics"))
    regime_bucket_summary = _to_df(payload.get("regime_bucket_summary"))
    regime_temporal = _to_df(payload.get("regime_temporal"))
    regime_hypotheses = _to_df(payload.get("regime_hypotheses"))
    figures = list(payload.get("figures", []))
    assumptions = list(payload.get("assumptions", []))
    artifacts = list(payload.get("artifacts", []))
    continuity = payload.get("continuity", {}) or {}

    lines = [
        f"# MASTER_REPORT ({payload.get('run_id', '')})",
        "",
        "## Assumptions",
    ]
    for item in assumptions:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Config / Data",
            f"- symbol_interval: {payload.get('symbol')} {payload.get('interval')}",
            f"- task_name: {payload.get('task_name')}",
            f"- data_range_utc: {payload.get('data_start_utc')} -> {payload.get('data_end_utc')}",
            f"- rows_labeled: {payload.get('rows_labeled')}",
            f"- holdout_days: {payload.get('holdout_days')}",
            f"- run_verdict: {payload.get('run_verdict')}",
        "",
            "## Continuity",
            f"- gaps_count: {continuity.get('gaps_count', 0)}",
        ]
    )
    for gap in continuity.get("gaps_first_10", []):
        lines.append(f"- gap: {gap}")

    lines.extend(
        [
            "",
            "## Leaderboard",
            _md_table(leaderboard, max_rows=80),
            "",
            "## Source Diagnostics",
            _md_table(source_table, max_rows=40),
            "",
            "## NaN Summary",
            _md_table(nan_table, max_rows=40),
            "",
            "## Calibration",
            _md_table(calibration, max_rows=40),
            "",
            "## Confidence Diagnostics",
            _md_table(confidence, max_rows=40),
        ]
    )

    if not temporal_table.empty:
        lines.extend(
            [
                "",
                "## Temporal Summary",
                _md_table(temporal_table, max_rows=20),
            ]
        )
    if not monthly_table.empty:
        lines.extend(
            [
                "",
                "## Monthly Holdout Metrics",
                _md_table(monthly_table, max_rows=40),
            ]
        )
    if not regime_metrics.empty:
        lines.extend(
            [
                "",
                "## Regime Metrics",
                _md_table(regime_metrics, max_rows=60),
            ]
        )
    if not regime_bucket_summary.empty:
        lines.extend(
            [
                "",
                "## Regime Bucket Coverage",
                _md_table(regime_bucket_summary, max_rows=40),
            ]
        )
    if not regime_temporal.empty:
        lines.extend(
            [
                "",
                "## Regime Temporal Summary",
                _md_table(regime_temporal, max_rows=40),
            ]
        )
    if not regime_hypotheses.empty:
        lines.extend(
            [
                "",
                "## Regime Hypotheses",
                _md_table(regime_hypotheses, max_rows=20),
            ]
        )

    if figures:
        lines.extend(["", "## Figures"])
        lines.extend(_figure_lines(figures))

    if payload.get("recommended_profile") or payload.get("recommended_compact_profile"):
        lines.extend(["", "## Recommendations"])
        if payload.get("recommended_profile"):
            lines.append(f"- recommended_profile: {payload.get('recommended_profile')}")
        if payload.get("recommended_compact_profile"):
            lines.append(f"- recommended_compact_profile: {payload.get('recommended_compact_profile')}")

    if artifacts:
        lines.extend(["", "## Artifacts"])
        for item in artifacts:
            lines.append(f"- {item}")

    atomic_write_text("\n".join(lines) + "\n", out_path)


def write_full_run(out_path: Path, payload: Dict[str, Any]) -> None:
    write_json(payload, out_path)
