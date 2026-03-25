from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple

import pandas as pd


DEFAULT_TS_CANDIDATES = (
    "ts",
    "timestamp",
    "fundingTime",
    "open_time_ms",
    "open_time",
    "close_time_ms",
)
MS_TS_COLUMNS = {"timestamp", "fundingTime", "open_time_ms", "close_time_ms"}


def _to_ts(series: pd.Series, col_name: str) -> pd.Series:
    if col_name in MS_TS_COLUMNS:
        return pd.to_datetime(series, unit="ms", utc=True, errors="coerce")
    if pd.api.types.is_numeric_dtype(series):
        # Heuristic for unix epoch-like numbers.
        mx = pd.to_numeric(series, errors="coerce").max()
        if pd.notna(mx):
            if float(mx) > 10_000_000_000:
                return pd.to_datetime(series, unit="ms", utc=True, errors="coerce")
            if float(mx) > 1_000_000_000:
                return pd.to_datetime(series, unit="s", utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")


def normalize_ts_column(
    df: pd.DataFrame,
    source_name: str,
    ts_candidates: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    stats: Dict[str, Any] = {
        "source": source_name,
        "rows_before": int(len(df)),
        "rows_after": 0,
        "drop_nat": 0,
        "drop_dups": 0,
        "ts_source": None,
    }

    if df is None or len(df) == 0:
        out = pd.DataFrame(columns=["ts"])
        stats["rows_after"] = 0
        stats["ts_source"] = "empty"
        return out, stats

    out = df.copy()
    candidates = list(ts_candidates or DEFAULT_TS_CANDIDATES)

    ts_src: Optional[str] = None
    if "ts" in out.columns:
        ts_src = "ts"
        out["ts"] = _to_ts(out["ts"], "ts")
    else:
        if out.index.name in candidates:
            ts_src = f"index:{out.index.name}"
            idx_name = out.index.name
            out = out.reset_index()
            out["ts"] = _to_ts(out[idx_name], idx_name)
        elif isinstance(out.index, pd.DatetimeIndex):
            ts_src = "index:datetime"
            out = out.reset_index(drop=False)
            idx_col = out.columns[0]
            out["ts"] = _to_ts(out[idx_col], idx_col)
        else:
            for c in candidates:
                if c in out.columns:
                    ts_src = c
                    out["ts"] = _to_ts(out[c], c)
                    break

    if ts_src is None:
        raise ValueError(f"[{source_name}] missing timestamp column. Checked: {candidates} + datetime index")

    stats["ts_source"] = ts_src
    if out.index.name == "ts":
        out = out.reset_index(drop=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True, errors="coerce")

    before_nat = len(out)
    out = out.dropna(subset=["ts"])
    stats["drop_nat"] = int(before_nat - len(out))

    out = out.sort_values("ts")
    before_dups = len(out)
    out = out.drop_duplicates(subset=["ts"], keep="last")
    stats["drop_dups"] = int(before_dups - len(out))

    stats["rows_after"] = int(len(out))
    return out, stats


def merge_asof_safe(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    source_name: str,
    logger=None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    left_norm, left_stats = normalize_ts_column(left_df, source_name="left_main")
    right_norm, right_stats = normalize_ts_column(right_df, source_name=source_name)

    if right_norm.empty:
        out = left_norm.set_index("ts").sort_index()
        stats = {
            "source": source_name,
            "left_rows": int(len(left_norm)),
            "right_rows": 0,
            "matched_rows": 0,
            "unmatched_rows": int(len(left_norm)),
            "match_rate": 0.0,
            "left_norm": left_stats,
            "right_norm": right_stats,
        }
        if logger:
            logger.warning(f"[merge_asof:{source_name}] right side empty after normalization")
        return out, stats

    left = left_norm.copy()
    right = right_norm.copy()
    left["_ts_ns"] = left["ts"].astype("int64")
    right["_ts_ns"] = right["ts"].astype("int64")
    right = right.drop(
        columns=[
            c
            for c in ("timestamp", "fundingTime", "open_time_ms", "open_time", "close_time_ms", "index")
            if c in right.columns and c != "ts"
        ],
        errors="ignore",
    )

    right = right.sort_values("_ts_ns").drop_duplicates(subset=["_ts_ns"], keep="last")
    right_cols = [c for c in right.columns if c not in ("ts", "_ts_ns")]
    right = right.drop(columns=["ts"])

    left = left.sort_values("_ts_ns")
    merged = pd.merge_asof(left, right, on="_ts_ns", direction="backward")

    if right_cols:
        matched = int(merged[right_cols].notna().any(axis=1).sum())
    else:
        matched = 0
    unmatched = int(len(merged) - matched)
    rate = float(matched / max(1, len(merged)))

    merged = merged.drop(columns=["_ts_ns"]).set_index("ts").sort_index()
    stats = {
        "source": source_name,
        "left_rows": int(len(left_norm)),
        "right_rows": int(len(right_norm)),
        "matched_rows": matched,
        "unmatched_rows": unmatched,
        "match_rate": rate,
        "left_norm": left_stats,
        "right_norm": right_stats,
    }
    if logger:
        logger.info(
            f"[merge_asof:{source_name}] left={stats['left_rows']} right={stats['right_rows']} "
            f"matched={matched} unmatched={unmatched} match_rate={rate:.3f}"
        )
    return merged, stats
