from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cryptobot.data.binance_spot import check_continuity_gaps, gap_cleanup_mask, load_spot_klines, log_continuity_gaps
from cryptobot.features.ta import adx, atr, bollinger_width, macd, rsi
from cryptobot.features.timestamp_norm import merge_asof_safe, normalize_ts_column
from cryptobot.features.volatility import garman_klass_vol, parkinson_vol, realized_vol
from cryptobot.utils import atomic_write_json, ensure_dir, file_metadata, hash_dict, read_csv, utc_now


def _interval_to_timedelta(interval: str) -> pd.Timedelta:
    interval = interval.strip().lower()
    if interval.endswith("m"):
        return pd.Timedelta(minutes=int(interval[:-1]))
    if interval.endswith("h"):
        return pd.Timedelta(hours=int(interval[:-1]))
    if interval.endswith("d"):
        return pd.Timedelta(days=int(interval[:-1]))
    raise ValueError(f"Unsupported interval: {interval}")


def _zscore(s: pd.Series, window: int) -> pd.Series:
    m = s.rolling(window).mean()
    sd = s.rolling(window).std(ddof=0)
    return (s - m) / (sd + 1e-12)


def _manifest_path_for_output(out_path: Path) -> Path:
    name = out_path.name
    if name.endswith(".csv.gz"):
        return out_path.with_name(name[:-7] + ".manifest.json")
    if out_path.suffix:
        return out_path.with_suffix(".manifest.json")
    return out_path.with_name(name + ".manifest.json")


def _spot_to_feature_base(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    td = _interval_to_timedelta(interval)
    src = df.copy()
    if "open_time_ms" not in src.columns:
        raise ValueError("Spot klines missing open_time_ms")
    src["open_time"] = pd.to_datetime(src["open_time_ms"], unit="ms", utc=True)
    src["ts"] = src["open_time"] + td
    src, _ = normalize_ts_column(src, source_name="spot_klines", ts_candidates=("ts",))

    num_cols = [c for c in src.columns if c not in ("open_time", "ts")]
    for c in num_cols:
        if c.endswith("_ms"):
            continue
        if c in ("num_trades",):
            src[c] = pd.to_numeric(src[c], errors="coerce").astype("Int64")
        else:
            src[c] = pd.to_numeric(src[c], errors="coerce")
    src = src.set_index("ts").sort_index()
    return src


def _load_derivatives(raw_dir: Path, symbol: str) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}

    p = raw_dir / "derivatives" / f"funding_{symbol}.csv.gz"
    if p.exists():
        df = read_csv(p)
        if "fundingTime" in df.columns and "fundingRate" in df.columns:
            df["fundingRate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
            out["funding"] = df[["fundingTime", "fundingRate"]].rename(columns={"fundingTime": "timestamp"})

    p = raw_dir / "derivatives" / f"open_interest_{symbol}.csv.gz"
    if p.exists():
        df = read_csv(p)
        cols = [c for c in ["sumOpenInterest", "sumOpenInterestValue"] if c in df.columns]
        if "timestamp" in df.columns and cols:
            for c in cols:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            out["open_interest"] = df[["timestamp"] + cols]

    p = raw_dir / "derivatives" / f"glsr_{symbol}.csv.gz"
    if p.exists():
        df = read_csv(p)
        cols = [c for c in ["longShortRatio", "longAccount", "shortAccount"] if c in df.columns]
        if "timestamp" in df.columns and cols:
            for c in cols:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            out["glsr"] = df[["timestamp"] + cols]

    p = raw_dir / "derivatives" / f"tlsr_{symbol}.csv.gz"
    if p.exists():
        df = read_csv(p)
        cols = [c for c in ["buySellRatio", "buyVol", "sellVol"] if c in df.columns]
        if "timestamp" in df.columns and cols:
            for c in cols:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            out["tlsr"] = df[["timestamp"] + cols]

    return out


def _load_onchain(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    pdir = raw_dir / "onchain"
    if not pdir.exists():
        return out
    for p in pdir.glob("*.csv.gz"):
        df = read_csv(p)
        if "ts" in df.columns and len(df.columns) >= 2:
            val_cols = [c for c in df.columns if c != "ts"]
            if not val_cols:
                continue
            col = val_cols[0]
            df[col] = pd.to_numeric(df[col], errors="coerce")
            out[col] = df[["ts", col]]
    return out


def _load_cross_asset(raw_dir: Path, symbol: str, interval: str) -> Optional[pd.DataFrame]:
    p = raw_dir / "spot" / f"{symbol}_{interval}.csv.gz"
    if not p.exists():
        return None
    sdf = _spot_to_feature_base(load_spot_klines(p), interval)
    return sdf[["close"]].rename(columns={"close": f"{symbol}_close"}).reset_index()




def _load_macro(raw_dir: Path) -> Optional[pd.DataFrame]:
    pdir = raw_dir / "macro"
    if not pdir.exists():
        return None
    frames = []
    for p in sorted(pdir.glob("fred_*.csv.gz")):
        df = read_csv(p)
        if "ts" not in df.columns:
            continue
        val_cols = [c for c in df.columns if c != "ts"]
        if not val_cols:
            continue
        # keep all value columns, ensure numeric
        for c in val_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df[["ts"] + val_cols].set_index("ts"))
    if not frames:
        return None
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, how="outer")
    return out.reset_index()


def _load_sentiment(raw_dir: Path) -> Optional[pd.DataFrame]:
    p = raw_dir / "sentiment" / "fng.csv.gz"
    if not p.exists():
        return None
    df = read_csv(p)
    if "ts" not in df.columns:
        return None
    for c in [c for c in df.columns if c != "ts"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _load_crypto_market_data(raw_dir: Path) -> Optional[pd.DataFrame]:
    pdir = raw_dir / "cmd"
    if not pdir.exists():
        return None
    frames = []
    for p in sorted(pdir.glob("cmd_*.csv.gz")):
        df = read_csv(p)
        if "ts" not in df.columns:
            continue
        val_cols = [c for c in df.columns if c != "ts"]
        if not val_cols:
            continue
        for c in val_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df[["ts"] + val_cols].set_index("ts"))
    if not frames:
        return None
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, how="outer")
    return out.reset_index()


def _load_cftc(raw_dir: Path) -> Optional[pd.DataFrame]:
    pdir = raw_dir / "cftc"
    if not pdir.exists():
        return None
    frames = []
    for p in sorted(pdir.glob("cftc_*.csv.gz")):
        df = read_csv(p)
        if "ts" not in df.columns:
            continue
        val_cols = [c for c in df.columns if c != "ts"]
        if not val_cols:
            continue
        for c in val_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df[["ts"] + val_cols].set_index("ts"))
    if not frames:
        return None
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, how="outer")
    return out.reset_index()


def _collect_input_paths(cfg: Dict[str, Any], data_dir: Path) -> List[Path]:
    raw = data_dir / "raw"
    symbol = cfg["data"]["symbol"]
    interval = cfg["data"]["interval"]
    fg = cfg["features"]["feature_groups"]

    files: List[Path] = [raw / "spot" / f"{symbol}_{interval}.csv.gz"]
    if fg.get("derivatives", {}).get("enabled", False) and cfg["download"]["binance_futures"].get("enabled", False):
        for n in ["funding", "open_interest", "glsr", "tlsr"]:
            files.append(raw / "derivatives" / f"{n}_{symbol}.csv.gz")
    if fg.get("cross_asset", {}).get("enabled", False) and cfg["download"]["cross_asset"].get("enabled", False):
        for s in cfg["download"]["cross_asset"].get("symbols", []):
            files.append(raw / "spot" / f"{s}_{interval}.csv.gz")
    if fg.get("onchain", {}).get("enabled", False) and cfg["download"]["onchain"].get("enabled", False):
        pdir = raw / "onchain"
        if pdir.exists():
            files.extend(sorted(pdir.glob("*.csv.gz")))

    if fg.get("macro", {}).get("enabled", False) and cfg["download"].get("macro_fred", {}).get("enabled", False):
        pdir = raw / "macro"
        if pdir.exists():
            files.extend(sorted(pdir.glob("fred_*.csv.gz")))
    if fg.get("sentiment", {}).get("enabled", False) and cfg["download"].get("sentiment_fng", {}).get("enabled", False):
        pdir = raw / "sentiment"
        if pdir.exists():
            files.extend(sorted(pdir.glob("*.csv.gz")))
    if fg.get("crypto_market_data", {}).get("enabled", False) and cfg["download"].get("crypto_market_data", {}).get("enabled", False):
        pdir = raw / "cmd"
        if pdir.exists():
            files.extend(sorted(pdir.glob("cmd_*.csv.gz")))
    if fg.get("cftc_cot", {}).get("enabled", False) and cfg["download"].get("cftc_cot", {}).get("enabled", False):
        pdir = raw / "cftc"
        if pdir.exists():
            files.extend(sorted(pdir.glob("cftc_*.csv.gz")))

    return [p for p in files if p.exists()]


def _source_meta(paths: List[Path]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in sorted(set(paths)):
        out.append(file_metadata(p))
    return out


def _is_limited_history_derivative_feature(col: str) -> bool:
    return str(col).startswith(
        (
            "sumOpenInterest",
            "sumOpenInterestValue",
            "longShortRatio",
            "longAccount",
            "shortAccount",
            "buySellRatio",
            "buyVol",
            "sellVol",
        )
    )


def _build_source_diagnostics(
    df: pd.DataFrame,
    column_source_map: Dict[str, str],
    merge_stats: List[Dict[str, Any]],
    recent_days: int,
    recent_only_age_days: int,
    source_last_observed: Optional[Dict[str, pd.Timestamp]] = None,
) -> List[Dict[str, Any]]:
    if df.empty or not column_source_map:
        return []

    ts_max = df.index.max()
    recent_start = ts_max - pd.Timedelta(days=max(1, int(recent_days)))
    merge_map = {str(row.get("source")): row for row in merge_stats}
    source_last_observed = source_last_observed or {}
    source_to_cols: Dict[str, List[str]] = {}
    for col, source in column_source_map.items():
        if col in df.columns:
            source_to_cols.setdefault(str(source), []).append(str(col))

    rows: List[Dict[str, Any]] = []
    for source, cols in sorted(source_to_cols.items()):
        if not cols:
            continue
        global_non_nan = float(1.0 - df[cols].isna().mean().mean())
        recent_df = df.loc[df.index >= recent_start, cols]
        recent_non_nan = float(1.0 - recent_df.isna().mean().mean()) if not recent_df.empty else global_non_nan
        starts = [df[c].first_valid_index() for c in cols]
        starts = [pd.Timestamp(x) for x in starts if x is not None]
        effective_start = min(starts) if starts else None
        effective_age_days = int((ts_max - effective_start) / pd.Timedelta(days=1)) if effective_start is not None else None
        last_observed = source_last_observed.get(source)
        if last_observed is not None:
            last_observed = pd.Timestamp(last_observed)
            if last_observed.tzinfo is None:
                last_observed = last_observed.tz_localize("UTC")
            else:
                last_observed = last_observed.tz_convert("UTC")
        staleness_hours = float((ts_max - last_observed) / pd.Timedelta(hours=1)) if last_observed is not None else None
        limited_history = source in ("derivatives:open_interest", "derivatives:glsr", "derivatives:tlsr")
        rows.append(
            {
                "source": source,
                "feature_count": int(len(cols)),
                "global_non_nan_frac": global_non_nan,
                "recent_non_nan_frac": recent_non_nan,
                "effective_start_utc": effective_start.isoformat() if effective_start is not None else None,
                "effective_age_days": effective_age_days,
                "last_observation_utc": last_observed.isoformat() if last_observed is not None else None,
                "staleness_hours": staleness_hours,
                "recent_only": bool(effective_age_days is not None and effective_age_days <= int(recent_only_age_days)),
                "limited_history": bool(limited_history),
                "match_rate": float(merge_map.get(source, {}).get("match_rate", 1.0)),
            }
        )
    return rows


def _last_observation_from_frame(df: pd.DataFrame) -> Optional[pd.Timestamp]:
    if df is None or df.empty:
        return None
    for col in ("timestamp", "fundingTime", "ts"):
        if col in df.columns:
            if col in ("timestamp", "fundingTime"):
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                if s.empty:
                    continue
                return pd.to_datetime(s.max(), unit="ms", utc=True)
            s = pd.to_datetime(df[col], utc=True, errors="coerce").dropna()
            if s.empty:
                continue
            return pd.Timestamp(s.max())
    return None


def _source_group(source_name: str) -> str:
    source = str(source_name)
    return source.split(":", 1)[0] if ":" in source else source


def _is_source_stale(
    source_name: str,
    last_observed: Optional[pd.Timestamp],
    ts_max: pd.Timestamp,
    freshness_cfg: Dict[str, Any],
) -> Tuple[bool, Optional[float], Optional[float]]:
    if not freshness_cfg or not bool(freshness_cfg.get("enabled", False)):
        return False, None, None
    if last_observed is None or ts_max is None:
        return False, None, None
    last_ts = pd.Timestamp(last_observed)
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    else:
        last_ts = last_ts.tz_convert("UTC")
    max_ts = pd.Timestamp(ts_max)
    if max_ts.tzinfo is None:
        max_ts = max_ts.tz_localize("UTC")
    else:
        max_ts = max_ts.tz_convert("UTC")
    staleness_hours = float(max(0.0, (max_ts - last_ts) / pd.Timedelta(hours=1)))
    thresholds = freshness_cfg.get("threshold_hours", {}) or {}
    threshold = thresholds.get(_source_group(source_name))
    if threshold is None:
        return False, staleness_hours, None
    threshold_f = float(threshold)
    return staleness_hours > threshold_f, staleness_hours, threshold_f


def _can_resume(manifest_path: Path, out_path: Path, cfg_hash: str, sources_meta: List[Dict[str, Any]]) -> bool:
    if not manifest_path.exists() or not out_path.exists():
        return False
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if str(m.get("config_hash", "")) != str(cfg_hash):
        return False
    old = {(x.get("path"), x.get("sha256"), int(x.get("size_bytes", 0))) for x in m.get("input_files", [])}
    new = {(x.get("path"), x.get("sha256"), int(x.get("size_bytes", 0))) for x in sources_meta}
    return old == new


def build_features(cfg: Dict[str, Any], logger=None, force_rebuild: bool = False) -> Path:
    data_dir = Path(cfg["paths"]["data_dir"])
    raw_dir = data_dir / "raw"
    processed_dir = ensure_dir(data_dir / "processed")

    symbol = cfg["data"]["symbol"]
    interval = cfg["data"]["interval"]
    spot_path = raw_dir / "spot" / f"{symbol}_{interval}.csv.gz"
    if not spot_path.exists():
        raise FileNotFoundError(f"Missing spot data: {spot_path}. Run download first.")

    out_path = processed_dir / cfg["features"].get("output_filename", "dataset_features.csv.gz")
    manifest_path = _manifest_path_for_output(out_path)

    cfg_hash = hash_dict(
        {
            "features": cfg.get("features", {}),
            "data": cfg.get("data", {}),
            "download_flags": cfg.get("download", {}),
        }
    )
    sources = _collect_input_paths(cfg, data_dir)
    sources_meta = _source_meta(sources)
    if not force_rebuild and _can_resume(manifest_path, out_path, cfg_hash, sources_meta):
        if logger:
            logger.info(f"Features resume: inputs unchanged, reusing {out_path}")
        return out_path

    df_spot_raw = load_spot_klines(spot_path)
    gaps = check_continuity_gaps(df_spot_raw, interval)
    if logger:
        if gaps:
            log_continuity_gaps(gaps, logger=logger, max_items=10)
        else:
            logger.info("Spot continuity: no gaps detected")

    df_spot = _spot_to_feature_base(df_spot_raw, interval)
    df = pd.DataFrame(index=df_spot.index)
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "num_trades", "taker_buy_base_vol", "taker_buy_quote_vol"]:
        if c in df_spot.columns:
            df[c] = df_spot[c]
    df["ret_next"] = df["close"].shift(-1) / df["close"] - 1.0

    fg = cfg["features"]["feature_groups"]
    merge_stats: List[Dict[str, Any]] = []
    skipped: List[str] = []
    column_source_map: Dict[str, str] = {}
    source_last_observed: Dict[str, pd.Timestamp] = {}
    stale_source_actions: List[Dict[str, Any]] = []
    freshness_cfg = cfg["features"].get("source_freshness", {}) or {}
    spot_cleanup_cfg = cfg["features"].get("spot_history_cleanup", {}) or {}
    ts_max = df.index.max()

    if fg.get("ohlcv_basic", {}).get("enabled", False):
        p = cfg["features"]["ohlcv_basic"]
        df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
        for lag in p.get("logret_lags", []):
            df[f"log_ret_lag_{int(lag)}"] = df["log_ret"].shift(int(lag))
        for w in p.get("rolling_windows", []):
            w = int(w)
            df[f"log_ret_mean_{w}"] = df["log_ret"].rolling(w).mean()
            df[f"log_ret_std_{w}"] = df["log_ret"].rolling(w).std(ddof=0)
            df[f"volume_mean_{w}"] = df["volume"].rolling(w).mean()
            df[f"volume_std_{w}"] = df["volume"].rolling(w).std(ddof=0)
        df["hl_range"] = (df["high"] - df["low"]) / (df["close"].abs() + 1e-12)
        df["co_return"] = (df["close"] - df["open"]) / (df["open"].abs() + 1e-12)
        denom = (df["high"] - df["low"]).replace(0, np.nan)
        df["clv"] = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / (denom + 1e-12)

    if fg.get("ta", {}).get("enabled", False):
        p = cfg["features"]["ta"]
        df["rsi"] = rsi(df["close"], period=int(p.get("rsi_period", 14)))
        macd_line, sig_line, hist = macd(
            df["close"],
            fast=int(p.get("macd_fast", 12)),
            slow=int(p.get("macd_slow", 26)),
            signal=int(p.get("macd_signal", 9)),
        )
        df["macd_line"] = macd_line
        df["macd_signal"] = sig_line
        df["macd_hist"] = hist
        df["atr"] = atr(df["high"], df["low"], df["close"], period=int(p.get("atr_period", 14)))
        df["bb_width"] = bollinger_width(df["close"], period=int(p.get("bb_period", 20)), k=float(p.get("bb_k", 2.0)))
        df["adx"] = adx(df["high"], df["low"], df["close"], period=int(p.get("adx_period", 14)))
        df["volume_z_20"] = _zscore(df["volume"], 20)

    if fg.get("seasonality", {}).get("enabled", False):
        ts = df.index
        hour = ts.hour.astype(float)
        dow = ts.dayofweek.astype(float)
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    if fg.get("volatility_regime", {}).get("enabled", False):
        p = cfg["features"]["volatility_regime"]
        ret = df["close"].pct_change()
        for w in p.get("realized_vol_windows", []):
            w = int(w)
            df[f"rv_{w}"] = realized_vol(ret, w)
            df[f"rv_z_{w}"] = _zscore(df[f"rv_{w}"], max(10, w * 5))
        for w in p.get("parkinson_windows", []):
            df[f"parkinson_{int(w)}"] = parkinson_vol(df["high"], df["low"], int(w))
        for w in p.get("gk_windows", []):
            df[f"gk_{int(w)}"] = garman_klass_vol(df["open"], df["high"], df["low"], df["close"], int(w))
        if "rv_z_24" in df.columns:
            df["high_vol_flag"] = (df["rv_z_24"] > 1.0).astype(int)
            df["low_vol_flag"] = (df["rv_z_24"] < -1.0).astype(int)
        if "adx" in df.columns:
            df["trend_flag"] = (df["adx"] > 25.0).astype(int)

    if fg.get("microstructure_klines", {}).get("enabled", False):
        p = cfg["features"]["microstructure_klines"]
        if "taker_buy_base_vol" in df.columns and "volume" in df.columns:
            df["taker_buy_ratio"] = df["taker_buy_base_vol"] / (df["volume"] + 1e-12)
            df["taker_imbalance"] = 2.0 * df["taker_buy_ratio"] - 1.0
        if "num_trades" in df.columns and "volume" in df.columns:
            df["avg_trade_size"] = df["volume"] / (df["num_trades"].astype(float) + 1e-12)
        for w in p.get("rolling_windows", []):
            w = int(w)
            if "taker_buy_ratio" in df.columns:
                df[f"taker_buy_ratio_z_{w}"] = _zscore(df["taker_buy_ratio"], w)
            if "taker_imbalance" in df.columns:
                df[f"taker_imbalance_z_{w}"] = _zscore(df["taker_imbalance"], w)
            if "num_trades" in df.columns:
                df[f"num_trades_z_{w}"] = _zscore(df["num_trades"].astype(float), w)

    if fg.get("derivatives", {}).get("enabled", False) and cfg["download"]["binance_futures"].get("enabled", False):
        deriv = _load_derivatives(raw_dir, symbol)
        if deriv:
            for name, ddf in deriv.items():
                source_key = f"derivatives:{name}"
                try:
                    source_last = _last_observation_from_frame(ddf)
                    if source_last is not None:
                        source_last_observed[source_key] = source_last
                    is_stale, staleness_hours, threshold_hours = _is_source_stale(source_key, source_last, ts_max, freshness_cfg)
                    if is_stale:
                        skipped.append(source_key)
                        stale_source_actions.append(
                            {
                                "source": source_key,
                                "reason": "stale",
                                "staleness_hours": staleness_hours,
                                "threshold_hours": threshold_hours,
                                "last_observation_utc": source_last.isoformat() if source_last is not None else None,
                            }
                        )
                        if logger:
                            logger.warning(
                                f"Skipping stale source {source_key}: staleness_hours={staleness_hours:.1f} threshold_hours={threshold_hours:.1f}"
                            )
                        continue
                    before_cols = set(df.columns)
                    df, ms = merge_asof_safe(df, ddf, source_name=source_key, logger=logger)
                    merge_stats.append(ms)
                    for col in [c for c in df.columns if c not in before_cols]:
                        column_source_map[col] = source_key
                except Exception as e:
                    skipped.append(source_key)
                    if logger:
                        logger.warning(f"Skipping derivatives source {name}: {e}")
            p = cfg["features"]["derivatives"]
            lags = [int(x) for x in p.get("lags", [])]
            roll_ws = [int(x) for x in p.get("rolling_windows", [])]
            d_cols = [c for c in df.columns if c in ("fundingRate", "sumOpenInterest", "sumOpenInterestValue", "longShortRatio", "buySellRatio", "buyVol", "sellVol")]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
                for col in d_cols:
                    source_name = column_source_map.get(col, "derivatives")
                    limited_history = _is_limited_history_derivative_feature(col)
                    for lag in lags:
                        if lag <= 0:
                            continue
                        if limited_history and lag > 6:
                            continue
                        feat_col = f"{col}_lag_{lag}"
                        df[feat_col] = df[col].shift(lag)
                        column_source_map[feat_col] = source_name
                    diff_col = f"{col}_diff_1"
                    df[diff_col] = df[col].diff(1)
                    column_source_map[diff_col] = source_name
                    for w in roll_ws:
                        if limited_history and int(w) > 24:
                            continue
                        feat_col = f"{col}_z_{w}"
                        df[feat_col] = _zscore(df[col], w)
                        column_source_map[feat_col] = source_name
        else:
            skipped.append("derivatives")
    else:
        skipped.append("derivatives")

    if fg.get("cross_asset", {}).get("enabled", False) and cfg["download"]["cross_asset"].get("enabled", False):
        syms = cfg["download"]["cross_asset"].get("symbols", [])
        frames = [x for x in (_load_cross_asset(raw_dir, s, interval) for s in syms) if x is not None]
        if frames:
            cross = pd.concat(frames, axis=1)
            cross = cross.loc[:, ~cross.columns.duplicated()]
            try:
                before_cols = set(df.columns)
                df, ms = merge_asof_safe(df, cross, source_name="cross_asset", logger=logger)
                merge_stats.append(ms)
                for col in [c for c in df.columns if c not in before_cols]:
                    column_source_map[col] = "cross_asset"
            except Exception as e:
                skipped.append("cross_asset")
                if logger:
                    logger.warning(f"Skipping cross_asset merge: {e}")
            p = cfg["features"]["cross_asset"]
            for s in syms:
                col = f"{s}_close"
                if col in df.columns:
                    ret = df[col].pct_change()
                    for lag in p.get("ret_lags", []):
                        feat_col = f"{s}_ret_lag_{int(lag)}"
                        df[feat_col] = ret.shift(int(lag))
                        column_source_map[feat_col] = "cross_asset"
                    for w in p.get("rolling_windows", []):
                        w = int(w)
                        if "log_ret" in df.columns:
                            btc_ret = df["close"].pct_change()
                            feat_col = f"corr_{s}_btc_{w}"
                            df[feat_col] = btc_ret.rolling(w).corr(ret)
                            column_source_map[feat_col] = "cross_asset"
        else:
            skipped.append("cross_asset")
    else:
        skipped.append("cross_asset")

    if fg.get("onchain", {}).get("enabled", False) and cfg["download"]["onchain"].get("enabled", False):
        series = _load_onchain(raw_dir)
        if series:
            for name, sdf in series.items():
                source_key = f"onchain:{name}"
                try:
                    source_last = _last_observation_from_frame(sdf)
                    if source_last is not None:
                        source_last_observed[source_key] = source_last
                    is_stale, staleness_hours, threshold_hours = _is_source_stale(source_key, source_last, ts_max, freshness_cfg)
                    if is_stale:
                        skipped.append(source_key)
                        stale_source_actions.append(
                            {
                                "source": source_key,
                                "reason": "stale",
                                "staleness_hours": staleness_hours,
                                "threshold_hours": threshold_hours,
                                "last_observation_utc": source_last.isoformat() if source_last is not None else None,
                            }
                        )
                        if logger:
                            logger.warning(
                                f"Skipping stale source {source_key}: staleness_hours={staleness_hours:.1f} threshold_hours={threshold_hours:.1f}"
                            )
                        continue
                    before_cols = set(df.columns)
                    df, ms = merge_asof_safe(df, sdf, source_name=source_key, logger=logger)
                    merge_stats.append(ms)
                    for col in [c for c in df.columns if c not in before_cols]:
                        column_source_map[col] = source_key
                except Exception as e:
                    skipped.append(source_key)
                    if logger:
                        logger.warning(f"Skipping onchain source {name}: {e}")
        else:
            skipped.append("onchain")
    else:
        skipped.append("onchain")

    # Macro (FRED)
    if fg.get("macro", {}).get("enabled", False) and cfg["download"].get("macro_fred", {}).get("enabled", False):
        mdf = _load_macro(raw_dir)
        if mdf is not None and len(mdf) > 0:
            source_last = _last_observation_from_frame(mdf)
            if source_last is not None:
                source_last_observed["macro:fred"] = source_last
            is_stale, staleness_hours, threshold_hours = _is_source_stale("macro:fred", source_last, ts_max, freshness_cfg)
            if is_stale:
                skipped.append("macro:fred")
                stale_source_actions.append(
                    {
                        "source": "macro:fred",
                        "reason": "stale",
                        "staleness_hours": staleness_hours,
                        "threshold_hours": threshold_hours,
                        "last_observation_utc": source_last.isoformat() if source_last is not None else None,
                    }
                )
                if logger:
                    logger.warning(
                        f"Skipping stale source macro:fred: staleness_hours={staleness_hours:.1f} threshold_hours={threshold_hours:.1f}"
                    )
            else:
                before_cols = set(df.columns)
                df, st = merge_asof_safe(df, mdf, source_name="macro:fred", logger=logger)
                merge_stats.append(st)
                for col in [c for c in df.columns if c not in before_cols]:
                    column_source_map[col] = "macro:fred"
        else:
            skipped.append("macro")
    else:
        skipped.append("macro")

    # Sentiment (Fear & Greed)
    if fg.get("sentiment", {}).get("enabled", False) and cfg["download"].get("sentiment_fng", {}).get("enabled", False):
        sdf = _load_sentiment(raw_dir)
        if sdf is not None and len(sdf) > 0:
            source_last = _last_observation_from_frame(sdf)
            if source_last is not None:
                source_last_observed["sentiment:fng"] = source_last
            is_stale, staleness_hours, threshold_hours = _is_source_stale("sentiment:fng", source_last, ts_max, freshness_cfg)
            if is_stale:
                skipped.append("sentiment:fng")
                stale_source_actions.append(
                    {
                        "source": "sentiment:fng",
                        "reason": "stale",
                        "staleness_hours": staleness_hours,
                        "threshold_hours": threshold_hours,
                        "last_observation_utc": source_last.isoformat() if source_last is not None else None,
                    }
                )
                if logger:
                    logger.warning(
                        f"Skipping stale source sentiment:fng: staleness_hours={staleness_hours:.1f} threshold_hours={threshold_hours:.1f}"
                    )
            else:
                before_cols = set(df.columns)
                df, st = merge_asof_safe(df, sdf, source_name="sentiment:fng", logger=logger)
                merge_stats.append(st)
                for col in [c for c in df.columns if c not in before_cols]:
                    column_source_map[col] = "sentiment:fng"
        else:
            skipped.append("sentiment")
    else:
        skipped.append("sentiment")

    # Alternative datasets (GitHub: crypto-market-data)
    if fg.get("crypto_market_data", {}).get("enabled", False) and cfg["download"].get("crypto_market_data", {}).get("enabled", False):
        cmd_df = _load_crypto_market_data(raw_dir)
        if cmd_df is not None and len(cmd_df) > 0:
            source_last = _last_observation_from_frame(cmd_df)
            if source_last is not None:
                source_last_observed["alt:crypto_market_data"] = source_last
            is_stale, staleness_hours, threshold_hours = _is_source_stale("alt:crypto_market_data", source_last, ts_max, freshness_cfg)
            if is_stale:
                skipped.append("alt:crypto_market_data")
                stale_source_actions.append(
                    {
                        "source": "alt:crypto_market_data",
                        "reason": "stale",
                        "staleness_hours": staleness_hours,
                        "threshold_hours": threshold_hours,
                        "last_observation_utc": source_last.isoformat() if source_last is not None else None,
                    }
                )
                if logger:
                    logger.warning(
                        "Skipping stale source alt:crypto_market_data: "
                        f"staleness_hours={staleness_hours:.1f} threshold_hours={threshold_hours:.1f}"
                    )
            else:
                before_cols = set(df.columns)
                df, st = merge_asof_safe(df, cmd_df, source_name="alt:crypto_market_data", logger=logger)
                merge_stats.append(st)
                for col in [c for c in df.columns if c not in before_cols]:
                    column_source_map[col] = "alt:crypto_market_data"
        else:
            skipped.append("crypto_market_data")
    else:
        skipped.append("crypto_market_data")

    # CFTC positioning (weekly)
    if fg.get("cftc_cot", {}).get("enabled", False) and cfg["download"].get("cftc_cot", {}).get("enabled", False):
        cdf = _load_cftc(raw_dir)
        if cdf is not None and len(cdf) > 0:
            source_last = _last_observation_from_frame(cdf)
            if source_last is not None:
                source_last_observed["cftc:cot"] = source_last
            is_stale, staleness_hours, threshold_hours = _is_source_stale("cftc:cot", source_last, ts_max, freshness_cfg)
            if is_stale:
                skipped.append("cftc:cot")
                stale_source_actions.append(
                    {
                        "source": "cftc:cot",
                        "reason": "stale",
                        "staleness_hours": staleness_hours,
                        "threshold_hours": threshold_hours,
                        "last_observation_utc": source_last.isoformat() if source_last is not None else None,
                    }
                )
                if logger:
                    logger.warning(
                        f"Skipping stale source cftc:cot: staleness_hours={staleness_hours:.1f} threshold_hours={threshold_hours:.1f}"
                    )
            else:
                before_cols = set(df.columns)
                df, st = merge_asof_safe(df, cdf, source_name="cftc:cot", logger=logger)
                merge_stats.append(st)
                for col in [c for c in df.columns if c not in before_cols]:
                    column_source_map[col] = "cftc:cot"
        else:
            skipped.append("cftc_cot")
    else:
        skipped.append("cftc_cot")

    # External-derived features (lags, diffs, z-scores) after merges
    ext_cfg = cfg["features"].get("external", {}) or {}
    ext_lags = list(ext_cfg.get("lags", []))
    ext_roll = list(ext_cfg.get("rolling_windows", []))

    ext_cols = [c for c in df.columns if c.startswith(("macro_", "fng_", "cmd_", "cftc_"))]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
        for col in ext_cols:
            source_name = column_source_map.get(col, "external")
            df[f"{col}_diff_1"] = df[col].diff(1)
            column_source_map[f"{col}_diff_1"] = source_name
            for lag in ext_lags:
                try:
                    lag_i = int(lag)
                except Exception:
                    continue
                if lag_i <= 0:
                    continue
                feat_col = f"{col}_lag_{lag_i}"
                df[feat_col] = df[col].shift(lag_i)
                column_source_map[feat_col] = source_name
            for w in ext_roll:
                try:
                    w_i = int(w)
                except Exception:
                    continue
                if w_i <= 2:
                    continue
                feat_col = f"{col}_z_{w_i}"
                df[feat_col] = _zscore(df[col], w_i)
                column_source_map[feat_col] = source_name
    max_nan_frac_global = float(cfg["features"].get("max_nan_frac_per_col", 0.15))
    max_nan_frac_recent = float(cfg["features"].get("max_nan_frac_per_col_recent", max_nan_frac_global))
    recent_days = int(cfg["features"].get("nan_frac_recent_window_days", 0) or 0)
    reporting_cfg = cfg.get("reporting", {}) or {}
    sparse_keep_recent_days = int(reporting_cfg.get("sparse_keep_recent_days", 45) or 45)
    sparse_keep_min_non_nan_frac = float(reporting_cfg.get("sparse_keep_min_non_nan_frac", 0.6) or 0.6)

    nan_frac_global = df.isna().mean()
    if recent_days > 0 and len(df) > 10:
        recent_start = df.index.max() - pd.Timedelta(days=recent_days)
        nan_frac_recent = df.loc[df.index >= recent_start].isna().mean()
    else:
        nan_frac_recent = nan_frac_global

    drop_cols = []
    short_recent_start = df.index.max() - pd.Timedelta(days=max(1, sparse_keep_recent_days))
    for c in df.columns:
        if c in ("ret_next",):
            continue
        if _is_limited_history_derivative_feature(c):
            short_recent = df.loc[df.index >= short_recent_start, [c]]
            if not short_recent.empty:
                recent_non_nan_frac = float(1.0 - short_recent.isna().mean().iloc[0])
                if recent_non_nan_frac >= sparse_keep_min_non_nan_frac:
                    continue
        if float(nan_frac_global.get(c, 0.0)) > max_nan_frac_global and float(nan_frac_recent.get(c, 0.0)) > max_nan_frac_recent:
            drop_cols.append(c)

    if drop_cols:
        df = df.drop(columns=drop_cols)
        for col in drop_cols:
            column_source_map.pop(col, None)
        if logger:
            logger.warning(
                f"Dropped {len(drop_cols)} columns with NaN frac > global={max_nan_frac_global} AND recent={max_nan_frac_recent}: {drop_cols[:10]}..."
            )

    # Coverage policy: optionally truncate start so "most" features exist.
    cov_cfg = cfg["features"].get("coverage", {}) or {}
    policy = str(cov_cfg.get("policy", "keep_and_impute")).strip().lower()
    if policy == "truncate_to_common_start":
        q = float(cov_cfg.get("truncate_quantile", 1.0))
        q = min(max(q, 0.0), 1.0)
        feat_cols_cov = [c for c in df.columns if c not in ("ret_next",)]
        first_valid_ns = []
        for c in feat_cols_cov:
            ts0 = df[c].first_valid_index()
            if ts0 is None:
                continue
            try:
                first_valid_ns.append(pd.Timestamp(ts0).value)
            except Exception:
                continue
        if first_valid_ns:
            cutoff_ns = int(np.quantile(np.array(first_valid_ns, dtype=np.int64), q))
            cutoff_ts = pd.to_datetime(cutoff_ns, utc=True)
            before = len(df)
            df = df.loc[df.index >= cutoff_ts]
            after = len(df)
            if logger:
                logger.warning(f"Coverage policy truncate_to_common_start: q={q} cutoff={cutoff_ts} rows {before}->{after}")

    if cfg["features"].get("dropna", True) and len(df) > 2:
        last = df.tail(1)
        body = df.iloc[:-1].dropna(axis=0)
        df = pd.concat([body, last], axis=0)

    cleanup_summary: Dict[str, Any] = {
        "enabled": bool(spot_cleanup_cfg.get("enabled", False)),
        "bars_after_gap": int(spot_cleanup_cfg.get("bars_after_gap", 24) or 24),
        "gap_count": int(len(gaps)),
        "dropped_rows": 0,
    }
    if cleanup_summary["enabled"] and gaps:
        cleanup_mask = gap_cleanup_mask(
            df.index,
            gaps,
            interval,
            bars_after_gap=cleanup_summary["bars_after_gap"],
        )
        cleanup_summary["dropped_rows"] = int(cleanup_mask.sum())
        if cleanup_summary["dropped_rows"] > 0:
            df = df.loc[~cleanup_mask].copy()
            if logger:
                logger.info(
                    f"Spot history cleanup dropped {cleanup_summary['dropped_rows']} rows after continuity gaps "
                    f"(bars_after_gap={cleanup_summary['bars_after_gap']})"
                )

    source_diagnostics = _build_source_diagnostics(
        df=df,
        column_source_map=column_source_map,
        merge_stats=merge_stats,
        recent_days=int(reporting_cfg.get("source_recent_days", 90) or 90),
        recent_only_age_days=int(reporting_cfg.get("recent_only_age_days", 120) or 120),
        source_last_observed=source_last_observed,
    )

    df = df.reset_index().rename(columns={"index": "ts"})
    df, ts_norm_stats = normalize_ts_column(df, source_name="final_features", ts_candidates=("ts",))

    feature_cols = [c for c in df.columns if c not in ("ts", "ret_next")]
    leakage_flags = [c for c in feature_cols if ("lead" in c.lower() or "next" in c.lower())]
    if leakage_flags:
        raise ValueError(f"Leakage guard failed, suspicious future-like feature columns: {leakage_flags[:20]}")

    compression = "gzip" if str(out_path).endswith(".gz") else None
    df.to_csv(out_path, index=False, compression=compression)

    nan_by_col = df.isna().mean().sort_values(ascending=False).to_dict()
    manifest = {
        "created_at_utc": utc_now().isoformat(),
        "output_path": str(out_path),
        "output_rows": int(len(df)),
        "output_cols": int(df.shape[1]),
        "ts_start_utc": str(df["ts"].min()) if len(df) else None,
        "ts_end_utc": str(df["ts"].max()) if len(df) else None,
        "config_hash": cfg_hash,
        "input_files": sources_meta,
        "continuity": {
            "gaps_count": int(len(gaps)),
            "gaps_first_10": gaps[:10],
            "cleanup": cleanup_summary,
        },
        "merge_stats": merge_stats,
        "ts_normalization": ts_norm_stats,
        "nan_by_column": nan_by_col,
        "source_diagnostics": source_diagnostics,
        "stale_source_actions": stale_source_actions,
        "leakage_guard": {
            "ok": len(leakage_flags) == 0,
            "flags": leakage_flags,
        },
        "skipped_groups": sorted(set(skipped)),
    }
    atomic_write_json(manifest, manifest_path)

    if logger:
        logger.info(
            f"Saved features -> {out_path} ({len(df)} rows, {df.shape[1]} cols). "
            f"Manifest -> {manifest_path}. Skipped groups: {sorted(set(skipped))}"
        )
    return out_path
