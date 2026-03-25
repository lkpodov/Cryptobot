from __future__ import annotations

import copy
import json
import logging
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from cryptobot.config import load_config
from cryptobot.runtime_pipeline import interval_to_timedelta, refresh_prediction_artifacts
from cryptobot.utils import atomic_write_json, ensure_dir, read_csv, utc_now


INDICATOR_ORDER = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "vol_6",
    "vol_24",
    "range",
    "lower_wick",
    "vol_rel",
    "atrp_14",
    "rsi_14",
    "rsi_14_chg",
    "macd_hist",
    "bb_width_20",
    "bb_pctb_20",
]

IMPORTANCE_SOURCE_MAP = {
    "ret_1": "log_ret_lag_1",
    "ret_3": "log_ret_lag_3",
    "ret_6": "log_ret_lag_6",
    "ret_12": "log_ret_lag_12",
    "vol_6": "rv_6",
    "vol_24": "rv_24",
    "range": "hl_range",
    "lower_wick": None,
    "vol_rel": "volume_z_20",
    "atrp_14": "atr",
    "rsi_14": "rsi",
    "rsi_14_chg": "rsi",
    "macd_hist": "macd_hist",
    "bb_width_20": "bb_width",
    "bb_pctb_20": "bb_width",
}


@dataclass
class ServiceRefreshResult:
    payload: Dict[str, Any]
    run_id: str = ""


def _as_utc_ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _ts_to_z(value: Any) -> str:
    return _as_utc_ts(value).isoformat().replace("+00:00", "Z")


def _json_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    if not np.isfinite(out):
        return None
    return out


def _normalized_symbol(symbol: str) -> str:
    text = str(symbol or "").strip()
    if "/" in text:
        return text
    for quote in ("USDT", "USDC", "FDUSD", "BUSD", "BTC", "ETH", "EUR", "TRY"):
        if text.endswith(quote) and len(text) > len(quote):
            return f"{text[:-len(quote)]}/{quote}"
    return text


def _resolve_path(path_str: str | Path, config_path: str | Path) -> Path:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return path
    cfg_dir = Path(config_path).resolve().parent
    cwd_candidate = Path.cwd() / path
    cfg_candidate = cfg_dir / path
    if cwd_candidate.exists():
        return cwd_candidate
    if cfg_candidate.exists():
        return cfg_candidate
    return cwd_candidate


def _load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        return pd.DataFrame()
    df = read_csv(dataset_path)
    if "ts" not in df.columns:
        return pd.DataFrame()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts").drop_duplicates(subset=["ts"], keep="last")
    return df.reset_index(drop=True)


def _load_feature_importance_map(feature_importance_path: Path, task_name: str) -> Dict[str, float]:
    if not feature_importance_path.exists():
        return {}
    try:
        df = pd.read_csv(feature_importance_path)
    except Exception:
        return {}
    if df.empty or "feature" not in df.columns or "importance" not in df.columns:
        return {}
    if "task" in df.columns:
        task_df = df[df["task"].astype(str) == str(task_name)]
        if not task_df.empty:
            df = task_df
    df["importance"] = pd.to_numeric(df["importance"], errors="coerce").fillna(0.0)
    grouped = df.groupby("feature", as_index=False)["importance"].sum()
    return {str(row["feature"]): float(row["importance"]) for _, row in grouped.iterrows()}


def _compute_bb_pctb_20(df: pd.DataFrame) -> Optional[float]:
    if df.empty or "close" not in df.columns:
        return None
    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    if len(close) < 20:
        return None
    window = close.tail(20)
    ma = float(window.mean())
    sd = float(window.std(ddof=0))
    upper = ma + 2.0 * sd
    lower = ma - 2.0 * sd
    denom = upper - lower
    if abs(denom) < 1e-12:
        return None
    return (float(window.iloc[-1]) - lower) / denom


def _compute_indicator_value(name: str, df: pd.DataFrame) -> Optional[float]:
    if df.empty:
        return None
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else None

    if name == "ret_1":
        return _json_float(last.get("log_ret_lag_1"))
    if name == "ret_3":
        return _json_float(last.get("log_ret_lag_3"))
    if name == "ret_6":
        return _json_float(last.get("log_ret_lag_6"))
    if name == "ret_12":
        return _json_float(last.get("log_ret_lag_12"))
    if name == "vol_6":
        return _json_float(last.get("rv_6"))
    if name == "vol_24":
        return _json_float(last.get("rv_24"))
    if name == "range":
        return _json_float(last.get("hl_range"))
    if name == "lower_wick":
        low = _json_float(last.get("low"))
        open_ = _json_float(last.get("open"))
        close = _json_float(last.get("close"))
        if low is None or open_ is None or close is None:
            return None
        return (min(open_, close) - low) / (abs(close) + 1e-12)
    if name == "vol_rel":
        volume = _json_float(last.get("volume"))
        volume_mean = _json_float(last.get("volume_mean_20"))
        if volume is None or volume_mean is None or abs(volume_mean) < 1e-12:
            return None
        return volume / volume_mean
    if name == "atrp_14":
        atr = _json_float(last.get("atr"))
        close = _json_float(last.get("close"))
        if atr is None or close is None or abs(close) < 1e-12:
            return None
        return atr / close
    if name == "rsi_14":
        return _json_float(last.get("rsi"))
    if name == "rsi_14_chg":
        if prev is None:
            return None
        current_rsi = _json_float(last.get("rsi"))
        prev_rsi = _json_float(prev.get("rsi"))
        if current_rsi is None or prev_rsi is None:
            return None
        return current_rsi - prev_rsi
    if name == "macd_hist":
        return _json_float(last.get("macd_hist"))
    if name == "bb_width_20":
        return _json_float(last.get("bb_width"))
    if name == "bb_pctb_20":
        return _compute_bb_pctb_20(df)
    return None


def _normalize_importance_rows(rows: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    total = float(sum(float(row.get("_raw_importance", 0.0)) for row in rows))
    for row in rows:
        raw = float(row.pop("_raw_importance", 0.0))
        row["importance"] = (raw / total) if total > 0.0 else 0.0
    return rows


def build_external_prediction_payload(
    *,
    internal_prediction: Dict[str, Any],
    dataset_path: str | Path,
    feature_importance_path: Optional[str | Path] = None,
    generated_at: Any = None,
) -> Dict[str, Any]:
    dataset = _load_dataset(Path(dataset_path))
    feature_importance = _load_feature_importance_map(
        Path(feature_importance_path) if feature_importance_path is not None else Path(""),
        str(internal_prediction.get("task") or "binary_up_down"),
    )
    generated_ts = _as_utc_ts(generated_at or utc_now())
    interval = str(internal_prediction.get("interval") or internal_prediction.get("timeframe") or "")
    open_ts = _as_utc_ts(internal_prediction.get("predict_for_utc"))
    close_ts = open_ts + interval_to_timedelta(interval)

    proba = internal_prediction.get("proba", {}) or {}
    up = _json_float(proba.get("UP"))
    down = _json_float(proba.get("DOWN"))
    rows = []
    for name in INDICATOR_ORDER:
        source_feature = IMPORTANCE_SOURCE_MAP.get(name)
        rows.append(
            {
                "name": name,
                "value": _compute_indicator_value(name, dataset),
                "_raw_importance": max(0.0, float(feature_importance.get(source_feature, 0.0))) if source_feature else 0.0,
            }
        )

    return {
        "symbol": _normalized_symbol(str(internal_prediction.get("symbol") or "")),
        "timeframe": interval,
        "generated_at_utc": _ts_to_z(generated_ts),
        "predicted_candle_open_utc": _ts_to_z(open_ts),
        "predicted_candle_close_utc": _ts_to_z(close_ts),
        "probabilities": {
            "UP": up if up is not None else 0.0,
            "FLAT": 0.0,
            "DOWN": down if down is not None else 0.0,
        },
        "indicators": _normalize_importance_rows(rows),
    }


def refresh_external_prediction(
    *,
    config_path: str | Path,
    mode: Optional[str] = None,
    logger=None,
    repair_gaps: bool = False,
) -> ServiceRefreshResult:
    cfg = load_config(config_path, mode=mode)
    result = refresh_prediction_artifacts(cfg, logger=logger, repair_gaps=repair_gaps)
    internal_prediction = result["prediction"]
    dataset_path = _resolve_path(str(internal_prediction.get("source_dataset") or result["dataset_path"]), config_path)
    run_dir = internal_prediction.get("run_dir")
    feature_importance_path: Optional[Path] = None
    if run_dir:
        feature_importance_path = _resolve_path(
            Path(str(run_dir)) / "reports" / "tables" / "feature_importance.csv",
            config_path,
        )
    payload = build_external_prediction_payload(
        internal_prediction=internal_prediction,
        dataset_path=dataset_path,
        feature_importance_path=feature_importance_path,
    )
    return ServiceRefreshResult(payload=payload, run_id=str(internal_prediction.get("run_id") or ""))


class PredictionService:
    def __init__(
        self,
        *,
        config_path: str | Path,
        mode: Optional[str] = None,
        logger=None,
        repair_gaps: bool = False,
        refresh_fn: Optional[Callable[[], ServiceRefreshResult | Dict[str, Any]]] = None,
        now_fn: Optional[Callable[[], pd.Timestamp]] = None,
    ) -> None:
        self.config_path = Path(config_path).resolve()
        self.mode = mode
        self.logger = logger or logging.getLogger("cryptobot.prediction_service")
        self.repair_gaps = repair_gaps
        self._refresh_fn = refresh_fn
        self._now_fn = now_fn or utc_now
        self._lock = threading.RLock()
        self._cache_payload: Optional[Dict[str, Any]] = None
        self._cache_run_id = ""
        self._last_history_key = ""

        cfg = load_config(self.config_path, mode=self.mode)
        self._cfg = cfg
        external_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / "predictions" / "external")
        self._latest_path = external_dir / "latest.json"
        self._history_path = external_dir / "history.jsonl"
        self._load_cache_from_disk()
        if self._cache_payload is None:
            self._bootstrap_cache_from_internal_latest()

    @property
    def has_cache(self) -> bool:
        return self._cache_payload is not None

    def _coerce_refresh_result(self, result: ServiceRefreshResult | Dict[str, Any]) -> ServiceRefreshResult:
        if isinstance(result, ServiceRefreshResult):
            return result
        if isinstance(result, dict) and "payload" in result:
            return ServiceRefreshResult(payload=copy.deepcopy(result["payload"]), run_id=str(result.get("run_id") or ""))
        raise TypeError("refresh_fn must return ServiceRefreshResult or {'payload': ..., 'run_id': ...}")

    def _load_cache_from_disk(self) -> None:
        if self._latest_path.exists():
            try:
                payload = json.loads(self._latest_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    self._cache_payload = payload
            except Exception:
                self._cache_payload = None

        if not self._history_path.exists():
            return
        last_record: Optional[Dict[str, Any]] = None
        with self._history_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    last_record = parsed
        if not last_record:
            return
        payload = last_record.get("payload")
        if self._cache_payload is None and isinstance(payload, dict):
            self._cache_payload = payload
        self._cache_run_id = str(last_record.get("run_id") or "")
        self._last_history_key = str(last_record.get("key") or self._make_history_key(payload, self._cache_run_id))

    def _bootstrap_cache_from_internal_latest(self) -> None:
        internal_latest = Path(self._cfg["paths"]["artifacts_dir"]) / "predictions" / "latest.json"
        if not internal_latest.exists():
            return
        try:
            internal_prediction = json.loads(internal_latest.read_text(encoding="utf-8"))
            dataset_path = _resolve_path(str(internal_prediction.get("source_dataset") or ""), self.config_path)
            run_dir = str(internal_prediction.get("run_dir") or "")
            feature_importance_path = None
            if run_dir:
                feature_importance_path = _resolve_path(Path(run_dir) / "reports" / "tables" / "feature_importance.csv", self.config_path)
            payload = build_external_prediction_payload(
                internal_prediction=internal_prediction,
                dataset_path=dataset_path,
                feature_importance_path=feature_importance_path,
                generated_at=internal_prediction.get("created_at_utc"),
            )
            atomic_write_json(payload, self._latest_path)
            self._cache_payload = payload
            self._cache_run_id = str(internal_prediction.get("run_id") or "")
            self._append_history(payload, self._cache_run_id)
        except Exception as exc:
            if self.logger:
                self.logger.warning(f"Failed to bootstrap external cache from internal latest.json: {exc}")

    def _make_history_key(self, payload: Optional[Dict[str, Any]], run_id: str) -> str:
        if not isinstance(payload, dict):
            return ""
        return "|".join(
            [
                str(payload.get("symbol") or ""),
                str(payload.get("timeframe") or ""),
                str(payload.get("predicted_candle_open_utc") or ""),
                str(run_id or ""),
            ]
        )

    def _payload_is_fresh(self, payload: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(payload, dict):
            return False
        close_utc = payload.get("predicted_candle_close_utc")
        if not close_utc:
            return False
        try:
            close_ts = _as_utc_ts(close_utc)
        except Exception:
            return False
        return self._now_fn() < close_ts

    def _append_history(self, payload: Dict[str, Any], run_id: str) -> None:
        key = self._make_history_key(payload, run_id)
        if not key or key == self._last_history_key:
            return
        ensure_dir(self._history_path.parent)
        record = {
            "saved_at_utc": _ts_to_z(self._now_fn()),
            "run_id": run_id,
            "key": key,
            "payload": payload,
        }
        with self._history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._last_history_key = key

    def refresh_latest_prediction(self) -> Dict[str, Any]:
        refresh_fn = self._refresh_fn or (
            lambda: refresh_external_prediction(
                config_path=self.config_path,
                mode=self.mode,
                logger=self.logger,
                repair_gaps=self.repair_gaps,
            )
        )
        result = self._coerce_refresh_result(refresh_fn())
        payload = copy.deepcopy(result.payload)
        atomic_write_json(payload, self._latest_path)
        self._append_history(payload, result.run_id)
        self._cache_payload = payload
        self._cache_run_id = result.run_id
        return copy.deepcopy(payload)

    def get_latest_prediction(self, force_refresh: bool = False) -> Dict[str, Any]:
        with self._lock:
            if not force_refresh and self._payload_is_fresh(self._cache_payload):
                return copy.deepcopy(self._cache_payload)
            try:
                return self.refresh_latest_prediction()
            except Exception as exc:
                if self._cache_payload is not None:
                    if self.logger:
                        self.logger.warning(f"Prediction refresh failed, serving cached payload: {exc}")
                    return copy.deepcopy(self._cache_payload)
                raise

    def get_health_payload(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "has_cache": self._cache_payload is not None,
                "cache_fresh": self._payload_is_fresh(self._cache_payload),
            }


def build_prediction_http_server(service: PredictionService, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    logger = service.logger

    class Handler(BaseHTTPRequestHandler):
        def _write_json(self, status_code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/healthz":
                self._write_json(200, service.get_health_payload())
                return
            if path == "/prediction/latest":
                try:
                    payload = service.get_latest_prediction()
                except Exception as exc:
                    self._write_json(503, {"error": str(exc)})
                    return
                self._write_json(200, payload)
                return
            self._write_json(404, {"error": "not_found"})

        def log_message(self, format: str, *args: Any) -> None:
            if logger:
                logger.info("HTTP %s - %s", self.client_address[0], format % args)

    return ThreadingHTTPServer((host, port), Handler)


def serve_prediction_api(
    *,
    config_path: str | Path,
    mode: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    logger=None,
    repair_gaps: bool = False,
) -> None:
    service = PredictionService(
        config_path=config_path,
        mode=mode,
        logger=logger,
        repair_gaps=repair_gaps,
    )
    server = build_prediction_http_server(service, host=host, port=port)
    if logger:
        logger.info(f"Prediction HTTP server listening on http://{host}:{port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()
