import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cryptobot.prediction_service import (
    PredictionService,
    ServiceRefreshResult,
    build_external_prediction_payload,
    build_prediction_http_server,
)


class MutableNow:
    def __init__(self, value: str):
        self.value = pd.Timestamp(value)

    def __call__(self):
        return self.value


def _write_minimal_config(path: Path, data_dir: Path, artifacts_dir: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "paths:",
                f"  data_dir: {data_dir.as_posix()}",
                f"  artifacts_dir: {artifacts_dir.as_posix()}",
                "data:",
                "  symbol: BTCUSDT",
                "  interval: 1h",
                "features:",
                "  output_filename: dataset_features.csv.gz",
            ]
        ),
        encoding="utf-8",
    )


class PredictionServiceTests(unittest.TestCase):
    def test_build_external_prediction_payload_maps_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = root / "dataset.csv.gz"
            feature_path = root / "feature_importance.csv"

            ts = pd.date_range("2026-01-01 00:00:00", periods=25, freq="h", tz="UTC")
            close = [100.0 + i for i in range(25)]
            df = pd.DataFrame(
                {
                    "ts": ts,
                    "open": [99.0 + i for i in range(25)],
                    "high": [101.0 + i for i in range(25)],
                    "low": [98.0 + i for i in range(25)],
                    "close": close,
                    "volume": [100.0] * 24 + [250.0],
                    "volume_mean_20": [125.0] * 25,
                    "atr": [5.0] * 24 + [6.2],
                    "rsi": [40.0 + i for i in range(25)],
                    "macd_hist": [0.1] * 24 + [0.33],
                    "bb_width": [0.08] * 24 + [0.12],
                    "rv_6": [0.05] * 24 + [0.2],
                    "rv_24": [0.1] * 24 + [0.4],
                    "hl_range": [0.03] * 24 + [8.0 / 124.0],
                    "log_ret_lag_1": [0.01] * 25,
                    "log_ret_lag_3": [0.03] * 25,
                    "log_ret_lag_6": [0.06] * 25,
                    "log_ret_lag_12": [0.12] * 25,
                }
            )
            df.loc[df.index[-1], ["open", "high", "low", "close"]] = [120.0, 126.0, 118.0, 124.0]
            df.loc[df.index[-2], "rsi"] = 50.0
            df.loc[df.index[-1], "rsi"] = 55.0
            df.to_csv(dataset_path, index=False, compression="gzip")

            pd.DataFrame(
                [
                    {"task": "binary_up_down", "model": "m1", "feature": "log_ret_lag_1", "importance": 10},
                    {"task": "binary_up_down", "model": "m1", "feature": "log_ret_lag_3", "importance": 5},
                    {"task": "binary_up_down", "model": "m1", "feature": "log_ret_lag_6", "importance": 4},
                    {"task": "binary_up_down", "model": "m1", "feature": "log_ret_lag_12", "importance": 3},
                    {"task": "binary_up_down", "model": "m1", "feature": "rv_6", "importance": 6},
                    {"task": "binary_up_down", "model": "m1", "feature": "rv_24", "importance": 7},
                    {"task": "binary_up_down", "model": "m1", "feature": "hl_range", "importance": 8},
                    {"task": "binary_up_down", "model": "m1", "feature": "volume_z_20", "importance": 9},
                    {"task": "binary_up_down", "model": "m1", "feature": "atr", "importance": 11},
                    {"task": "binary_up_down", "model": "m1", "feature": "rsi", "importance": 12},
                    {"task": "binary_up_down", "model": "m1", "feature": "macd_hist", "importance": 13},
                    {"task": "binary_up_down", "model": "m1", "feature": "bb_width", "importance": 14},
                ]
            ).to_csv(feature_path, index=False)

            payload = build_external_prediction_payload(
                internal_prediction={
                    "symbol": "BTCUSDT",
                    "interval": "1h",
                    "predict_for_utc": "2026-01-02T01:00:00+00:00",
                    "task": "binary_up_down",
                    "proba": {"UP": 0.4757, "DOWN": 0.5243},
                },
                dataset_path=dataset_path,
                feature_importance_path=feature_path,
                generated_at="2026-01-02T00:59:00+00:00",
            )

            indicators = {row["name"]: row for row in payload["indicators"]}
            close_window = pd.Series(close[-20:], dtype=float)
            ma = float(close_window.mean())
            sd = float(close_window.std(ddof=0))
            expected_bb_pctb = (close_window.iloc[-1] - (ma - 2.0 * sd)) / ((ma + 2.0 * sd) - (ma - 2.0 * sd))

            self.assertEqual(payload["symbol"], "BTC/USDT")
            self.assertEqual(payload["timeframe"], "1h")
            self.assertEqual(payload["generated_at_utc"], "2026-01-02T00:59:00Z")
            self.assertEqual(payload["predicted_candle_open_utc"], "2026-01-02T01:00:00Z")
            self.assertEqual(payload["predicted_candle_close_utc"], "2026-01-02T02:00:00Z")
            self.assertEqual(payload["probabilities"]["FLAT"], 0.0)
            self.assertAlmostEqual(indicators["lower_wick"]["value"], (120.0 - 118.0) / 124.0)
            self.assertAlmostEqual(indicators["vol_rel"]["value"], 2.0)
            self.assertAlmostEqual(indicators["atrp_14"]["value"], 6.2 / 124.0)
            self.assertAlmostEqual(indicators["rsi_14_chg"]["value"], 5.0)
            self.assertAlmostEqual(indicators["bb_pctb_20"]["value"], expected_bb_pctb)
            self.assertAlmostEqual(sum(row["importance"] for row in payload["indicators"]), 1.0)
            self.assertAlmostEqual(indicators["bb_width_20"]["importance"], 14.0 / 128.0)
            self.assertAlmostEqual(indicators["bb_pctb_20"]["importance"], 14.0 / 128.0)
            self.assertAlmostEqual(indicators["rsi_14"]["importance"], 12.0 / 128.0)
            self.assertAlmostEqual(indicators["rsi_14_chg"]["importance"], 12.0 / 128.0)

    def test_prediction_service_dedupes_history_and_refreshes_on_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            artifacts_dir = root / "artifacts"
            cfg_path = root / "config.yaml"
            _write_minimal_config(cfg_path, data_dir, artifacts_dir)

            now = MutableNow("2026-01-01T10:30:00Z")
            payload1 = {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "generated_at_utc": "2026-01-01T10:00:10Z",
                "predicted_candle_open_utc": "2026-01-01T10:00:00Z",
                "predicted_candle_close_utc": "2026-01-01T11:00:00Z",
                "probabilities": {"UP": 0.4, "FLAT": 0.0, "DOWN": 0.6},
                "indicators": [],
            }
            payload2 = {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "generated_at_utc": "2026-01-01T11:00:10Z",
                "predicted_candle_open_utc": "2026-01-01T11:00:00Z",
                "predicted_candle_close_utc": "2026-01-01T12:00:00Z",
                "probabilities": {"UP": 0.7, "FLAT": 0.0, "DOWN": 0.3},
                "indicators": [],
            }
            results = [
                ServiceRefreshResult(payload=payload1, run_id="r1"),
                ServiceRefreshResult(payload=payload1, run_id="r1"),
                ServiceRefreshResult(payload=payload2, run_id="r2"),
            ]
            calls = []

            def fake_refresh():
                calls.append(len(calls) + 1)
                return results[min(len(calls) - 1, len(results) - 1)]

            service = PredictionService(
                config_path=cfg_path,
                refresh_fn=fake_refresh,
                now_fn=now,
            )

            first = service.get_latest_prediction(force_refresh=True)
            second = service.get_latest_prediction(force_refresh=True)
            history_path = artifacts_dir / "predictions" / "external" / "history.jsonl"

            self.assertEqual(first["predicted_candle_open_utc"], payload1["predicted_candle_open_utc"])
            self.assertEqual(second["predicted_candle_open_utc"], payload1["predicted_candle_open_utc"])
            self.assertEqual(len(history_path.read_text(encoding="utf-8").splitlines()), 1)

            now.value = pd.Timestamp("2026-01-01T11:05:00Z")
            refreshed = service.get_latest_prediction()

            self.assertEqual(refreshed["predicted_candle_open_utc"], payload2["predicted_candle_open_utc"])
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(history_path.read_text(encoding="utf-8").splitlines()), 2)
            latest_path = artifacts_dir / "predictions" / "external" / "latest.json"
            latest_payload = json.loads(latest_path.read_text(encoding="utf-8"))
            self.assertEqual(latest_payload["predicted_candle_open_utc"], payload2["predicted_candle_open_utc"])

            service.get_latest_prediction()
            self.assertEqual(len(calls), 3)

    def test_http_server_serves_cached_payload_when_refresh_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            artifacts_dir = root / "artifacts"
            cfg_path = root / "config.yaml"
            _write_minimal_config(cfg_path, data_dir, artifacts_dir)

            now = MutableNow("2026-01-01T10:30:00Z")
            payload = {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "generated_at_utc": "2026-01-01T10:00:10Z",
                "predicted_candle_open_utc": "2026-01-01T10:00:00Z",
                "predicted_candle_close_utc": "2026-01-01T11:00:00Z",
                "probabilities": {"UP": 0.45, "FLAT": 0.0, "DOWN": 0.55},
                "indicators": [],
            }

            service = PredictionService(
                config_path=cfg_path,
                refresh_fn=lambda: ServiceRefreshResult(payload=payload, run_id="r1"),
                now_fn=now,
            )
            service.get_latest_prediction(force_refresh=True)

            def failing_refresh():
                raise RuntimeError("refresh failed")

            service._refresh_fn = failing_refresh
            now.value = pd.Timestamp("2026-01-01T11:30:00Z")

            server = build_prediction_http_server(service, host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{server.server_address[1]}"
                with urlopen(f"{base_url}/healthz") as response:
                    health = json.loads(response.read().decode("utf-8"))
                with urlopen(f"{base_url}/prediction/latest") as response:
                    latest = json.loads(response.read().decode("utf-8"))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            self.assertTrue(health["ok"])
            self.assertTrue(health["has_cache"])
            self.assertEqual(latest["predicted_candle_open_utc"], payload["predicted_candle_open_utc"])


if __name__ == "__main__":
    unittest.main()
