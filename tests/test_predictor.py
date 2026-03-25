import json
import tempfile
import unittest
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cryptobot.modeling.ensemble import EnsemblePredictor
from cryptobot.predictor import predict_next


class ConstantProbModel:
    def __init__(self, p_up: float):
        self.p_up = float(p_up)

    def predict_proba(self, x):
        n = len(x)
        return np.column_stack([np.full(n, 1.0 - self.p_up), np.full(n, self.p_up)])


class PredictorTests(unittest.TestCase):
    def test_predict_next_writes_prediction_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            artifacts_dir = root / "artifacts"
            processed_dir = data_dir / "processed"
            processed_dir.mkdir(parents=True)

            df = pd.DataFrame(
                {
                    "ts": pd.date_range("2026-01-01 00:00:00", periods=4, freq="h", tz="UTC"),
                    "close": [100.0, 101.0, 102.0, 103.0],
                    "feat1": [1.0, 2.0, 3.0, 4.0],
                    "ret_next": [0.01, -0.01, 0.02, np.nan],
                }
            )
            dataset_path = processed_dir / "dataset_features.csv.gz"
            df.to_csv(dataset_path, index=False, compression="gzip")

            run_id = "20260101_000000"
            ensemble_dir = artifacts_dir / "runs" / run_id / "models" / "binary_up_down" / "ensemble"
            ensemble_dir.mkdir(parents=True)
            ensemble = EnsemblePredictor(
                members=[{"name": "m1", "model": ConstantProbModel(0.6), "calibrator": None}],
                strategy="weighted_average",
                weights={"m1": 1.0},
                member_order=["m1"],
                feature_columns=["close", "feat1"],
            )
            joblib.dump(ensemble, ensemble_dir / "model.joblib")

            cfg = {
                "paths": {"data_dir": str(data_dir), "artifacts_dir": str(artifacts_dir)},
                "features": {"output_filename": "dataset_features.csv.gz"},
                "data": {"symbol": "BTCUSDT", "interval": "1h"},
                "predict": {"save_explanations": True, "recent_predictions_keep": 10, "explain_top_n": 5},
            }

            result = predict_next(cfg, run_id=run_id)

            self.assertEqual(result["run_id"], run_id)
            self.assertEqual(result["predicted"], "UP")
            latest_json = artifacts_dir / "predictions" / "latest.json"
            next_json = artifacts_dir / "runs" / run_id / "predictions" / "next.json"
            self.assertTrue(latest_json.exists())
            self.assertTrue(next_json.exists())
            latest_payload = json.loads(latest_json.read_text(encoding="utf-8"))
            self.assertEqual(latest_payload["run_id"], run_id)
