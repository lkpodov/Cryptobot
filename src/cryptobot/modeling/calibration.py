from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from cryptobot.utils import filter_kwargs_by_signature


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class BinaryCalibrator:
    def fit(self, proba_up: np.ndarray, y_true: np.ndarray) -> "BinaryCalibrator":
        raise NotImplementedError

    def transform(self, proba_up: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class PlattCalibrator(BinaryCalibrator):
    def __init__(self):
        self.model: Optional[LogisticRegression] = None

    def fit(self, proba_up: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        x = _logit(np.asarray(proba_up)).reshape(-1, 1)
        y = np.asarray(y_true).astype(int)

        candidates = [
            {"solver": "lbfgs", "max_iter": 1000},
            {"C": 1e6, "solver": "lbfgs", "max_iter": 2000},
            {"C": 1.0, "solver": "lbfgs", "max_iter": 2000},
        ]

        lr = None
        last_error: Optional[Exception] = None
        for kw in candidates:
            try:
                params = filter_kwargs_by_signature(LogisticRegression, kw)
                lr_candidate = LogisticRegression(**params)
                lr_candidate.fit(x, y)
                lr = lr_candidate
                break
            except Exception as e:
                last_error = e
                continue

        if lr is None:
            raise RuntimeError(f"Unable to fit Platt calibrator: {last_error}")

        self.model = lr
        return self

    def transform(self, proba_up: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Calibrator not fitted")
        x = _logit(np.asarray(proba_up)).reshape(-1, 1)
        return self.model.predict_proba(x)[:, 1]


class IsotonicCalibrator(BinaryCalibrator):
    def __init__(self):
        self.iso: Optional[IsotonicRegression] = None

    def fit(self, proba_up: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibrator":
        p = np.asarray(proba_up).astype(float)
        y = np.asarray(y_true).astype(int)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p, y)
        self.iso = iso
        return self

    def transform(self, proba_up: np.ndarray) -> np.ndarray:
        if self.iso is None:
            raise RuntimeError("Calibrator not fitted")
        p = np.asarray(proba_up).astype(float)
        return np.asarray(self.iso.transform(p)).astype(float)


def make_calibrator(method: str) -> BinaryCalibrator:
    method = (method or "platt").lower()
    if method in ("platt", "sigmoid"):
        return PlattCalibrator()
    if method in ("isotonic",):
        return IsotonicCalibrator()
    raise ValueError(f"Unknown calibration method: {method}")
