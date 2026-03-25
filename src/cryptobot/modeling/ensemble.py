from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cryptobot.utils import filter_kwargs_by_signature


def average_proba(probas: List[np.ndarray]) -> np.ndarray:
    if not probas:
        raise ValueError("No probas to average")
    arr = np.stack(probas, axis=0)
    return arr.mean(axis=0)


def normalize_weights(raw: Dict[str, float]) -> Dict[str, float]:
    cleaned = {k: float(max(0.0, v)) for k, v in raw.items() if np.isfinite(v)}
    s = float(sum(cleaned.values()))
    if s <= 0:
        n = max(1, len(cleaned))
        return {k: 1.0 / n for k in cleaned.keys()}
    return {k: float(v / s) for k, v in cleaned.items()}


def weights_from_metric_losses(model_to_logloss: Dict[str, float]) -> Dict[str, float]:
    raw = {}
    for name, ll in model_to_logloss.items():
        if np.isfinite(ll):
            raw[name] = float(np.exp(-float(ll)))
    return normalize_weights(raw)


def weights_from_holdout_logloss(model_to_logloss: Dict[str, float]) -> Dict[str, float]:
    return weights_from_metric_losses(model_to_logloss)


def fit_stacking_meta(oof_df: pd.DataFrame, member_names: List[str], random_state: int = 42):
    need_cols = ["y"] + member_names
    x = oof_df[need_cols].dropna().copy()
    if x.empty:
        return None
    y = x["y"].astype(int).to_numpy()
    xm = x[member_names].to_numpy(dtype=float)

    params = filter_kwargs_by_signature(
        LogisticRegression,
        {"C": 1.0, "max_iter": 2000, "solver": "lbfgs"},
    )
    meta = LogisticRegression(**params)
    meta.fit(xm, y)
    return meta


@dataclass
class EnsemblePredictor:
    members: List[Dict[str, Any]]
    strategy: str = "weighted_average"
    weights: Optional[Dict[str, float]] = None
    meta_model: Any = None
    member_order: Optional[List[str]] = None
    feature_columns: Optional[List[str]] = None

    def _member_matrix(self, X) -> Tuple[np.ndarray, List[str]]:
        cols: List[np.ndarray] = []
        names: List[str] = []
        for mem in self.members:
            name = str(mem["name"])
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
            if calibrator is not None:
                p = calibrator.transform(p)
            cols.append(np.asarray(p, dtype=float))
            names.append(name)
        if not cols:
            raise ValueError("No ensemble members available")
        mat = np.column_stack(cols)
        return mat, names

    def predict_member_map(self, X) -> Dict[str, np.ndarray]:
        mat, names = self._member_matrix(X)
        return {names[i]: mat[:, i] for i in range(len(names))}

    def predict_up(self, X) -> np.ndarray:
        mat, names = self._member_matrix(X)
        strat = (self.strategy or "weighted_average").lower()
        if strat == "stacking" and self.meta_model is not None:
            order = self.member_order or names
            idx = [names.index(n) for n in order if n in names]
            if idx:
                return self.meta_model.predict_proba(mat[:, idx])[:, 1]
        if strat == "weighted_average":
            ww = self.weights or {}
            if ww:
                w = np.asarray([float(ww.get(n, 0.0)) for n in names], dtype=float)
                s = float(w.sum())
                if s > 0:
                    w = w / s
                    return np.clip(np.average(mat, axis=1, weights=w), 1e-6, 1 - 1e-6)
        return np.clip(np.mean(mat, axis=1), 1e-6, 1 - 1e-6)

    def predict_proba(self, X) -> np.ndarray:
        p_up = self.predict_up(X)
        return np.column_stack([1.0 - p_up, p_up])
