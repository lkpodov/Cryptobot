from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ContribResult:
    contrib: pd.Series  # feature -> contribution in model output space (log-odds for tree models, decision for logreg)
    base_value: float   # bias / intercept term


def _safe_feature_names(n: int, feature_names: Optional[List[str]] = None) -> List[str]:
    if feature_names and len(feature_names) == n:
        return list(feature_names)
    return [f"f{i}" for i in range(n)]


def compute_contribs_for_model(model_obj, X_row: np.ndarray, feature_names: Optional[List[str]] = None) -> ContribResult:
    """
    Compute per-feature contributions for a single row.

    Supports:
      - LogRegModel (pipeline: imputer -> scaler -> LogisticRegression)
      - XGBoostModel (XGBClassifier): uses pred_contribs (TreeSHAP) from the booster
      - LightGBMModel (LGBMClassifier): uses pred_contrib=True from the booster

    Returns contributions in the model's raw output space:
      - Logistic Regression: decision function (log-odds)
      - XGBoost/LightGBM: log-odds contributions for the positive class (TreeSHAP)
    """
    X_row = np.asarray(X_row, dtype=float).reshape(1, -1)
    n_features = X_row.shape[1]
    names = _safe_feature_names(n_features, feature_names)

    # Wrapper models from our codebase expose `.pipeline` / `.model`.
    # In inference we persist raw sklearn Pipeline / XGBClassifier / LGBMClassifier objects,
    # so support both wrapper and raw estimator forms.
    pipe = None
    if hasattr(model_obj, "pipeline"):
        pipe = model_obj.pipeline
    elif hasattr(model_obj, "named_steps"):
        pipe = model_obj

    if pipe is not None:
        steps = getattr(pipe, "named_steps", {})
        clf = steps.get("clf", None)
        if clf is None or not hasattr(clf, "coef_"):
            raise ValueError("Unsupported pipeline for contribution computation (missing LogisticRegression clf)")
        # transform through imputer/scaler if present
        Xt = X_row
        if "imputer" in steps:
            Xt = steps["imputer"].transform(Xt)
        if "scaler" in steps:
            Xt = steps["scaler"].transform(Xt)
        coefs = np.asarray(clf.coef_).reshape(-1)
        if coefs.shape[0] != n_features:
            raise ValueError("Coefficient length does not match n_features")
        contrib = Xt.reshape(-1) * coefs
        base = float(np.asarray(clf.intercept_).reshape(-1)[0]) if hasattr(clf, "intercept_") else 0.0
        return ContribResult(contrib=pd.Series(contrib, index=names), base_value=base)

    # XGBoost
    xgb_model = getattr(model_obj, "model", model_obj)
    if hasattr(xgb_model, "get_booster"):
        try:
            import xgboost as xgb  # type: ignore
        except Exception as e:
            raise ImportError("xgboost is required for XGBoost contributions") from e
        booster = xgb_model.get_booster()
        dm = xgb.DMatrix(X_row, feature_names=names)
        # shape (1, n_features+1) incl bias at end
        shap = booster.predict(dm, pred_contribs=True)
        shap = np.asarray(shap).reshape(1, -1)
        if shap.shape[1] != n_features + 1:
            raise ValueError("Unexpected pred_contribs shape from XGBoost booster")
        contrib = shap[0, :-1]
        base = float(shap[0, -1])
        return ContribResult(contrib=pd.Series(contrib, index=names), base_value=base)

    # LightGBM
    lgbm_model = getattr(model_obj, "model", model_obj)
    if hasattr(lgbm_model, "booster_"):
        booster = lgbm_model.booster_
        shap = booster.predict(X_row, pred_contrib=True)
        shap = np.asarray(shap).reshape(1, -1)
        if shap.shape[1] != n_features + 1:
            raise ValueError("Unexpected pred_contrib shape from LightGBM booster")
        contrib = shap[0, :-1]
        base = float(shap[0, -1])
        return ContribResult(contrib=pd.Series(contrib, index=names), base_value=base)

    raise ValueError(f"Unsupported model type for contributions: {type(model_obj)}")


def to_percent(contrib: pd.Series, base_value: float = 0.0, top_n: int = 25) -> pd.DataFrame:
    """
    Convert contributions to a percent-of-total-magnitude table.

    percent is computed from absolute contributions:
      percent_i = abs(contrib_i) / sum(abs(contrib)) * 100

    The sign column preserves direction (positive pushes UP, negative pushes DOWN).

    Returns a dataframe sorted by abs_contrib desc (top_n rows), with columns:
      feature, contrib, abs_contrib, percent, sign
    """
    s = contrib.copy()
    # include base/bias as a pseudo-feature
    s.loc["__bias__"] = float(base_value)

    abs_s = s.abs()
    denom = float(abs_s.sum()) if float(abs_s.sum()) != 0.0 else 1.0
    pct = abs_s / denom * 100.0

    df = pd.DataFrame(
        {
            "feature": s.index,
            "contrib": s.values.astype(float),
            "abs_contrib": abs_s.values.astype(float),
            "percent": pct.values.astype(float),
            "sign": np.sign(s.values.astype(float)),
        }
    )
    df = df.sort_values("abs_contrib", ascending=False)
    if top_n and top_n > 0:
        df = df.head(int(top_n))
    return df.reset_index(drop=True)


def group_key(feature: str) -> str:
    """
    Heuristic feature group mapping for reporting.
    """
    f = str(feature)
    if f.startswith("macro_"):
        return "macro_fred"
    if f.startswith("fng_"):
        return "sentiment_fng"
    if f.startswith("cmd_"):
        return "crypto_market_data"
    if f.startswith("cftc_"):
        return "cftc_cot"
    if f in ("fundingRate", "openInterest", "sumOpenInterest", "sumOpenInterestValue", "longShortRatio", "buySellRatio", "buyVol", "sellVol"):
        return "binance_derivatives"
    if f in ("hash-rate", "n-transactions", "n-unique-addresses") or f.startswith("on_"):
        return "onchain_blockchain_com"
    if f in ("rsi", "macd_line", "macd_signal", "macd_hist", "atr", "bb_width", "adx", "volume_z_20"):
        return "ta_indicators"
    if f in ("hour_sin", "hour_cos", "dow_sin", "dow_cos"):
        return "seasonality"
    if f.startswith("rv_") or f.startswith("parkinson_") or f.startswith("gk_") or f.endswith("_vol_flag") or f == "trend_flag":
        return "volatility_regime"
    if f.startswith("taker_") or f == "avg_trade_size" or f.startswith("num_trades_z"):
        return "microstructure"
    if f in ("open", "high", "low", "close", "volume", "quote_volume", "num_trades", "log_ret", "hl_range", "co_return", "clv") or f.startswith("log_ret_") or f.startswith("volume_"):
        return "ohlcv_basic"
    if f.endswith("_close") or f.startswith("corr_") or f.startswith("ETH") or f.startswith("BTC"):
        return "cross_asset"
    return "other"


def group_percent_table(df_percent: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate percent table by group_key.
    """
    df = df_percent.copy()
    df["group"] = df["feature"].map(group_key)
    g = df.groupby("group", as_index=False)["percent"].sum().sort_values("percent", ascending=False)
    return g.reset_index(drop=True)
