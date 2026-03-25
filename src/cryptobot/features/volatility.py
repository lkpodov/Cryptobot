from __future__ import annotations

import numpy as np
import pandas as pd


def realized_vol(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window).std(ddof=0)


def parkinson_vol(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    hl = (high / (low + 1e-12)).apply(np.log)
    rs = (hl ** 2).rolling(window).mean()
    return np.sqrt(rs / (4 * np.log(2) + 1e-12))


def garman_klass_vol(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    log_hl = np.log((high + 1e-12) / (low + 1e-12))
    log_co = np.log((close + 1e-12) / (open_ + 1e-12))
    sigma2 = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)
    rs = sigma2.rolling(window).mean()
    rs = rs.clip(lower=0.0)
    return np.sqrt(rs)
