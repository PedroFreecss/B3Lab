from __future__ import annotations

import numpy as np
import pandas as pd


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(gain.notna())


def realized_vol(close: pd.Series, window: int = 21) -> pd.Series:
    return np.log(close).diff().rolling(window).std() * np.sqrt(252)


def momentum(close: pd.Series, lookback: int, skip: int = 0) -> pd.Series:
    return close.shift(skip) / close.shift(lookback) - 1


def feature_matrix(close: pd.Series) -> pd.DataFrame:
    logret = np.log(close).diff()
    f = pd.DataFrame(index=close.index)
    for lag in (1, 2, 3, 5, 10):
        f[f"ret_lag{lag}"] = logret.shift(lag - 1)
    for w in (5, 21, 63, 126):
        f[f"mom_{w}"] = momentum(close, w)
    for w in (10, 50, 200):
        f[f"dist_sma{w}"] = close / sma(close, w) - 1
    f["rsi_14"] = rsi(close, 14) / 100
    f["rsi_2"] = rsi(close, 2) / 100
    f["vol_21"] = realized_vol(close, 21)
    f["vol_ratio"] = realized_vol(close, 10) / realized_vol(close, 63)
    roll_max = close.rolling(252, min_periods=63).max()
    f["drawdown_252"] = close / roll_max - 1
    return f
