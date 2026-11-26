from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import features as ft


def buy_and_hold(close: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=close.index)


def sma_cross(close: pd.Series, fast: int = 20, slow: int = 100) -> pd.Series:
    sig = (ft.sma(close, fast) > ft.sma(close, slow)).astype(float)
    return sig.where(ft.sma(close, slow).notna(), 0.0)


def trend_filter(close: pd.Series, window: int = 200) -> pd.Series:
    m = ft.sma(close, window)
    return (close > m).astype(float).where(m.notna(), 0.0)


def ts_momentum(close: pd.Series, lookback: int = 126, skip: int = 0) -> pd.Series:
    m = ft.momentum(close, lookback, skip)
    return (m > 0).astype(float).where(m.notna(), 0.0)


def rsi_reversion(close: pd.Series, window: int = 2, entry: float = 10, exit: float = 70) -> pd.Series:
    r = ft.rsi(close, window).to_numpy()
    out = np.zeros(len(r))
    pos = 0.0
    for i, v in enumerate(r):
        if np.isnan(v):
            pos = 0.0
        elif pos == 0 and v < entry:
            pos = 1.0
        elif pos == 1 and v > exit:
            pos = 0.0
        out[i] = pos
    return pd.Series(out, index=close.index)


def donchian_breakout(close: pd.Series, entry_window: int = 55, exit_window: int = 20) -> pd.Series:
    hi = close.rolling(entry_window).max().shift(1)
    lo = close.rolling(exit_window).min().shift(1)
    c, h, l = close.to_numpy(), hi.to_numpy(), lo.to_numpy()
    out = np.zeros(len(c))
    pos = 0.0
    for i in range(len(c)):
        if np.isnan(h[i]) or np.isnan(l[i]):
            pos = 0.0
        elif pos == 0 and c[i] > h[i]:
            pos = 1.0
        elif pos == 1 and c[i] < l[i]:
            pos = 0.0
        out[i] = pos
    return pd.Series(out, index=close.index)


@dataclass
class StrategySpec:
    name: str
    func: Callable[..., pd.Series]
    grid: dict[str, list] = field(default_factory=dict)
    description: str = ""

    def param_sets(self) -> list[dict]:
        if not self.grid:
            return [{}]
        keys = list(self.grid)
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*self.grid.values())]
        return [p for p in combos if self._valid(p)]

    @staticmethod
    def _valid(p: dict) -> bool:
        if "fast" in p and "slow" in p and p["fast"] >= p["slow"]:
            return False
        if "entry" in p and "exit" in p and p["entry"] >= p["exit"]:
            return False
        return True

    def signal(self, close: pd.Series, **params) -> pd.Series:
        return self.func(close, **params)


STRATEGIES: dict[str, StrategySpec] = {
    "buy_and_hold": StrategySpec("buy_and_hold", buy_and_hold, {}, "Compra no primeiro dia e segura."),
    "sma_cross": StrategySpec("sma_cross", sma_cross,
                              {"fast": [5, 10, 20, 50], "slow": [50, 100, 150, 200]},
                              "Cruzamento de médias móveis."),
    "trend_filter": StrategySpec("trend_filter", trend_filter, {"window": [50, 100, 150, 200, 250]},
                                 "Comprado acima da média móvel longa."),
    "ts_momentum": StrategySpec("ts_momentum", ts_momentum,
                                {"lookback": [21, 63, 126, 252], "skip": [0, 21]},
                                "Momentum de série temporal: comprado se o retorno passado é positivo."),
    "rsi_reversion": StrategySpec("rsi_reversion", rsi_reversion,
                                  {"window": [2, 3, 5], "entry": [5, 10, 20, 30], "exit": [50, 70, 80]},
                                  "Reversão à média com RSI curto."),
    "donchian": StrategySpec("donchian", donchian_breakout,
                             {"entry_window": [20, 55, 100], "exit_window": [10, 20, 50]},
                             "Rompimento de canal de Donchian."),
}
