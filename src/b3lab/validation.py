from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics as mt
from .backtest import CostModel, _cash_series, quick_returns, simulate
from .data import synthetic_prices
from .strategies import STRATEGIES, StrategySpec


@dataclass
class WalkForwardResult:
    strategy: str
    oos_signal: pd.Series
    folds: pd.DataFrame
    in_sample_best: dict
    in_sample_sharpe: float


def make_folds(index: pd.DatetimeIndex, train_years: int = 3, test_months: int = 6):
    start = index[0] + pd.DateOffset(years=train_years)
    folds = []
    while start < index[-1]:
        end = start + pd.DateOffset(months=test_months)
        folds.append((index[0], start, end))
        start = end
    return folds


def best_params(spec: StrategySpec, close: pd.Series, train_mask: pd.Series,
                cost: float, cash) -> tuple[dict, float]:
    best, best_s = {}, -np.inf
    rf = _cash_series(close.index, cash)[train_mask]
    for p in spec.param_sets():
        r = quick_returns(close, spec.signal(close, **p), cost, cash)[train_mask]
        s = mt.sharpe(r, rf)
        if s > best_s:
            best, best_s = p, s
    return best, best_s


def walk_forward(close: pd.Series, strategy: str | StrategySpec, train_years: int = 3,
                 test_months: int = 6, costs: CostModel | None = None, cash=None) -> WalkForwardResult:
    spec = STRATEGIES[strategy] if isinstance(strategy, str) else strategy
    costs = costs or CostModel()
    close = close.dropna()
    oos = pd.Series(np.nan, index=close.index)
    rows = []
    for tr_start, te_start, te_end in make_folds(close.index, train_years, test_months):
        train = (close.index >= tr_start) & (close.index < te_start)
        test = (close.index >= te_start) & (close.index < te_end)
        if not test.any():
            continue
        params, s_in = best_params(spec, close, pd.Series(train, index=close.index), costs.custo_proporcional, cash)
        sig = spec.signal(close, **params)
        oos[test] = sig[test]
        r_oos = quick_returns(close, sig, costs.custo_proporcional, cash)[test]
        rows.append({"teste_inicio": close.index[test][0], "teste_fim": close.index[test][-1],
                     "params": params, "sharpe_treino": s_in, "sharpe_teste": mt.sharpe(r_oos, _cash_series(close.index, cash)[test])})
    full_best, full_s = best_params(spec, close, pd.Series(True, index=close.index),
                                    costs.custo_proporcional, cash)
    return WalkForwardResult(spec.name, oos.dropna(), pd.DataFrame(rows), full_best, full_s)


def compare_strategies(close: pd.Series, names: list[str] | None = None, costs: CostModel | None = None,
                       cash=None, train_years: int = 3, test_months: int = 6) -> tuple[pd.DataFrame, dict]:
    names = names or list(STRATEGIES)
    costs = costs or CostModel()
    rows, results = [], {}
    for n in names:
        wf = walk_forward(close, n, train_years, test_months, costs, cash)
        px = close.loc[wf.oos_signal.index[0]:]
        res = simulate(px, wf.oos_signal.reindex(px.index).fillna(0), costs, cash)
        row = mt.summary(res, name=n)
        row["sharpe_in_sample_otimizado"] = wf.in_sample_sharpe
        rows.append(row)
        results[n] = {"walk_forward": wf, "backtest": res}
    return mt.summary_table(rows), results


def snooping_experiment(n_series: int = 50, years: int = 12, strategy_names: list[str] | None = None,
                        seed: int = 42, cost: float = 0.0008) -> pd.DataFrame:
    names = strategy_names or [n for n in STRATEGIES if n != "buy_and_hold"]
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_series):
        close = synthetic_prices(252 * years, mu_annual=0.08, sigma_annual=0.28, seed=int(rng.integers(1e9)))
        half = len(close) // 2
        is_mask = pd.Series(np.arange(len(close)) < half, index=close.index)
        bh = quick_returns(close, STRATEGIES["buy_and_hold"].signal(close), cost)
        best_name, best_p, best_s = None, None, -np.inf
        for n in names:
            p, s = best_params(STRATEGIES[n], close, is_mask, cost, None)
            if s > best_s:
                best_name, best_p, best_s = n, p, s
        r = quick_returns(close, STRATEGIES[best_name].signal(close, **best_p), cost)
        rows.append({"serie": k, "melhor_estrategia": best_name, "params": best_p,
                     "sharpe_in_sample": best_s, "sharpe_out_of_sample": mt.sharpe(r[~is_mask]),
                     "bh_in_sample": mt.sharpe(bh[is_mask]), "bh_out_of_sample": mt.sharpe(bh[~is_mask])})
    return pd.DataFrame(rows)
