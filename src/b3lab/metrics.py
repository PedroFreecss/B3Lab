from __future__ import annotations

import numpy as np
import pandas as pd


def cagr(returns: pd.Series) -> float:
    growth = (1 + returns).prod()
    years = len(returns) / 252
    return growth ** (1 / years) - 1 if years > 0 and growth > 0 else np.nan


def sharpe(returns: pd.Series, rf: pd.Series | None = None) -> float:
    ex = returns - (rf.reindex(returns.index).fillna(0) if rf is not None else 0)
    sd = ex.std()
    return float(ex.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0


def max_drawdown(returns: pd.Series) -> float:
    eq = (1 + returns).cumprod()
    return float((eq / eq.cummax() - 1).min())


def summary(result, rf: pd.Series | None = None, name: str = "") -> dict:
    r = result.returns
    rf = result.cash_returns if rf is None else rf
    t = result.trades
    closed = t.dropna(subset=["saida"]) if len(t) else t
    return {
        "estrategia": name,
        "cagr": cagr(r),
        "vol_anual": float(r.std() * np.sqrt(252)),
        "sharpe": sharpe(r, rf),
        "max_drawdown": max_drawdown(r),
        "exposicao": float(result.position.mean()),
        "n_trades": int(len(t)),
        "acerto": float((closed["retorno"] > 0).mean()) if len(closed) else np.nan,
        "custos_R$": float(result.costs_paid),
        "ir_R$": float(result.taxes.sum()),
        "patrimonio_final_R$": float(result.equity.iloc[-1]),
    }


def summary_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).set_index("estrategia")
    return df.sort_values("sharpe", ascending=False)
