from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CostModel:
    emolumentos: float = 0.0003
    slippage: float = 0.0005
    corretagem_fixa: float = 0.0
    ir_aliquota: float = 0.15
    isencao_20k: bool = False
    capital_inicial: float = 100_000.0

    @property
    def custo_proporcional(self) -> float:
        return self.emolumentos + self.slippage


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    position: pd.Series
    trades: pd.DataFrame
    taxes: pd.Series
    costs_paid: float
    cash_returns: pd.Series = field(repr=False)


def _cash_series(index: pd.DatetimeIndex, cash: float | pd.Series | None) -> pd.Series:
    if cash is None:
        return pd.Series(0.0, index=index)
    if isinstance(cash, (int, float)):
        return pd.Series((1 + cash) ** (1 / 252) - 1, index=index)
    return cash.reindex(index).ffill().fillna(0.0)


def quick_returns(close: pd.Series, signal: pd.Series, cost: float = 0.0008,
                  cash: float | pd.Series | None = None) -> pd.Series:
    r = close.pct_change().fillna(0.0)
    pos = signal.shift(1).fillna(0.0)
    c = _cash_series(close.index, cash)
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos * r + (1 - pos) * c - turnover * cost


def simulate(close: pd.Series, signal: pd.Series, costs: CostModel | None = None,
             cash: float | pd.Series | None = None, apply_tax: bool = True) -> BacktestResult:
    costs = costs or CostModel()
    close = close.dropna()
    signal = signal.reindex(close.index).fillna(0.0).clip(0, 1)
    # Sinal do fechamento de t vira posição durante t+1: sem olhar o futuro.
    pos = signal.shift(1).fillna(0.0).to_numpy()
    r = close.pct_change().fillna(0.0).to_numpy()
    c = _cash_series(close.index, cash).to_numpy()
    idx = close.index
    month_end = np.r_[idx.month[1:] != idx.month[:-1], True]

    equity = costs.capital_inicial
    eq = np.empty(len(idx))
    tax_paid = np.zeros(len(idx))
    trades = []
    prev = 0.0
    basis = entry_date = None
    month_pnl = month_sales = carry_loss = total_costs = 0.0

    for i in range(len(idx)):
        p = pos[i]
        if p != prev:
            fee = equity * costs.custo_proporcional * abs(p - prev) + costs.corretagem_fixa
            equity -= fee
            total_costs += fee
            if p > prev:
                basis, entry_date = equity, idx[i - 1] if i > 0 else idx[i]
            else:
                pnl = equity - basis
                month_pnl += pnl
                month_sales += equity
                trades.append({"entrada": entry_date, "saida": idx[i - 1], "retorno": equity / basis - 1,
                               "pnl": pnl, "dias": (idx[i - 1] - entry_date).days})
                basis = None
        equity *= 1 + p * r[i] + (1 - p) * c[i]
        prev = p

        if apply_tax and month_end[i]:
            if costs.isencao_20k and month_sales <= 20_000:
                carry_loss += max(-month_pnl, 0.0)
            else:
                net = month_pnl - carry_loss
                if net > 0:
                    tax = net * costs.ir_aliquota
                    equity -= tax
                    tax_paid[i] = tax
                    carry_loss = 0.0
                else:
                    carry_loss = -net
            month_pnl = month_sales = 0.0
        eq[i] = equity

    if basis is not None:
        trades.append({"entrada": entry_date, "saida": pd.NaT, "retorno": equity / basis - 1,
                       "pnl": equity - basis, "dias": (idx[-1] - entry_date).days})

    equity_s = pd.Series(eq, index=idx, name="equity")
    rets = equity_s.pct_change().fillna(equity_s.iloc[0] / costs.capital_inicial - 1)
    return BacktestResult(
        equity=equity_s,
        returns=rets,
        position=pd.Series(pos, index=idx),
        trades=pd.DataFrame(trades, columns=["entrada", "saida", "retorno", "pnl", "dias"]),
        taxes=pd.Series(tax_paid, index=idx),
        costs_paid=total_costs,
        cash_returns=pd.Series(c, index=idx),
    )
