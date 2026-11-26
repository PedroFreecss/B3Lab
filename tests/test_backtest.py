import numpy as np
import pandas as pd
import pytest

from b3lab.backtest import CostModel, quick_returns, simulate
from b3lab.data import synthetic_prices
from b3lab.ml import walk_forward_ml
from b3lab.strategies import STRATEGIES
from b3lab.validation import walk_forward


@pytest.fixture
def close():
    return synthetic_prices(252 * 8, seed=1)


def test_buy_and_hold_sem_custos_replica_o_ativo(close):
    res = simulate(close, pd.Series(1.0, index=close.index), CostModel(emolumentos=0, slippage=0), apply_tax=False)
    assert res.equity.iloc[-1] / 100_000 == pytest.approx(close.iloc[-1] / close.iloc[0], rel=1e-9)


def test_fora_do_mercado_rende_o_caixa(close):
    res = simulate(close, pd.Series(0.0, index=close.index), cash=0.10, apply_tax=False)
    anos = (len(close) - 1) / 252
    assert res.equity.iloc[-1] / 100_000 == pytest.approx(1.10 ** anos, rel=1e-3)


def test_sinal_nao_olha_o_futuro(close):
    ret = close.pct_change().fillna(0)
    subiu_hoje = (ret > 0).astype(float)
    r = quick_returns(close, subiu_hoje, cost=0)
    r_trapaca = subiu_hoje * ret
    assert r.sum() < r_trapaca.sum() / 5


def test_ir_cobra_15_por_cento_do_lucro():
    idx = pd.bdate_range("2024-01-01", "2024-02-29")
    px = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    sig = pd.Series(1.0, index=idx)
    sig.iloc[-5:] = 0
    res = simulate(px, sig, CostModel(emolumentos=0, slippage=0))
    lucro = res.trades["pnl"].sum()
    assert res.taxes.sum() == pytest.approx(0.15 * lucro, rel=1e-9)


def test_prejuizo_compensa_lucro_futuro():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    jan, fev, mar = idx.month == 1, idx.month == 2, idx.month == 3
    px = pd.Series(100.0, index=idx)
    px[jan] = np.linspace(100, 90, jan.sum())
    px[fev] = 90.0
    px[mar] = np.linspace(90, 110, mar.sum())
    sig = pd.Series(0.0, index=idx)
    sig[jan] = 1.0
    sig[mar] = 1.0
    sig.iloc[-3:] = 0
    res = simulate(px, sig, CostModel(emolumentos=0, slippage=0))
    pnl = res.trades["pnl"]
    assert pnl.iloc[0] < 0
    assert res.taxes.sum() == pytest.approx(0.15 * (pnl.iloc[1] + pnl.iloc[0]), rel=1e-9)


def test_isencao_20k_zera_ir_para_capital_pequeno(close):
    sig = STRATEGIES["sma_cross"].signal(close, fast=10, slow=50)
    res = simulate(close, sig, CostModel(isencao_20k=True, capital_inicial=10_000))
    assert res.taxes.sum() == 0


def test_walk_forward_usa_so_janelas_de_teste(close):
    wf = walk_forward(close, "trend_filter")
    assert wf.oos_signal.index[0] >= close.index[0] + pd.DateOffset(years=3)
    assert set(wf.oos_signal.unique()) <= {0.0, 1.0}


def test_ml_em_passeio_aleatorio_fica_perto_do_acaso(close):
    _, folds = walk_forward_ml(close, "logistic")
    assert abs(folds["auc_teste"].mean() - 0.5) < 0.1
