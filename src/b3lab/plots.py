from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
NEUTRAL = "#6b6b6b"
TEXT = "#1f1f1f"
GRID = "#e6e6e6"

ENTITY_COLORS = {
    "sma_cross": SERIES[0], "trend_filter": SERIES[1], "ts_momentum": SERIES[2],
    "rsi_reversion": SERIES[3], "donchian": SERIES[4], "logistic": SERIES[5], "random_forest": SERIES[5],
}


def _style(ax, title: str, ylabel: str = ""):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(which="both", colors="#555555", labelsize=8, length=0)


def equity_curves(results: dict, title: str = "Patrimônio fora da amostra (R$, escala log)", cash=None, ax=None):
    ax = ax or plt.subplots(figsize=(11, 5.5))[1]
    for name, res in results.items():
        eq = res["backtest"].equity
        is_bh = name == "buy_and_hold"
        ax.plot(eq.index, eq, lw=1.6, color=NEUTRAL if is_bh else ENTITY_COLORS.get(name, SERIES[0]),
                ls="--" if is_bh else "-", label=name)
    if cash is not None:
        ref = next(iter(results.values()))["backtest"]
        cdi = ref.equity.iloc[0] * (1 + ref.cash_returns).cumprod()
        ax.plot(cdi.index, cdi, lw=1.5, color=NEUTRAL, ls=":", label="CDI")
    ax.set_yscale("log")
    fmt = mticker.FuncFormatter(lambda v, _: f"R$ {v/1000:,.0f} mil".replace(",", "."))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)
    _style(ax, title)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    return ax


def sharpe_gap(table: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(9, 4.5))[1]
    t = table.drop(index="buy_and_hold", errors="ignore")
    x = np.arange(len(t))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, t["sharpe_in_sample_otimizado"], w, color=SERIES[0], label="In-sample (otimizado no histórico todo)")
    ax.bar(x + w / 2 + 0.01, t["sharpe"], w, color=SERIES[1], label="Fora da amostra (walk-forward)")
    if "buy_and_hold" in table.index:
        ax.axhline(table.loc["buy_and_hold", "sharpe"], color=NEUTRAL, ls="--", lw=1.5)
        ax.annotate("buy-and-hold", (len(t) - 0.5, table.loc["buy_and_hold", "sharpe"]), xytext=(0, 4),
                    textcoords="offset points", ha="right", fontsize=8, color=TEXT)
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    ax.set_xticks(x, t.index)
    _style(ax, "Sharpe sobre o caixa: o que o histórico promete vs o que entrega", "Sharpe")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    return ax


def snooping_scatter(df: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(6.5, 6))[1]
    ax.scatter(df["sharpe_in_sample"], df["sharpe_out_of_sample"], s=40, color=SERIES[0],
               edgecolor="white", linewidth=1.5, label="Melhor estratégia de cada série")
    lim = [min(df.min(numeric_only=True).min(), -0.5), max(df["sharpe_in_sample"].max(), 1.0) + 0.1]
    ax.plot(lim, lim, color=NEUTRAL, ls="--", lw=1)
    ax.annotate("in = out", (lim[1], lim[1]), xytext=(-4, -12), textcoords="offset points", ha="right",
                fontsize=8, color=TEXT)
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    ax.set_xlabel("Sharpe in-sample (escolhido entre todas as combinações)", fontsize=9, color=TEXT)
    _style(ax, "Passeios aleatórios: o campeão do treino não se repete", "Sharpe fora da amostra")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return ax
