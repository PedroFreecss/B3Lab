from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

DEFAULT_TICKERS = ["BOVA11", "PETR4", "VALE3", "ITUB4", "BBDC4", "WEGE3", "ABEV3", "BBAS3"]


def _yahoo_symbol(ticker: str) -> str:
    return ticker if ticker.endswith(".SA") else f"{ticker}.SA"


def load_prices(tickers: list[str] | str, start: str = "2010-01-01", end: str | None = None,
                use_cache: bool = True) -> pd.DataFrame:
    if isinstance(tickers, str):
        tickers = [tickers]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    series = {}
    for t in tickers:
        path = RAW_DIR / f"{t}.csv"
        if use_cache and path.exists():
            s = load_csv(path)
        else:
            try:
                import yfinance as yf
            except ImportError as e:
                raise ImportError("Instale com: pip install yfinance") from e
            df = yf.download(_yahoo_symbol(t), start=start, end=end, auto_adjust=True, progress=False)
            if df.empty:
                raise ValueError(f"Sem dados para {t}")
            close = df["Close"]
            s = (close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close).rename("close")
            s.index = pd.to_datetime(s.index).tz_localize(None)
            s.to_frame().to_csv(path)
        series[t] = s
    out = pd.DataFrame(series).sort_index()
    out = out.loc[start:end] if end else out.loc[start:]
    return out.dropna(how="all")


def load_csv(path: str | Path) -> pd.Series:
    df = pd.read_csv(path)
    date_col = next(c for c in df.columns if c.lower() in {"date", "data", "datetime"})
    close_col = next(c for c in df.columns if c.lower() in {"close", "fechamento", "adj close", "adj_close"})
    s = pd.Series(df[close_col].values, index=pd.to_datetime(df[date_col]), name="close")
    return s.sort_index().dropna()


def load_cdi(start: str = "2010-01-01", end: str | None = None) -> pd.Series:
    path = RAW_DIR / "CDI.csv"
    if path.exists():
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        parts = []
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end) if end else pd.Timestamp.today()
        # A API do SGS limita consultas diárias a 10 anos por chamada.
        cur = start_ts
        while cur <= end_ts:
            stop = min(cur + pd.DateOffset(years=10) - pd.Timedelta(days=1), end_ts)
            url = ("https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados?formato=json"
                   f"&dataInicial={cur:%d/%m/%Y}&dataFinal={stop:%d/%m/%Y}")
            with urllib.request.urlopen(url, timeout=30) as r:
                parts.extend(json.load(r))
            cur = stop + pd.Timedelta(days=1)
        df = pd.DataFrame(parts)
        s = pd.Series(df["valor"].astype(float).values / 100,
                      index=pd.to_datetime(df["data"], dayfirst=True), name="cdi")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        s.to_frame().to_csv(path)
    s = s.sort_index()
    return s.loc[start:end] if end else s.loc[start:]


def synthetic_prices(n_days: int = 252 * 12, mu_annual: float = 0.08, sigma_annual: float = 0.28,
                     seed: int | None = 0, start: str = "2012-01-02") -> pd.Series:
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    rets = rng.normal((mu_annual - 0.5 * sigma_annual**2) * dt, sigma_annual * np.sqrt(dt), n_days)
    idx = pd.bdate_range(start, periods=n_days)
    return pd.Series(100 * np.exp(np.cumsum(rets)), index=idx, name="close")
