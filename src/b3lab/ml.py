from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import feature_matrix

MODELS = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=50,
                                                    n_jobs=-1, random_state=0),
}


def make_target(close: pd.Series, horizon: int = 5) -> pd.Series:
    fwd = close.shift(-horizon) / close - 1
    return (fwd > 0).astype(float).where(fwd.notna())


def walk_forward_ml(close: pd.Series, model: str = "logistic", horizon: int = 5, train_years: int = 3,
                    retrain_months: int = 6, threshold: float = 0.55) -> tuple[pd.Series, pd.DataFrame]:
    X = feature_matrix(close)
    y = make_target(close, horizon)
    data = X.join(y.rename("y")).dropna(subset=list(X.columns))
    proba = pd.Series(np.nan, index=close.index)
    rows = []
    start = data.index[0] + pd.DateOffset(years=train_years)
    while start < data.index[-1]:
        end = start + pd.DateOffset(months=retrain_months)
        # Purga: alvos dos últimos `horizon` dias de treino dependem de preços do período de teste.
        train = data[data.index < start].iloc[:-horizon].dropna(subset=["y"])
        test = data[(data.index >= start) & (data.index < end)]
        if len(test) and train["y"].nunique() == 2:
            m = MODELS[model]()
            m.fit(train[X.columns], train["y"])
            p = m.predict_proba(test[X.columns])[:, 1]
            proba.loc[test.index] = p
            yt = test["y"].dropna()
            auc = roc_auc_score(yt, p[: len(yt)]) if yt.nunique() == 2 else np.nan
            rows.append({"teste_inicio": test.index[0], "teste_fim": test.index[-1], "n_treino": len(train),
                         "auc_teste": auc, "base_rate_teste": yt.mean()})
        start = end
    signal = (proba > threshold).astype(float).where(proba.notna())
    return signal.dropna(), pd.DataFrame(rows)
