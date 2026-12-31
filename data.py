from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri


def read_prices(path: Path) -> pd.DataFrame:
    prices = pd.read_csv(path, index_col="date")
    prices.index = pd.to_datetime(prices.index, format="%Y-%m-%d", errors="raise")
    if prices.index.hasnans or not prices.index.is_unique:
        raise ValueError("Each row needs a unique date.")
    prices = prices.sort_index().astype(float)
    if prices.empty or (prices <= 0).any().any() or np.isinf(prices).any().any():
        raise ValueError("Expected positive closing prices or empty cells.")
    return prices.asfreq("D")


def demo_prices() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    factors = rng.normal(size=(401, 4))
    loadings = rng.normal(0, 0.01, size=(4, 64))
    returns = factors @ loadings + rng.normal(0, 0.02, size=(401, 64))
    prices = pd.DataFrame(np.exp(returns.cumsum(axis=0)))
    prices.index = pd.date_range("2020-01-01", periods=len(prices))
    return prices


def rank_scores(
    prices: pd.DataFrame, min_history: int = 252, min_assets: int = 50
) -> np.ndarray:
    returns = np.log(prices / prices.shift())
    bounds = returns.quantile([0.01, 0.99], axis=1)
    winsorised = returns.clip(bounds.loc[0.01], bounds.loc[0.99], axis=0)
    ranks = winsorised.rank(axis=1, method="average", pct=True).clip(0.01, 0.99)
    scores = pd.DataFrame(ndtri(ranks.to_numpy()), index=prices.index, columns=prices.columns)
    scores = scores.dropna(axis=1, thresh=min_history).dropna(thresh=min_assets)
    if scores.empty:
        raise ValueError(
            f"Need {min_assets} assets with at least {min_history} valid returns each."
        )
    return scores.ffill(limit=3).to_numpy(dtype=np.float32)
