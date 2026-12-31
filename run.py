import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from data import demo_prices, rank_scores, read_prices
from sae import fit_sae


def folds(n_days: int) -> list[tuple[int, int]]:
    """Use the last five of eight equal windows for testing."""
    width = n_days // 8
    if width < 3:
        raise ValueError("At least 24 days are needed for five test windows.")
    start = n_days - 5 * width
    return [(i, i + width) for i in range(start, n_days, width)]


def contrarian_returns(signal: np.ndarray, scores: np.ndarray) -> np.ndarray:
    size = scores.shape[1] // 5
    if not size or signal.shape != scores.shape:
        raise ValueError("Expected matching panels with at least five assets.")
    daily = np.zeros(len(scores) - 1)
    for day, ranking in enumerate(signal[:-1]):
        eligible = np.flatnonzero(np.isfinite(scores[day]) & np.isfinite(ranking))
        if len(eligible) < 2 * size:
            continue
        order = eligible[np.argsort(ranking[eligible], kind="stable")]
        realised = np.nan_to_num(scores[day + 1])
        daily[day] = realised[order[:size]].mean() - realised[order[-size:]].mean()
    return daily


def performance(signal: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    daily = contrarian_returns(signal, scores)
    volatility = daily.std(ddof=1) * np.sqrt(365)
    sharpe = daily.mean() * 365 / volatility if volatility else np.nan
    return volatility, sharpe


def compare(
    history: np.ndarray, test: np.ndarray, n_factors: int, seeds: range, epochs: int
) -> dict[str, float]:
    pca = PCA(n_components=n_factors, svd_solver="full").fit(np.nan_to_num(history))
    inputs = np.nan_to_num(test).astype(np.float32, copy=False)
    pca_signal = pca.inverse_transform(pca.transform(inputs))
    pca_vol, pca_sharpe = performance(pca_signal, test)
    naive_vol, naive_sharpe = performance(test, test)

    results = []
    for seed in seeds:
        model = fit_sae(history, n_factors, seed, epochs)
        with torch.no_grad():
            signal, _ = model(torch.from_numpy(inputs))
        results.append(performance(signal.numpy(), test))
    sae_vol, sae_sharpe = np.mean(results, axis=0)
    return {
        "SAE vol": sae_vol,
        "PCA vol": pca_vol,
        "Naive vol": naive_vol,
        "Reduction (%)": 100 * (1 - sae_vol / pca_vol) if pca_vol else np.nan,
        "SAE SR": sae_sharpe,
        "PCA SR": pca_sharpe,
        "Naive SR": naive_sharpe,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare rank-based contrarian portfolios.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Generate synthetic daily prices.")
    source.add_argument(
        "--prices", type=Path, help="CSV of daily closing prices indexed by date."
    )
    parser.add_argument(
        "--factors", type=int, help="Latent dimension (128 for prices, 16 for demo)."
    )
    parser.add_argument(
        "--epochs", type=int, help="Training limit per fit (100 for prices, 10 for demo)."
    )
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 10 if args.demo else 100
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.factors is None:
        args.factors = 16 if args.demo else 128
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(1)

    try:
        prices = demo_prices() if args.demo else read_prices(args.prices)
        scores = rank_scores(prices)
        windows = folds(len(scores))
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    k = args.factors
    limit = min(windows[0][0], scores.shape[1])
    if not 1 <= k <= limit:
        raise SystemExit(f"Choose --factors between 1 and {limit} for this panel.")
    seeds = range(42, 43) if args.demo else range(42, 47)
    logging.info(
        "%s | %d days, %d assets, K=%d, max epochs=%d, seeds=%s",
        "Synthetic demo" if args.demo else args.prices,
        *scores.shape,
        k,
        args.epochs,
        ",".join(map(str, seeds)),
    )
    rows = [
        compare(scores[:start], scores[start:end], k, seeds, args.epochs)
        for start, end in windows
    ]
    table = pd.DataFrame(rows, index=range(1, len(windows) + 1))
    table.index.name = "Fold"
    table.loc["Mean"] = table.mean()
    logging.info("\n%s", table.round(3).to_string())


if __name__ == "__main__":
    main()
