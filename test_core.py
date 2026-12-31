import unittest

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri

from data import rank_scores
from run import compare, contrarian_returns, folds
from sae import masked_mse


class CoreTests(unittest.TestCase):
    def test_average_ranks_clipping_and_three_day_fill(self) -> None:
        prices = pd.DataFrame([[1] * 5, [1, 2, 2, 3, 4]] + [[np.nan, 2, 2, 3, 4]] * 4)
        scores = rank_scores(prices, min_history=1, min_assets=4)
        np.testing.assert_allclose(scores[0], ndtri([0.2, 0.5, 0.5, 0.8, 0.99]))
        np.testing.assert_equal(scores[1:4, 0], scores[0, 0])
        self.assertTrue(np.isnan(scores[4, 0]))

    def test_loss_pools_observed_cells_only(self) -> None:
        prediction = torch.tensor([[1.0, 99.0], [2.0, 3.0]], requires_grad=True)
        mask = torch.tensor([[True, False], [True, True]])
        target = torch.tensor([[0.0, float("nan")], [0.0, 0.0]])
        loss = masked_mse(prediction, target, mask)
        self.assertAlmostEqual(loss.item(), 14 / 3, places=6)
        loss.backward()
        self.assertEqual(prediction.grad[0, 1].item(), 0.0)

    def test_confirmation_windows(self) -> None:
        self.assertEqual(
            folds(1988), [(748, 996), (996, 1244), (1244, 1492), (1492, 1740), (1740, 1988)]
        )
        with self.assertRaises(ValueError):
            folds(23)

    def test_missing_next_day_return_keeps_the_original_basket(self) -> None:
        signal = np.array([[-2, -1, 0, 1, 2], [0] * 5])
        scores = np.array([[1, 1, 1, 1, 1], [np.nan, 10, 0, 0, 3]])
        np.testing.assert_equal(contrarian_returns(signal, scores), [-3.0])

    def test_seeded_comparison_is_repeatable(self) -> None:
        scores = np.random.default_rng(7).normal(size=(80, 10)).astype(np.float32)
        scores[::4, 0] = np.nan
        first = compare(scores[:60], scores[60:], 3, range(42, 43), 2)
        second = compare(scores[:60], scores[60:], 3, range(42, 43), 2)
        self.assertEqual(first, second)
        self.assertTrue(np.isfinite(list(first.values())).all())


if __name__ == "__main__":
    unittest.main()
