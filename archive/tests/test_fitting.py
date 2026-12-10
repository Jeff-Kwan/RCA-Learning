"""Controlled noisy checks for RCA's fitting rules."""

import unittest

import numpy as np

from rca.fitting import (boolean_target, categorical_loss, correction, fit_bins, frequency,
                         numeric, softmax, split_threshold, thresholds, weighted_boolean)


class ApproximateFittingTests(unittest.TestCase):
    def test_weighted_noisy_threshold_beats_all_valid_partitions(self):
        values = np.repeat(np.arange(5), 2)
        prefer = np.array([1, 1, 1, 0, 1, 1, 0, 1, 0, 0], dtype=bool)
        weight = np.array([1., 1., 1., 1., 1., 6., 4., 1., 1., 1.])
        loss0, loss1 = .4 + weight * prefer, .4 + weight * ~prefer
        threshold = thresholds(values, loss0, loss1)
        prediction = values <= threshold
        target, importance = boolean_target(loss0, loss1)
        np.testing.assert_array_equal(prefer, target)
        np.testing.assert_allclose(weight, importance)
        best = min(weighted_boolean(values <= bound, loss0, loss1) for bound in range(-1, 5))
        self.assertAlmostEqual(weighted_boolean(prediction, loss0, loss1), best)
        self.assertTrue(np.any(prediction != prefer))

    def test_numeric_lookup_has_mse_mae_and_unseen_fallback(self):
        y = np.array([0., 1., 11., 20., 21., 22.])
        keys = np.array([0, 0, 0, 1, 1, 7])
        means, default_mean = numeric(y, keys, 3, "mse")
        medians, default_median = numeric(y, keys, 3, "mae")
        np.testing.assert_array_equal(means, [4., 20.5, default_mean])
        np.testing.assert_array_equal(medians, [1., 20.5, default_median])
        self.assertAlmostEqual(default_mean, 12.5)
        self.assertEqual(default_median, 15.5)
        edges, codes = fit_bins(np.r_[np.zeros(100), 5, 6], 4)
        self.assertEqual(len(edges), 1)
        np.testing.assert_array_equal(codes, np.r_[np.zeros(100), 1, 1])

    def test_frequencies_accumulate_soft_mass_and_fallback(self):
        q = np.array([[.8, .2], [.6, .4], [.2, .8]])
        rows, fallback = frequency(q, np.array([0, 0, 1]), 3)
        np.testing.assert_allclose(np.exp(rows[0]), [1.9 / 3, 1.1 / 3])
        np.testing.assert_allclose(np.exp(rows[1]), [.7 / 2, 1.3 / 2])
        np.testing.assert_allclose(np.exp(fallback), [2.1 / 4, 1.9 / 4])
        np.testing.assert_array_equal(rows[2], fallback)

    def test_newton_correction_uses_current_scores_and_lowers_ce(self):
        q = np.tile([.95, .05], (50, 1))
        scores = np.tile([0., 1.3], (50, 1))
        p = softmax(scores)
        keys = np.zeros(len(q), dtype=np.intp)
        rows = correction(q, p, keys, 2)
        expected = np.clip(np.sum(q - p, axis=0) / (np.sum(p * (1 - p), axis=0) + 1), -2, 2) / 2
        np.testing.assert_allclose(rows[0], expected - expected.mean())
        np.testing.assert_array_equal(rows[1], [0., 0.])
        self.assertLess(categorical_loss(q, scores + rows[keys]).mean(),
                        categorical_loss(q, scores).mean())

    def test_jointly_fitted_conditional_branches_use_noisy_targets(self):
        x = np.repeat(np.arange(6), 4)
        q = np.eye(2)[(x >= 3).astype(int)]
        q[[1, 11, 18]] = .1 + .8 * q[[1, 11, 18]][:, ::-1]
        cut = split_threshold(x, q, "categorical")
        self.assertEqual(cut, 2.5)
        keys = (x > cut).astype(int)
        rows, prior = frequency(q, keys)
        baseline = np.broadcast_to(prior, q.shape)
        self.assertLess(categorical_loss(q, rows[keys]).mean(),
                        categorical_loss(q, baseline).mean())
        values = np.where(x <= 2, -5., 10.) + np.linspace(-1, 1, len(x))
        self.assertEqual(split_threshold(x, values, "scalar"), 2.5)
        self.assertEqual(split_threshold(x, values, "scalar", "mae"), 2.5)
        self.assertIsNone(split_threshold(x, np.ones(len(x)), "scalar"))


if __name__ == "__main__":
    unittest.main()
