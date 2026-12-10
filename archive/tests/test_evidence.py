import unittest

import numpy as np

from rca.evidence import (AffineMoments, GroupedMoments, WorkingSample, controlled_compare, fit_looks,
                          paired_compare)
from rca.incremental import Partition
from rca.representation import term
from rca.requirements import affine_fit


class EvidenceTests(unittest.TestCase):
    def test_rotation_preserves_frozen_subset_and_separates_caches(self):
        sample = WorkingSample(128, np.random.default_rng(17), capacity=32, rotation=2)
        x = np.arange(128, dtype=np.uint8).reshape(-1, 1)
        original = sample.rows
        expression = term("at", 0)
        old_partition = Partition(x[original])
        before = old_partition.value(expression).copy()
        self.assertFalse(sample.advance())
        self.assertEqual(sample.generation, 0)
        self.assertTrue(sample.advance())
        self.assertEqual(sample.generation, 1)
        revised = sample.rows
        self.assertEqual(len(np.intersect1d(original, revised)), 24)
        np.testing.assert_array_equal(old_partition.value(expression), before)
        np.testing.assert_array_equal(Partition(x[revised]).value(expression), revised)
        self.assertFalse(original.flags.writeable)
        self.assertEqual(len(np.unique(sample.prefix(128))), 128)
        self.assertEqual(fit_looks(2000), (512, 2000))
        self.assertEqual(fit_looks(2000, full=True), (2000,))

    def test_paired_contiguous_increments_and_cost_accounting(self):
        values = np.tile([-1., 1.], 100)
        costs = np.r_[np.full(20, .01), np.full(180, -.03)]
        processed = []

        def block(rows):
            processed.extend(range(rows.start, rows.stop))
            return values[rows], float(np.mean(costs[rows]))

        result = paired_compare(block, len(values), looks=(20, 40), offset=.02)
        self.assertEqual(processed, list(range(200)))
        self.assertEqual(result.stages, 3)
        self.assertEqual(result.observations, 200)
        self.assertTrue(result.complete)
        self.assertEqual(result.decision, "favorable")
        self.assertAlmostEqual(result.mean, 0.02 + (.01 * 20 - .03 * 180) / 200)
        full = paired_compare(block, len(values), full=True, offset=.02)
        self.assertAlmostEqual(result.mean, full.mean)

    def test_sparse_or_equal_changes_need_the_complete_pool(self):
        values = np.zeros(1000)
        values[-2:] = -1.
        result = paired_compare(lambda rows: values[rows], len(values), looks=(32, 64), offset=.0005)
        self.assertTrue(result.complete)
        self.assertEqual(result.changed, 2)
        self.assertEqual(result.decision, "favorable")
        equal = paired_compare(lambda rows: values[rows] * 0, len(values), looks=(32, 64))
        self.assertTrue(equal.complete)
        self.assertEqual(equal.decision, "ambiguous")

    def test_budget_stops_before_acquiring_more_rows(self):
        processed = []

        def block(rows):
            processed.append(rows.stop)
            return np.resize([-1., 1.], rows.stop - rows.start)

        result = paired_compare(block, 2048, stop=lambda: len(processed) == 1)
        self.assertEqual(processed, [256])
        self.assertEqual(result.observations, 256)
        self.assertFalse(result.complete)
        self.assertEqual(result.decision, "ambiguous")

    def test_rejection_only_policy_finishes_promising_comparisons(self):
        values = np.tile([-.05, -.03], 500)
        full = paired_compare(lambda rows: values[rows], len(values), policy="full")
        conservative = paired_compare(lambda rows: values[rows], len(values), policy="reject")
        two_sided = paired_compare(lambda rows: values[rows], len(values), policy="two_sided")
        self.assertAlmostEqual(conservative.mean, full.mean)
        self.assertEqual(conservative.decision, "favorable")
        self.assertTrue(conservative.complete)
        self.assertFalse(two_sided.complete)

    def test_rejection_uses_developmental_ceiling_but_final_sign_uses_objective(self):
        values = np.tile([.02, .022], 500)
        def evaluate(rows):
            return values[rows]

        greedy = paired_compare(evaluate, len(values), policy="reject")
        eligible = paired_compare(evaluate, len(values), policy="reject", reject_threshold=.05)
        self.assertFalse(greedy.complete)
        self.assertTrue(eligible.complete)
        self.assertEqual(eligible.decision, "unfavorable")
        self.assertLess(eligible.mean, .05)

    def test_controlled_path_keeps_an_iid_margin_at_the_last_look(self):
        values = np.tile([1, -1], 256)
        values[-1] = 1
        iid = controlled_compare(lambda r: values[r], len(values), lower=-1., upper=1., looks=(128, 256))
        finite = controlled_compare(lambda r: values[r], len(values), lower=-1., upper=1., looks=(128, 256),
                                    finite=True)
        self.assertEqual(iid.decision, "ambiguous")
        self.assertGreater(iid.margin, 0.)
        self.assertEqual(finite.decision, "unfavorable")
        self.assertEqual(finite.margin, 0.)
        with self.assertRaises(ValueError):
            controlled_compare(lambda r: values[r] * 2, len(values), lower=-1., upper=1.)

    def test_weighted_moments_match_complete_numerical_completion(self):
        rng = np.random.default_rng(7)
        x = 150. + rng.normal(size=2000)
        y = .7 * x + rng.normal(size=len(x))
        weights = rng.integers(0, 4, size=len(x))
        accumulator = AffineMoments()
        accumulator.add(x[:512], y[:512], weights[:512])
        accumulator.add(x[512:900], y[512:900], weights[512:900])
        accumulator.add(x[900:], y[900:], weights[900:])
        self.assertEqual(accumulator.observations, np.count_nonzero(weights))
        np.testing.assert_allclose(accumulator.fit(), affine_fit(x, y, weights), rtol=1e-13, atol=1e-12)

    def test_grouped_statistics_reuse_old_rows(self):
        key = np.array([0, 1, 2, 0, -1, 1, 0])
        target = np.array([1., 2., 3., 4., 70., 5., 6.])
        groups = GroupedMoments(4)
        groups.add(key[:3], target[:3])
        groups.add(key[3:], target[3:])
        np.testing.assert_array_equal(groups.count, [3, 2, 1, 0])
        np.testing.assert_array_equal(groups.total, [11., 7., 3., 0.])
        np.testing.assert_array_equal(groups.squared, [53., 29., 9., 0.])
        np.testing.assert_allclose(groups.mean(-1.), [11 / 3., 3.5, 3., -1.])


if __name__ == "__main__":
    unittest.main()
