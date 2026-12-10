"""Localized edits must agree with independently executed programs."""

import unittest
from unittest.mock import patch

import numpy as np

from rca.approximate import measured_metrics
from rca.incremental import Partition
from rca.native import compile_native, warmup
from rca.representation import replace, term


class IncrementalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def setUp(self):
        self.x = np.arange(64, dtype=np.uint8).reshape(16, 2, 2)
        key = term("key", term("rect", 0, 0, 1, 2), (5., 9., 24., 48.))
        self.a = term("lookup", key, ((.1, .2), (-1., 2.), (0., 0.), (2., 1.), (.2, -.4)), (0., 0.))
        self.b = term("scores", (1.6, .4))
        self.c = term("scores", (-.8, 3.1))
        self.target = np.eye(2)[np.arange(len(self.x)) % 2]

    def compare_paths(self, root, path, replacement, dynamic=False):
        candidate = replace(root, path, replacement)
        cache = Partition(self.x, capacity=512)
        cache.reset(root)
        native = compile_native(candidate)
        expected, us = native.run(self.x, profile=True)
        np.testing.assert_allclose(cache.changed(root, path, replacement), expected, atol=1e-12)
        actual, size, estimated = cache.measure(root, path, replacement, candidate)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertEqual(native.size_bytes, size)
        self.assertAlmostEqual(us, estimated, places=10)
        self.assertEqual(cache.stats["full_fallbacks"], int(dynamic))
        prior, cost = compile_native(root).run(self.x, profile=True)
        baseline = measured_metrics(prior, self.target, "categorical", compile_native(root).size_bytes, cost)
        ref = measured_metrics(expected, self.target, "categorical", size, us)
        inc = measured_metrics(actual, self.target, "categorical", size, estimated)
        self.assertAlmostEqual(ref["objective"], inc["objective"], places=10)
        self.assertEqual(ref["objective"] + 1e-8 < baseline["objective"],
                         inc["objective"] + 1e-8 < baseline["objective"])
        self.assertLessEqual(cache.payload, cache.capacity)
        return cache

    def test_insertion_replacement_deletion_and_shared_occurrences(self):
        root = term("combine", self.a, term("combine", self.a, self.b))
        self.compare_paths(root, (), term("combine", root, self.c))
        self.compare_paths(root, (1, 0), self.c)
        self.compare_paths(root, (1,), self.a)

    def test_nested_branch_and_predicate(self):
        early = term("threshold", term("at", 0), 23.)
        late = term("threshold", term("at", 0), 39.)
        branch = term("choose", late, self.a, self.c)
        root = term("combine", self.a, term("choose", early, self.b, branch))
        self.compare_paths(root, (1, 2, 1), self.c, dynamic=True)
        cache = self.compare_paths(root, (1, 2, 0), early, dynamic=True)
        self.assertEqual(cache.stats["rerouted_rows"], 4)
        self.compare_paths(root, (1, 0), late, dynamic=True)

    def test_unsupported_enclosing_computation_falls_back(self):
        source = term("real", term("at", 0))
        other = term("real", term("at", 1))
        key = term("key", source, (7., 16.))
        root = term("lookup", key, (1., 3., 4.), 0.)
        cache = Partition(self.x)
        cache.reset(root)
        candidate = replace(root, (0, 0), other)
        self.assertIsNone(cache.changed(root, (0, 0), other))
        result, _, _ = cache.measure(root, (0, 0), other, candidate)
        np.testing.assert_array_equal(result, compile_native(candidate).run(self.x))
        self.assertEqual(cache.stats["full_fallbacks"], 1)

    def test_prepared_candidate_is_reused_across_blocks(self):
        gate = term("threshold", term("at", 0), 19.)
        root = term("choose", gate, self.b, self.c)
        candidate = replace(root, (1,), self.a)
        reference, prepared = (compile_native(node) for node in (root, candidate))
        for rows in (slice(0, 5), slice(5, 16)):
            with self.subTest(rows=rows):
                data = self.x[rows]
                cache = Partition(data)
                cache.reset(root, reference.run(data))
                with patch("rca.incremental.native.compile_native", side_effect=AssertionError("lowered again")):
                    actual, size, estimated = cache.measure(root, (1,), self.a, candidate, plan=prepared)
                expected, cost = prepared.run(data, profile=True)
                np.testing.assert_allclose(actual, expected)
                self.assertEqual(size, prepared.size_bytes)
                self.assertEqual(estimated, cost)
                self.assertEqual(cache.stats["reused_plans"], 1)


if __name__ == "__main__":
    unittest.main()
