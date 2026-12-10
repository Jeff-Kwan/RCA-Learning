"""Behavior signatures share immutable computations only within aligned rows."""

import unittest
from unittest.mock import patch

import numpy as np

from rca import native
from rca.context import LocalRequirement, Site
from rca.incremental import Partition
from rca.native import compile_native, warmup
from rca.representation import replace, term


class SemanticSignatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def setUp(self):
        self.x = np.asarray([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.int32)
        self.left = term("at", 0)
        self.right = term("at", 1)

    def test_identical_marginals_are_not_aligned_exact_behavior(self):
        data = Partition(self.x)
        left, right = data.signature(self.left), data.signature(self.right)
        self.assertTrue(left.same_observations(right))
        np.testing.assert_array_equal(np.sort(left.values), np.sort(right.values))
        self.assertFalse(left.observationally_equal(right))
        self.assertNotEqual(left.fingerprint(), right.fingerprint())
        equivalent = data.signature(term("add", self.left, term("const", 0)))
        self.assertNotEqual(left.node, equivalent.node)
        self.assertTrue(left.observationally_equal(equivalent))
        self.assertEqual(left.fingerprint(), equivalent.fingerprint())

    def test_rotation_routing_and_explicit_order(self):
        data = Partition(self.x)
        route = data.signature(self.left, np.array([False, True, True, False]))
        same = data.signature(self.left, [1, 2])
        reversed_route = data.signature(self.left, [2, 1])
        rotation = Partition(self.x[[1, 2, 3, 0]]).signature(self.left, [1, 2])
        self.assertIs(route.values, same.values)
        np.testing.assert_array_equal(route.values, [1, 0])
        with self.assertRaises(ValueError):
            route.aligned(reversed_route)
        with self.assertRaises(ValueError):
            route.aligned(rotation)
        self.assertFalse(route.same_observations(data.signature(self.left)))

    def test_routed_raw_behavior_survives_root_change_but_residual_refreshes(self):
        guard = term("threshold", self.left, .5)
        branch = term("real", self.right)
        root = term("choose", guard, branch, term("scalar", 8.))
        changed = replace(root, (1,), term("affine", self.right, 1., 3.))
        data = Partition(self.x)
        y = np.ones(len(self.x))
        first = LocalRequirement(Site((1,), branch), root, self.x, y, data.value(root), "mse", data)
        second = LocalRequirement(Site((1,), changed.args[1]), changed, self.x, y, data.value(changed), "mse", data)
        a, b = first.signature(self.right), second.signature(self.right)
        self.assertIs(a.values, b.values)
        np.testing.assert_array_equal(a.values, [1, 1])
        self.assertFalse(np.array_equal(first.scalar_target(residual=True), second.scalar_target(residual=True)))

    def test_signatures_reuse_subexpressions_inside_new_composition(self):
        data = Partition(self.x)
        learned = term("absdiff", self.left, self.right)
        baseline = data.signature(learned)
        computed_rows = data.stats["semantic_node_rows"]
        composed = term("add", learned, self.left)
        np.testing.assert_array_equal(data.signature(composed).values, baseline.values + self.x[:, 0])
        self.assertEqual(data.stats["semantic_node_rows"] - computed_rows, len(self.x))
        self.assertIs(data.signature(learned).values, baseline.values)

    def test_boolean_fingerprint_keeps_row_order(self):
        data = Partition(self.x)
        left = data.signature(term("threshold", self.left, .5))
        right = data.signature(term("threshold", self.right, .5))
        self.assertEqual(np.count_nonzero(left.values), np.count_nonzero(right.values))
        self.assertNotEqual(left.fingerprint(), right.fingerprint())
        self.assertFalse(left.observationally_equal(right))

    def test_reference_cost_cache_respects_exact_calibration(self):
        data = Partition(self.x)
        plan = compile_native(self.left)
        prior, before = data.reference(self.left, plan=plan)
        with patch("rca.native._costs", native._costs * 2):
            actual, cost = data.reference(self.left, plan=plan)
        np.testing.assert_array_equal(prior, actual)
        self.assertAlmostEqual(cost, before * 2)
        self.assertEqual(data.stats["native_profile_executions"], 2)

    def test_static_replay_keeps_floating_point_operation_order(self):
        huge = term("scalar", 1e16)
        root = term("combine", term("combine", huge, term("scalar", 1.)), term("scalar", -1e16))
        candidate = replace(root, (0, 1), term("scalar", 0.))
        data = Partition(self.x)
        data.reference(root, plan=compile_native(root))
        plan = compile_native(candidate)
        replay, _, us, fallback = data.measure(root, (0, 1), term("scalar", 0.), candidate,
                                                plan=plan, report_reference=True)
        actual, cost = plan.run(self.x, profile=True)
        self.assertFalse(fallback)
        np.testing.assert_array_equal(replay, actual)
        self.assertAlmostEqual(us, cost, places=12)
        np.testing.assert_array_equal(replay, 0.)

    def test_dynamic_fallback_and_native_anchor_reuse_are_distinct(self):
        root = term("real", self.left)
        guard = term("threshold", self.left, .5)
        candidate = term("choose", guard, term("scalar", 2.), root)
        partition = Partition(self.x)
        first_plan, second_plan = map(compile_native, (root, candidate))
        partition.reference(root, plan=first_plan)
        result, _, cost, native = partition.measure(root, (), candidate, candidate,
                                                    plan=second_plan, report_reference=True)
        self.assertTrue(native)
        with patch("rca.native.NativeProgram.run", side_effect=AssertionError("recomputed cached program")):
            repeated, repeated_cost = partition.reference(candidate, plan=second_plan)
            self.assertIs(partition.reference(root, plan=first_plan)[0], partition.signature(root).values)
        self.assertIs(repeated, result)
        self.assertEqual(cost, repeated_cost)
        self.assertEqual(partition.stats["native_profile_cache_hits"], 2)


if __name__ == "__main__":
    unittest.main()
