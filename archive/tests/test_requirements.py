"""Backward requirements preserve local losses under their declared semantics."""

import json
import unittest

import numpy as np

from rca import native
from rca.fitting import categorical_loss
from rca.representation import evaluate, from_data, term, to_data
from rca.requirements import (
    BooleanRequirement, DeferredRequirement, ExactRequirement, KeyRequirement,
    ScalarRequirement, affine_fit, lookup_requirement, pullback,
)


class RequirementTests(unittest.TestCase):
    def test_scalar_residual_and_wrapped_exact_inverse(self):
        target = np.asarray([-2., 4., 9.])
        known = np.asarray([1., -3., 2.])
        probe = np.asarray([2., 6., -2.])
        parent = ScalarRequirement(target)
        for op, operand, output in (("combine", 0, probe + known),
                                    ("sub", 0, probe - known),
                                    ("sub", 1, known - probe)):
            np.testing.assert_array_equal(pullback(op, parent, known, operand).loss(probe), parent.loss(output))

        maximum = np.iinfo(np.int32).max
        observed = np.array([maximum, -maximum], dtype=np.int32)
        offset = np.array([2, -3], dtype=np.int32)
        exact = pullback("add", ExactRequirement(np.add(observed, offset, dtype=np.int32)), offset)
        np.testing.assert_array_equal(exact.target, observed)
        self.assertTrue(exact.matches(observed))
        wrapped = pullback("mul", ScalarRequirement(np.array([-2.])), np.array([2]), kind="int")
        self.assertIsInstance(wrapped, DeferredRequirement)
        self.assertEqual(wrapped.loss(np.array([maximum]))[0], 0.)

    def test_multiplication_weights_and_joint_fit(self):
        x = np.arange(-8., 9.)
        known = np.array([-2., 0., 3., 1.] * 5)[:len(x)]
        target = known * (-.7 * x + 1.2)
        target[known == 0.] = 17.
        other_weights = np.linspace(.2, 1., len(x))
        parent = ScalarRequirement(target, other_weights)
        child = pullback("mul", parent, known)
        np.testing.assert_array_equal(child.weights, other_weights * known**2)
        a, b = child.fit_affine(x)
        np.testing.assert_allclose((a, b), (-.7, 1.2), atol=1e-14)
        self.assertEqual(np.count_nonzero(child.loss(x)[known == 0.]), 0)
        unaffected = parent.loss(x * known)[known != 0.]
        np.testing.assert_allclose(child.loss(x)[known != 0.], unaffected)
        swapped = pullback("mul", parent, known, operand=1)
        np.testing.assert_allclose(swapped.loss(x), child.loss(x))

    def test_joint_affine_constant_and_shifted_inputs(self):
        values = np.arange(32, dtype=float) + 1e12
        desired = 1.125 * (values - 1e12) + 5.
        a, b = affine_fit(values, desired, np.arange(32, dtype=float) + 1.)
        self.assertAlmostEqual(a, 1.125, places=13)
        np.testing.assert_allclose(values * a + b, desired, atol=.00025, rtol=0)
        np.testing.assert_allclose(affine_fit([1., 1., np.nan], [2., 5., np.nan], [1., 2., 0.]), (0., 4.))
        self.assertEqual(affine_fit([np.nan], [np.nan], [0.]), (0., 0.))

    def test_boolean_and_comparison_pullbacks(self):
        truth = np.array([True, False, True, True])
        known = np.array([True, False, False, True])
        exact = pullback("xor", ExactRequirement(truth), known)
        np.testing.assert_array_equal(np.logical_xor(exact.target, known), truth)
        parent = BooleanRequirement(np.array([3., 0., 2., 4.]), np.array([0., 2., 0., 1.]))
        agreement = pullback("both", parent, known)
        np.testing.assert_array_equal(agreement.loss(truth), parent.loss(np.logical_and(truth, known)))
        compare = pullback("lt", parent, np.array([0, 5, 2, 5]), operand=1)
        candidate = np.array([1, 2, 2, 6])
        np.testing.assert_array_equal(compare.loss(candidate), parent.loss(np.array([True, False, False, True])))
        cutoff = pullback("threshold", parent, np.array([0, 8, 1, 2]), operand=1)
        self.assertLess(cutoff.loss(cutoff.solve()).sum(), cutoff.loss(-1.).sum())

    def test_branch_preferences_restrict_fitting_rows(self):
        parent = ScalarRequirement(np.array([-1., 0., 2.]), np.array([1., 4., 2.]))
        yes, no = np.array([0., 3., 0.]), np.array([4., 0., 1.])
        guard = pullback("choose", parent, (yes, no))
        np.testing.assert_array_equal(guard.preference, np.array([True, False, False]))
        np.testing.assert_array_equal(guard.weights, np.abs(parent.loss(yes) - parent.loss(no)))
        branch = pullback("choose", parent, (guard.preference, no), operand=1)
        np.testing.assert_array_equal(branch.loss(yes), guard.loss(guard.preference))
        np.testing.assert_array_equal(branch.restricted().target, np.array([-1.]))
        np.testing.assert_array_equal(branch.restricted().weights, np.array([1.]))

    def test_lookup_small_and_deferred_requirements(self):
        q = np.eye(3)
        background = np.array([[.8, 0., 0.], [.2, -.1, .7], [.1, .1, -.2]])
        table = ((1., -1., 0.), (0., 2., -2.))
        fallback = (0., -.3, 1.)
        loss = lambda output: categorical_loss(q, output + background)
        exact = lookup_requirement(loss, table, fallback, len(q))
        self.assertIsInstance(exact, KeyRequirement)
        fallback_loss = lookup_requirement(loss, table, fallback, len(q), max_cells=2)
        self.assertIsInstance(fallback_loss, DeferredRequirement)
        codes = np.array([0, 1, 7], dtype=np.int32)
        manual = loss(np.array([table[0], table[1], fallback]))
        np.testing.assert_allclose(exact.loss(codes), manual)
        np.testing.assert_allclose(fallback_loss.loss(codes), manual)
        np.testing.assert_array_equal(exact.best_keys, np.array([0, 1, -1]))


class AffineExecutorTests(unittest.TestCase):
    def test_affine_native_round_trip_and_real_product(self):
        rows = np.array([[-8, 3], [0, 4], [7, -3]], dtype=np.int32)
        a = term("affine", term("at", 0), -1.5, .25)
        program = term("mul", a, term("at", 1))
        self.assertEqual(program.kind, "real")
        restored = from_data(json.loads(json.dumps(to_data(program))))
        self.assertEqual(restored, program)
        expected = (-1.5 * rows[:, 0] + .25) * rows[:, 1]
        plan = native.compile_native(restored)
        np.testing.assert_array_equal(evaluate(restored, rows), expected)
        actual, estimated = plan.run(rows, profile=True)
        np.testing.assert_array_equal(actual, expected)
        self.assertGreater(estimated, 0.)
        self.assertIn(native.OP["affine"], plan.instructions[:, 0])
        self.assertGreater(plan.size_bytes, native.compile_native(term("at", 0)).size_bytes)
        with self.assertRaises(ValueError):
            term("affine", term("at", 0), float("inf"), 0.)

    def test_old_native_cost_mapping_keeps_old_charges(self):
        current = dict(zip(native.COST_LABELS, native._costs, strict=True))
        legacy = current.copy()
        del legacy["affine"]
        try:
            native.set_operation_costs(legacy)
            replayed = dict(zip(native.COST_LABELS, native._costs, strict=True))
            self.assertTrue(all(replayed[op] == cost for op, cost in legacy.items()))
            self.assertGreater(replayed["affine"], 0.)
        finally:
            native.set_operation_costs(current)


if __name__ == "__main__":
    unittest.main()
