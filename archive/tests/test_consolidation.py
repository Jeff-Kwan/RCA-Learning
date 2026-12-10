"""Program-wide consolidation preserves exact semantics and verifies approximate groups."""

import unittest

import numpy as np

from rca import consolidation
from rca.context import LocalRequirement, Site
from rca.incremental import Partition
from rca.native import compile_native
from rca.representation import evaluate, replace, term, subterms


def context(root, opportunity, x, y=None, task="mse"):
    current = evaluate(root, x)
    site = Site(opportunity.path, opportunity.node, additive=opportunity.additive)
    return LocalRequirement(site, root, x, current if y is None else y, current, task)


def rewrite(root, opportunity, x, method, y=None, task="mse"):
    fit = context(root, opportunity, x, y, task)
    return next(result for result in consolidation.proposals(opportunity, fit) if result.method == method)


def table(source, edges, rows, fallback=0.):
    return term("lookup", term("key", source, edges), rows, fallback)


class ConsolidationTests(unittest.TestCase):
    def test_normalize_only_known_exact_identities(self):
        read = term("at", 0)
        number = term("real", read)
        self.assertEqual(consolidation.normalize(term("add", read, term("const", 0))), read)
        gate = term("threshold", read, 3.)
        self.assertEqual(consolidation.normalize(term("choose", gate, number, number)), number)
        real_zero = term("combine", number, term("scalar", 0.))
        self.assertEqual(consolidation.normalize(real_zero), real_zero)

    def test_factor_exact_shared_gate_and_keep_route_semantics(self):
        x = np.arange(-5, 6, dtype=np.int32)[:, None]
        read = term("at", 0)
        predicate = term("threshold", read, 0.)
        first = term("choose", predicate, table(read, (-2.,), (1., 2.)), term("scalar", 3.))
        second = term("choose", predicate, term("scalar", 4.), table(read, (3.,), (-2., 1.)))
        root = term("combine", first, second)
        opportunity = consolidation.opportunities(root)[0]
        result = rewrite(root, opportunity, x, "factor_gate")
        self.assertTrue(result.exact)
        self.assertEqual(result.expression.op, "choose")
        np.testing.assert_array_equal(evaluate(root, x), evaluate(result.expression, x))
        np.testing.assert_array_equal(compile_native(root).run(x), compile_native(result.expression).run(x))
        self.assertLess(compile_native(result.expression).size_bytes, compile_native(root).size_bytes)

    def test_merge_compatible_tables_with_unequal_support_and_defaults(self):
        x = np.arange(-5, 6, dtype=np.int32)[:, None]
        read = term("at", 0)
        edges = (-2., 0., 2.)
        first = table(read, edges, ((1., 2.), (3., 4.)), (10., -4.))
        second = table(read, edges, ((4., 5.), (6., 7.), (8., 9.)), (-13., .5))
        root = term("combine", first, second)
        op = consolidation.opportunities(root)[0]
        result = rewrite(root, op, x, "merge_lookup", np.tile([.4, .6], (len(x), 1)), "categorical")
        self.assertTrue(result.exact)
        self.assertEqual(result.expression.args[2], (-3., -3.5))
        np.testing.assert_array_equal(compile_native(root).run(x), compile_native(result.expression).run(x))
        self.assertLess(compile_native(result.expression).size_bytes, compile_native(root).size_bytes)

    def test_nonadjacent_group_respects_occurrences_and_numerical_association(self):
        x = np.repeat(np.arange(-2, 3, dtype=np.int32), 8)[:, None]
        read = term("at", 0)
        first = table(read, (0.,), (1e16, 1e16))
        unrelated = term("scalar", 1.)
        last = table(read, (0.,), (-1e16, -1e16))
        root = term("combine", term("combine", first, unrelated), last)
        opportunity = next(o for o in consolidation.opportunities(root) if o.kind == "lookup_merge")
        result = rewrite(root, opportunity, x, "merge_lookup")
        self.assertFalse(result.exact)
        self.assertIn(unrelated, subterms(result.expression))
        self.assertNotIn(first, subterms(result.expression))
        np.testing.assert_array_equal(evaluate(root, x), 0.)
        np.testing.assert_array_equal(evaluate(result.expression, x), 1.)
        partition = Partition(x)
        partition.reset(root)
        inserted = replace(root, opportunity.path, result.expression)
        outputs, _, _ = partition.measure(root, opportunity.path, result.expression, inserted)
        np.testing.assert_array_equal(outputs, compile_native(inserted).run(x))
        partition.reset(inserted, outputs)
        np.testing.assert_array_equal(partition.current, 1.)

    def test_refit_nonadjacent_group_as_affine(self):
        x = np.repeat(np.arange(-2, 3, dtype=np.int32), 8)[:, None]
        read = term("at", 0)
        edges = (-1.5, -.5, .5, 1.5)
        first = table(read, edges, (-2., -1., 0., 1., 2.))
        unrelated = term("scalar", .5)
        last = table(read, edges, (-1., -.5, 0., .5, 1.))
        root = term("combine", term("combine", first, unrelated), last)
        opportunity = next(o for o in consolidation.opportunities(root) if o.kind == "lookup_merge")
        y = 1.5 * x[:, 0] + .5
        outcome = rewrite(root, opportunity, x, "affine_context", y)
        self.assertFalse(outcome.exact)
        self.assertTrue(any(n.op == "affine" for n in subterms(outcome.expression)))
        np.testing.assert_allclose(compile_native(outcome.expression).run(x), y)
        self.assertLess(compile_native(outcome.expression).size_bytes, compile_native(root).size_bytes)

    def test_related_predicates_can_share_a_refitted_gate(self):
        left = np.repeat(np.arange(-3, 4, dtype=np.int32), 128)
        right = np.tile(np.repeat(np.arange(-4, 4, dtype=np.int32), 16), 7)
        x = np.column_stack((left, right))
        gate, feature = term("at", 0), term("at", 1)
        a, b = term("threshold", gate, 0.), term("threshold", gate, 1.)
        edges = np.arange(-3.5, 3.6).tolist()
        first = term("choose", a, table(feature, edges, tuple(map(float, range(-4, 4)))), term("scalar", 0.))
        second = term("choose", b, term("scalar", 0.), table(feature, edges, tuple(map(float, range(-8, 8, 2)))))
        root = term("combine", first, second)
        op = next(o for o in consolidation.opportunities(root) if o.kind == "related_gate")
        y = evaluate(root, x)
        result = rewrite(root, op, x, "shared_gate_behavior", y)
        self.assertFalse(result.exact)
        self.assertEqual(sum(n.op == "choose" for n in subterms(result.expression)), 1)
        self.assertLess(compile_native(result.expression).size_bytes, compile_native(root).size_bytes)
        self.assertLess(np.mean((evaluate(result.expression, x) - y)**2), np.mean((y-y.mean())**2))


class GlobalObservation(unittest.TestCase):
    def test_factors_all_distant_terms_including_complementary_guards(self):
        gate = term("threshold", term("at", 0), .5)
        root = term("scalar", 0.)
        for i in range(12):
            guard = term("not", gate) if i % 2 else gate
            routed = term("choose", guard, term("scalar", float(i)), term("scalar", -float(i)))
            root = term("combine", term("combine", root, routed), term("real", term("at", i + 1)))
        group = next(group for group in consolidation.opportunities(root) if group.kind == "shared_gate")
        self.assertEqual(len(consolidation._bounds(group.group)), 12)
        self.assertFalse(group.exact)
        plan = consolidation.plans(group)[0]
        rng = np.random.default_rng(89)
        x = rng.integers(-7, 8, size=(128, 13), dtype=np.int32)
        y = evaluate(root, x)
        site = Site(group.path, group.node, group.additive, consolidation=group)
        context = LocalRequirement(site, root, x, y, y, "mse")
        candidate = consolidation.fit(group, plan, context)
        np.testing.assert_allclose(evaluate(replace(root, group.path, candidate), x), y, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
