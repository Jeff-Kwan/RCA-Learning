import unittest
from collections import Counter

import numpy as np

from rca import consolidation, docking
from rca.context import LocalRequirement, Site
from rca.representation import evaluate, subterms, term
from rca.requirements import BooleanRequirement, ExactRequirement, ScalarRequirement


class DockingTests(unittest.TestCase):
    def test_wraparound_add_exact_behavior(self):
        a = np.array([2**31 - 1, -2**31, -1], dtype=np.int32)
        b = np.array([12, -2, 8], dtype=np.int32)
        target = np.add(a, b, dtype=np.int32)
        x = np.column_stack((b + 1, b))
        pool = term("at", 0), term("at", 1)
        for use_inverse in (False, True):
            stats = Counter()
            hit, = docking.match("add", ExactRequirement(target), a, pool,
                                 lambda n: evaluate(n, x), directed=use_inverse, counters=stats)
            self.assertEqual(hit.node, pool[1])
            self.assertEqual(hit.loss, 0.)
            self.assertEqual(stats["forward_behavior_combinations"], 0 if use_inverse else 2)

    def test_weighted_product_with_zero_multiplier(self):
        a = np.array([0., 1., -2., 3., 4., 5.])
        b = np.array([4., 3., 6., 2., 5., 9.])
        target = a * (2 * b + .75)
        target[0] = 3.
        requirements = ScalarRequirement(target, np.arange(1, 7))
        ordered = []
        for use_inverse in (False, True):
            hits = docking.match("mul", requirements, a, ("wrong", "right"),
                                 lambda n: b if n == "right" else b[::-1],
                                 kind="real", affine=True, directed=use_inverse, top=2)
            ordered.append([h.node for h in hits])
            self.assertAlmostEqual(hits[0].loss, 9 / 6)
            np.testing.assert_allclose(hits[0].coefficients, (2., .75))
        self.assertEqual(ordered[0], ordered[1])

    def test_xor_with_pure_interaction(self):
        x = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32), (64, 1))
        y = (x[:, 0] ^ x[:, 1]).astype(bool)
        np.testing.assert_array_equal(x[y].mean(axis=0), x[~y].mean(axis=0))
        root = term("flag", 0)
        context = LocalRequirement(Site((), root), root, x, y, np.zeros(len(x), bool), "boolean")
        result = docking.moves(context, (term("at", 0), term("at", 1)), docking.State(),
                               directed=True, budget=4, counters=Counter(), family="logical")
        self.assertTrue(any(candidate.source.op == "xor" for candidate in result))
        np.testing.assert_array_equal(evaluate(context.fit(result[0]), x), y)

    def test_lookup_comparison_and_conditional_rank_agreement(self):
        a = np.array([1, 2, 0, 4, 1])
        b = np.array([2, 1, 3, 4, 2])
        ideal = a < b
        weighted = BooleanRequirement(np.where(ideal, 7., 0.), np.where(ideal, 0., 3.))
        hit, = docking.match("lt", weighted, a, ("wrong", "right"), lambda n: b if n == "right" else a,
                             operand=1)
        self.assertEqual((hit.node, hit.loss), ("right", 0.))
        target = np.where(ideal, a, b)
        hit, = docking.match("choose", ExactRequirement(target), (a, b), ("wrong", "right"),
                             lambda n: ideal if n == "right" else ~ideal)
        self.assertEqual(hit.loss, 0.)
        keys = np.array([0, 1, 2, -1, 100])
        table, fallback = (1., 7.), .5
        target = np.array([1., 7., .5, .5, .5])
        hit, = docking.match("lookup", ScalarRequirement(target), (table, fallback, len(keys)),
                             ("wrong", "right"), lambda n: keys if n == "right" else np.zeros(len(a), int))
        self.assertEqual((hit.node, hit.loss), ("right", 0.))

    def test_coordinated_conditional_fits_independent_weak_features(self):
        rng = np.random.default_rng(69)
        x = rng.integers(-7, 8, (896, 12), dtype=np.int32)
        reads = [term("at", i) for i in range(x.shape[1])]
        a = term("absdiff", reads[1], reads[5])
        b = term("absdiff", reads[3], reads[8])
        route = evaluate(a, x) > evaluate(b, x)
        y = np.where(route, 2. * x[:, 4] + .4, -1.4 * x[:, 9] - .7)
        root = term("scalar", 0.)
        context = LocalRequirement(Site((), root), root, x, y, np.zeros(len(x)), "mse")
        candidates = docking.moves(context, (a, b, *reads), docking.State(), directed=True,
                                   budget=4, counters=Counter(), family="conditional")
        winner = context.fit(candidates[0])
        self.assertEqual(winner.op, "choose")
        self.assertTrue({a, b, reads[4], reads[9]} <= set(subterms(winner)))
        np.testing.assert_allclose(evaluate(winner, x), y, atol=1e-12)
        self.assertEqual(len(candidates), len(set(candidates)))


    def test_complement_reconstruction_calibrates_partner_before_ranking(self):
        rng = np.random.default_rng(59)
        x = rng.integers(-12, 13, (1024, 8), dtype=np.int32)
        reads = tuple(term("at", i) for i in range(x.shape[1]))
        a = term("absdiff", reads[0], reads[3])
        b = term("minimum", reads[1], reads[5])
        root = term("combine", term("affine", a, .59, 6.), term("affine", b, .96, -2.))
        op = consolidation.Opportunity((), root, False, "reconstruct", ((),), root, False, root.units)
        expected = evaluate(root, x)
        context = LocalRequirement(Site((), root, consolidation=op), root, x, expected, expected, "mse")
        for directed in (False, True):
            plans = consolidation.semantic_plans(op, context, reads, directed=directed, counters=Counter())
            self.assertEqual(set(plans[0].source), {a, b})
            rebuilt = consolidation.fit(op, plans[0], context)
            np.testing.assert_allclose(evaluate(rebuilt, x), expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
