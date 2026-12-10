"""Controlled checks of the unified local optimization contract."""

import unittest

import numpy as np

from rca.approximate import ApproximateSearch, SearchBudget, metrics, warmup
from rca.context import LocalRequirement, Move, Site
from rca.fitting import EMPTY_GATE, compiled_correction, correction, grouped_newton, grouped_sums, softmax
from rca.library import Library
from rca.native import compile_native
from rca.representation import evaluate, replace, term


def requirement(site, root, x, y, task="categorical", **options):
    return LocalRequirement(site, root, x, y, evaluate(root, x), task, exhaustive=True, **options)


class LocalEdits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def setUp(self):
        a, b = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        self.x = np.column_stack((a.ravel(), b.ravel(), (a > 1).ravel())).astype(np.int32).repeat(16, axis=0)
        self.key = term("key", term("at", 0), (.5, 1.5, 2.5))
        self.table = term("lookup", self.key, ((.1, -.1), (.2, -.2), (-.2, .2), (-.1, .1)), (0., 0.))
        other = term("threshold", term("at", 1), 1.5)
        self.context = term("choose", other, term("scores", (1.2, -1.2)), term("scores", (-1.2, 1.2)))

    def test_refit_existing_addend_in_context(self):
        root = term("combine", self.context, self.table)
        x = self.x
        surround = evaluate(self.context, x)
        q = softmax(surround + (x[:, :1] - 1.5) * np.array((.8, -.8)))
        site = Site((1,), self.table, additive=True)
        needed = requirement(site, root, x, q)
        corrected = needed.fit(Move("refit"))
        changed = replace(root, site.path, corrected)
        self.assertEqual(corrected.args[0], self.key)
        np.testing.assert_allclose(needed.background, surround)
        self.assertLess(metrics(changed, x, q, "categorical")["objective"],
                        metrics(root, x, q, "categorical")["objective"])

    def test_changed_key_starts_from_grouped_old_values_then_improves(self):
        x = self.x
        root = term("combine", self.context, self.table)
        q = softmax(evaluate(self.context, x) + (x[:, 1:2] - 1.5) * np.array((1.2, -1.2)))
        site = Site((1,), self.table, additive=True)
        keyed = Move("table", term("at", 1), 4)
        start = requirement(site, root, x, q, updates=0).fit(keyed)
        updated = requirement(site, root, x, q).fit(keyed)
        result = replace(root, site.path, updated)
        mean = evaluate(self.table, x).mean(axis=0)
        np.testing.assert_allclose(np.asarray(start.args[1]), np.broadcast_to(mean, (4, 2)), atol=1e-15)
        self.assertEqual(updated.args[0].args[0].args, (1,))
        self.assertLess(metrics(result, x, q, "categorical")["loss"],
                        metrics(root, x, q, "categorical")["loss"])

    def test_branch_initialization_and_fit(self):
        x = self.x
        # Distinct response regimes and a useful initial additive context.
        q = softmax(evaluate(self.context, x) + np.where(x[:, 2:3], 2., -2.) * np.array((1., -1.)))
        root = term("combine", self.context, self.table)
        site = Site((1,), self.table, additive=True)
        move = Move("specialize", term("at", 2))
        initial = requirement(site, root, x, q, updates=0).fit(move)
        changed = requirement(site, root, x, q).fit(move)
        self.assertEqual(initial.args[1:], (self.table, self.table))
        self.assertEqual(changed.op, "choose")
        self.assertNotEqual(changed.args[1], changed.args[2])
        prog = replace(root, site.path, changed)
        np.testing.assert_allclose(evaluate(replace(root, site.path, initial), x), evaluate(root, x))
        np.testing.assert_allclose(compile_native(prog).run(x), evaluate(prog, x))
        self.assertLess(metrics(prog, x, q, "categorical")["objective"],
                        metrics(root, x, q, "categorical")["objective"])

    def test_conditional_corrections_fit_each_branch_key_independently(self):
        gate = term("threshold", term("at", 2), .5)
        x = self.x
        source_a, source_b = term("at", 0), term("at", 1)
        root = term("scores", (0., 0.))
        route = evaluate(gate, x)
        y = np.eye(2)[np.where(route, x[:, 0] > 1, x[:, 1] == 3).astype(int)]
        needed = requirement(Site((), root), root, x, y)
        edit = needed.fit(Move("conditional", (source_a, source_b), 4, guard=gate))
        routed = edit.args[1]
        self.assertEqual(routed.args[0], gate)
        self.assertEqual(routed.args[1].args[0].args[0], source_a)
        self.assertEqual(routed.args[2].args[0].args[0], source_b)
        self.assertLess(metrics(edit, x, y, "categorical")["loss"],
                        metrics(root, x, y, "categorical")["loss"])

    def test_predicate_counterfactual(self):
        x = self.x
        y = x[:, 2].astype(bool)
        gate = term("threshold", term("at", 0), .5)
        root = term("choose", gate, term("flag", 0), term("flag", 1))
        site = Site((0,), gate, predicate=True)
        proposed = requirement(site, root, x, y, task="boolean").fit(Move("predicate", term("at", 0)))
        np.testing.assert_array_equal(evaluate(replace(root, site.path, proposed), x), y)

    def test_context_cache_has_separate_invalidation_from_key_values(self):
        x = self.x
        y = np.eye(2)[x[:, 2]]
        learner = ApproximateSearch((x,) * 3, (y,) * 3, Library(), "categorical", 59, SearchBudget(5.), "test")
        root = term("scores", (.3, -.3))
        site = Site((), root)
        context = learner.context(site, root, 512)
        key0 = context.key(term("at", 0), 4)
        self.assertIs(context, learner.context(site, root, 512))
        delta = context.fit(Move("extend", term("at", 2), 4))
        next_context = learner.context(Site((), delta), delta, 512)
        self.assertIs(key0, next_context.key(term("at", 0), 4))
        self.assertFalse(np.array_equal(context.probabilities, next_context.probabilities))

    def test_rotating_samples_replace_behavior_cache(self):
        x = np.arange(4096, dtype=np.int32).reshape(-1, 1)
        y = x[:, 0].astype(float)
        learner = ApproximateSearch((x,) * 3, (y,) * 3, Library(), "mse", 59, SearchBudget(5.), "test")
        root = term("scalar", 0.)
        site = Site((), root)
        before = learner.context(site, root, 512)
        for _ in range(8):
            learner.rotate()
        after = learner.context(site, root, 512)
        self.assertIsNot(before.behavior, after.behavior)
        self.assertFalse(np.array_equal(before.value(term("at", 0)), after.value(term("at", 0))))
        np.testing.assert_array_equal(after.value(term("at", 0)), after.y)

    def test_grouped_kernels_match_observation_formulas(self):
        rng = np.random.default_rng(59)
        q, p = [softmax(rng.normal(size=(1024, 5))) for _ in range(2)]
        codes = rng.integers(-1, 11, len(q), dtype=np.int32)
        gate = rng.random(len(q)) < .35
        np.testing.assert_allclose(compiled_correction(q, p, codes, 10), correction(q, p, codes, 10), atol=2e-15)
        total = grouped_newton(q, p, codes, 10, EMPTY_GATE)
        split = grouped_newton(q, p, codes, 10, gate)
        for left, right in zip(total, split, strict=True):
            np.testing.assert_allclose(left[0], right.sum(axis=0), atol=2e-13)
        sums, squares, n = grouped_sums(q, codes, 10, gate)
        for j, mask in enumerate((~gate, gate)):
            for k in range(10):
                values = q[mask & (codes == k)]
                np.testing.assert_allclose(sums[j, k], values.sum(axis=0), atol=2e-13)
                np.testing.assert_allclose(squares[j, k], (values**2).sum(axis=0), atol=2e-13)
                self.assertEqual(n[j, k], len(values))


if __name__ == "__main__":
    unittest.main()
