from collections import Counter
import unittest

import numpy as np

from rca.construction import Hypothesis, informative_pullback, mathematical_arguments
from rca.context import LocalRequirement, Site
from rca.native import compile_native
from rca.representation import evaluate, term
from rca.requirements import ScalarRequirement


class HypothesisTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.x = rng.integers(-8, 9, (192, 6), dtype=np.int32)
        self.y = 2.03 * self.x[:, 2] + .98

    def context(self, y=None, site=None):
        site = Site((), term("scalar", 0.)) if site is None else site
        return LocalRequirement(site, site.node, self.x, self.y if y is None else y,
                                evaluate(site.node, self.x), "mse")

    def test_typed_binding_and_mathematical_completion_lower_to_native(self):
        initial = Hypothesis.start("affine", self.context())
        self.assertEqual([slot.name for slot in initial.unresolved], ["source"])
        self.assertEqual(initial.mathematical, ("slope", "intercept"))
        with self.assertRaises(ValueError):
            initial.bind(source=term("flag", 1))
        with self.assertRaises(ValueError):
            initial.bind(source=(term("at", 2),))
        with self.assertRaises(ValueError):
            initial.complete()
        bound = initial.bind(source=term("at", 2))
        self.assertEqual(bound.unresolved, ())
        self.assertEqual(initial.bindings, (None,))
        self.assertEqual(bound.bind(source=term("at", 2)).bindings, bound.bindings)
        with self.assertRaises(ValueError):
            bound.bind(source=term("at", 3))
        output = bound.complete()
        self.assertEqual(output.args[0], term("at", 2))
        np.testing.assert_allclose(compile_native(output).run(self.x), self.y, atol=1e-12)
        self.assertEqual(mathematical_arguments(bound.move(), output), 2)

    def test_gate_hypothesis_can_be_partially_bound(self):
        context = self.context()
        initial = Hypothesis.start("affine_gate", context)
        source = initial.bind(source=term("at", 2))
        self.assertEqual([slot.name for slot in source.unresolved], ["guard"])
        bound = source.bind(guard=term("threshold", term("at", 4), 0.))
        np.testing.assert_allclose(evaluate(bound.complete(), self.x), self.y, atol=1e-12)

    def test_known_product_and_uninformative_inversion(self):
        multiplier = self.x[:, 2]
        y = 1. * multiplier + multiplier * (1.2 * self.x[:, 5] - .55)
        site = Site((), term("affine", term("at", 2), 1., 0.))
        context = self.context(y, site)
        bound = Hypothesis.start("affine_product", context, arity=2).bind(
            source=(term("at", 2), term("at", 5)))
        via_pullback = bound.complete(origin="backward")
        via_design = bound.complete(origin="forward")
        np.testing.assert_allclose(compile_native(via_pullback).run(self.x), y, atol=1e-12)
        np.testing.assert_allclose(compile_native(via_design).run(self.x), y, atol=1e-12)

        counts = Counter()
        desired = ScalarRequirement(y - multiplier)
        self.assertIsNone(informative_pullback("mul", desired, None, counts))
        self.assertIsNone(informative_pullback("mul", desired, np.zeros_like(multiplier), counts))
        self.assertIsNone(informative_pullback("sub", desired, multiplier, counts, kind="int"))
        fitted = informative_pullback("mul", desired, multiplier, counts, kind="real")
        self.assertEqual(counts, {"inversion_skipped": 3, "inversion_invoked": 1, "inversion_compact": 1})
        slope, intercept = fitted.fit_affine(self.x[:, 5])
        np.testing.assert_allclose((slope, intercept), (1.2, -.55), atol=1e-12)

