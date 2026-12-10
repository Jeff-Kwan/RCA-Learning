"""First-order typed and relational construction priors."""

import unittest

import numpy as np

from rca.abstraction import Template, generalize
from rca.approximate import ApproximateSearch, SearchBudget
from rca.context import Site
from rca.library import Library
from rca.representation import Expr, subterms, term


def contrast(a, b):
    return term("absdiff", term("at", a), term("at", b))


class Abstractions(unittest.TestCase):
    def test_typed_structure_and_constant_offsets(self):
        related = [contrast(a, a + 3) for a in (0, 2, 5)]
        self.assertIsNone(generalize(related[:2], ("a", "b")))
        result = generalize(related, ("a", "b", "c"))
        self.assertEqual(result.independent_literals, 2)
        self.assertEqual(result.dimensions, 1)
        self.assertEqual(result.instantiate((6,)), contrast(6, 9))
        copy = Template.restore(result.record())
        self.assertEqual(copy.instantiate((1,)), contrast(1, 4))
        unraveled = generalize((contrast(0, 3), contrast(2, 5), contrast(5, 9)), ("a", "b", "c"))
        self.assertEqual(unraveled.dimensions, 2)
        self.assertEqual(unraveled.instantiate((1, 6)), contrast(1, 6))

    def test_rectangle_extents_and_primitive_alias_rejection(self):
        regions = [term("rect", a, b, a + 2, b + 3) for a, b in ((0, 1), (2, 5), (3, 2))]
        template = generalize(regions, ("a", "b", "c"))
        self.assertEqual(template.dimensions, 2)
        self.assertEqual(template.instantiate((3, 4)), term("rect", 3, 4, 5, 7))
        self.assertIsNone(generalize([term("at", i) for i in range(3)], ("a", "b", "c")))

    def test_templates_join_unrestricted_construction(self):
        library = Library()
        for i in (0, 2, 5):
            library.language.observe([contrast(i, i + 3)], str(i))
        restored = Library.restore([], abstractions=library.language.snapshot())
        x = np.random.default_rng(42).integers(-10, 11, (256, 14), dtype=np.int32)
        y = np.abs(x[:, 6] - x[:, 9]).astype(float) + .1 * x[:, 0]
        search = ApproximateSearch((x,) * 3, (y,) * 3, restored, "mse", 59,
                                   SearchBudget(5.), "changed relationship")
        site = Site((), term("scalar", 0.))
        context = search.context(site, site.node, 512)
        search.sync_language()
        moves = []
        for _ in range(32):
            moves.extend(search.frontier.moves(site, "mse"))
        sources = [node for move in moves
                   for node in (move.source if isinstance(move.source, tuple) else (move.source,))
                   if isinstance(node, Expr)]
        self.assertTrue(any(node.op == "absdiff" for node in sources))
        self.assertTrue(any(part.op == "at" for node in sources for part in subterms(node)))
        scored = [context.fit(move) for move in moves if move.method == "affine"]
        self.assertTrue(any(result is not None for result in scored))



if __name__ == "__main__":
    unittest.main()
