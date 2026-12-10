"""Keep track of explored template bindings independently of the current program."""

import unittest

import numpy as np

from rca.abstraction import generalize
from rca.context import LocalRequirement, Site
from rca.incremental import Partition
from rca.library import Library
from rca.representation import evaluate, term


class PersistentBindingsTests(unittest.TestCase):
    def test_one_argument_search_covers_remaining_legal_bindings(self):
        def contrast(i):
            return term("absdiff", term("at", i), term("at", i + 3))

        template = generalize([contrast(i) for i in (0, 2, 4)], ["one", "two", "three"])
        library = Library()
        library.language.add(template)
        rng = np.random.default_rng(59)
        x = rng.integers(-8, 9, size=(128, 16), dtype=np.int32)
        y = np.abs(x[:, 8] - x[:, 11]).astype(float)
        behavior = Partition(x)
        visited = set()
        activation_nodes = set()
        for step in range(4):
            root = term("affine", term("at", step), .25, 0.)
            behavior.reset(root, evaluate(root, x))
            context = LocalRequirement(Site((), root), root, x, y, behavior.current, "mse", behavior)
            selection = library.select({"int"}, (16,), preferred=root, max_active=1)
            active = library.complete(selection, (16,), max_proposals=4, rng=rng, evaluate=context.value,
                                      score=context.relevance, visited=visited)
            self.assertTrue(activation_nodes.isdisjoint(active.nodes))
            activation_nodes.update(active.nodes)
        self.assertEqual(visited, {(i,) for i in range(13)})
        self.assertEqual(template.instantiations, 13)
