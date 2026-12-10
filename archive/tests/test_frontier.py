import itertools
import pickle
import unittest

from rca.abstraction import generalize
from rca.context import Site
from rca.frontier import Frontier, Recipe, cartesian_at
from rca.representation import term


def _reached(frontier, recipe, limit):
    return [
        recipe.build(values) for i in range(limit)
        if (values := frontier._ordinary_arguments(recipe.roles, i, recipe.op)) is not None
    ]


class FrontierTests(unittest.TestCase):
    def test_finite_cartesian_shells_cover_all_argument_coordinates_once(self):
        for limits in ((3,), (4, 2), (3, 3), (3, 2, 4), (2, 2, 2, 2)):
            expected = set(itertools.product(*(range(n) for n in limits)))
            values = [cartesian_at(i, limits) for i in range(len(expected))]
            assert set(values) == expected
            assert len(values) == len(set(values))
            assert cartesian_at(len(values), limits) is None


    def test_finite_typed_roots_cover_unary_ordered_and_commutative_patterns(self):
        frontier = Frontier((4,))
        atoms = tuple(term("at", i) for i in range(4))
        for recipe, arguments in (
            (Recipe("abs", "int", ("raw",)), ((a,) for a in atoms)),
            (Recipe("sub", "int", ("raw", "raw")), itertools.product(atoms, repeat=2)),
            (Recipe("absdiff", "int", ("raw", "raw")), itertools.combinations_with_replacement(atoms, 2)),
        ):
            expected = {term(recipe.op, *args) for args in arguments}
            reached = _reached(frontier, recipe, 4**len(recipe.roles))
            assert set(reached) == expected
            assert len(reached) == len(expected)


    def test_finite_conditional_has_independent_arguments_and_nested_expressions(self):
        frontier = Frontier((3,))
        reads = tuple(term("at", i) for i in range(3))
        guards = tuple(term("threshold", read, 0.) for read in reads)
        recipe = Recipe("choose", "int", ("raw_bool", "raw", "raw"))
        reached = _reached(frontier, recipe, 27)
        assert len(reached) == 27
        assert set(reached) == {term("choose", c, a, b) for c, a, b in
                                itertools.product(guards, reads, reads)}
        assert any(node.op == "abs" and node.args[0].op == "sub"
                   for rank in range(7000) if (node := frontier.expression("int", rank)) is not None)


    def test_registry_expands_operand_coverage_without_resetting_gate_pairs(self):
        frontier = Frontier((4,))
        nodes = tuple(term("absdiff", term("at", i), term("at", 3)) for i in range(3))
        assert frontier.extend(nodes[:2]) == 2
        first = frontier.take_gates(12)
        assert frontier.cursors["gate", "gate_pairs"] == 4
        assert frontier.extend(nodes) == 1
        second = frontier.take_gates(16)
        assert frontier.cursors["gate", "gate_pairs"] == 9
        derived = {node for node in (*first, *second) if node.op == "lt" and node.args[0] in nodes}
        assert derived == {term("lt", a, b) for a, b in itertools.permutations(nodes, 2)}


    def test_template_binding_extends_frontier_and_cursors_survive_checkpoint(self):
        frontier = Frontier((7,))
        site = Site((), term("scalar", 0.))
        frontier.moves(site, "mse", limit=53)
        witnesses = tuple(term("absdiff", term("at", i), term("at", i + 2)) for i in (0, 1, 2))
        template = generalize(witnesses, ("a", "b", "c"))
        assert template is not None and template.dimensions == 1
        frontier.add_template(template)
        assert frontier._template_domains(template) == ((0, 5),)
        registered = frontier.symbols[0]
        legal = {term("absdiff", term("at", i), term("at", i + 2)) for i in range(5)}
        reached = {values[0] for rank in range(8) if
                   (values := frontier._addition_arguments(registered, ("raw",), 0, rank)) is not None}
        assert reached == legal

        resumed = pickle.loads(pickle.dumps(frontier))
        for _ in range(7):
            assert resumed.moves(site, "mse", limit=31) == frontier.moves(site, "mse", limit=31)
            assert resumed.take_gates(7) == frontier.take_gates(7)
        assert resumed.snapshot() == frontier.snapshot()
