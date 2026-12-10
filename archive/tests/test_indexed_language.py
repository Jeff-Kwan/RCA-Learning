"""Selective activation, persistence, and canonical abstraction evidence."""

import json
import unittest

import numpy as np

from rca.abstraction import Template, Vocabulary, canonical, generalize, normalize_witness
from rca.library import Library
from rca.representation import evaluate, term


def at(index):
    return term("at", index)


def contrast(a, b):
    return term("sub", at(a), at(b))


def supplied(nodes):
    rows = [{"term": node, "task": "supplied", "role": "program"} for node in nodes]
    return Library.restore(rows, capacity=len(rows) + 8)


class IndexedLibraryTests(unittest.TestCase):
    def test_typed_retrieval_filters_before_a_contextual_pilot(self):
        actual = contrast(3, 1)
        entries = [
            [term("lt", at(i), at(i + 1)).op, ["at", i], ["at", i + 1]]
            for i in range(100)
        ]
        entries += [["sub", ["at", 0], ["at", 1]], ["sub", ["at", 3], ["at", 1]],
                    ["sub", ["at", 99], ["at", 1]], ["rect", 0, 0, 2, 2]]
        library = supplied(entries)
        rows = np.random.default_rng(5).integers(-10, 11, (40, 4), dtype=np.int32)
        target = evaluate(actual, rows)
        activation = library.activate("int", (4,), max_active=1, max_proposals=1,
                                      evaluate=lambda node: evaluate(node, rows),
                                      score=lambda node, values: -np.mean((values - target) ** 2))

        self.assertEqual(activation.nodes, (actual,))
        self.assertLessEqual(activation.stats["definitions_inspected"], 2)
        self.assertEqual(activation.stats["pilot_evaluations"], 2)
        self.assertEqual(activation.stats["definitions_activated"], 1)

    def test_contextual_use_survives_json_and_can_be_disabled(self):
        first, selected = contrast(0, 2), contrast(2, 1)
        records = [
            ["sub", ["at", 0], ["at", 2]],
            ["sub", ["at", 1], ["at", 2]],
            ["sub", ["at", 2], ["at", 1]],
        ]
        library = supplied(records)
        context = ("mse", "prediction")
        frozen = library.activate("int", (3,), max_active=8, max_proposals=8)
        library.feedback((frozen.origins[selected], frozen.origins[selected]), context,
                         gain=5., cpu=.01)
        restored = Library.restore(json.loads(json.dumps(library.snapshot())))
        self.assertEqual(restored.activation_stats["feedback_accepted"], 0)
        self.assertEqual(restored.activate("int", (3,), context=context,
                                          max_active=1, max_proposals=1).nodes, (selected,))
        without = Library.restore(json.loads(json.dumps(library.snapshot())))
        self.assertEqual(without.activate("int", (3,), context=context, experience=False,
                                         max_active=1, max_proposals=1).nodes, (first,))
        other_role = Library.restore(json.loads(json.dumps(library.snapshot())))
        self.assertEqual(other_role.activate("int", (3,), context=("mae", "addend"),
                                            max_active=1, max_proposals=1).nodes, (first,))

    def test_canonical_proposal_dedup_respects_float_structure(self):
        node = term("absdiff", at(1), at(3))
        reverse = term("absdiff", at(3), at(1))
        library = Library()
        library.retain(node, "a")
        library.retain(reverse, "b")
        self.assertEqual(len(library), 1)
        activation = library.activate("int", (4,), exclude=(reverse,))
        self.assertEqual(activation.nodes, ())
        self.assertEqual(activation.stats["duplicate_proposals_avoided"], 1)
        a, b, c = (term("real", at(i)) for i in range(3))
        ab_c = term("combine", term("combine", a, b), c)
        a_bc = term("combine", a, term("combine", b, c))
        self.assertNotEqual(canonical(ab_c), canonical(a_bc))
        self.assertNotEqual(canonical(term("mul", a, b)), canonical(term("mul", b, a)))

    def test_template_expands_in_range_with_use_accounting(self):
        actual = contrast(7, 5)
        template = generalize([contrast(i, i - 2) for i in (2, 3, 5)], ["c1", "c2", "c3"],
                              sources=("accepted", "consolidation", "verified_alternative"))
        library = Library()
        self.assertTrue(library.language.add(template))
        rows = np.random.default_rng(9).integers(-100, 101, (30, 8), dtype=np.int32)
        target = evaluate(actual, rows)
        activation = library.activate("int", (8,), max_proposals=8,
                                      evaluate=lambda node: evaluate(node, rows),
                                      score=lambda node, values: -np.mean((values - target) ** 2))

        self.assertEqual(activation.nodes[0], actual)
        self.assertNotIn(actual, [template.instantiate(template.arguments(row)) for row in template.supports])
        self.assertEqual(activation.stats["template_instantiations"], 6)
        library.feedback((activation.origins[actual],), ("mse", "prediction"), gain=1.)
        self.assertEqual(template.uses, 1)
        restored = Template.restore(json.loads(json.dumps(template.record())))
        self.assertEqual(restored.witness_sources, ("accepted", "consolidation", "verified_alternative"))
        self.assertEqual(restored.uses, 1)

    def test_compatible_control_inspects_acquired_type_but_selective_is_bounded(self):
        library = supplied([["sub", ["at", i], ["at", 0]] for i in range(40)])
        selective = library.activate("int", (64,), max_active=2, max_proposals=2)
        brute = library.activate("int", (64,), max_active=2, max_proposals=2, mode="compatible")
        self.assertEqual(selective.stats["definitions_inspected"], 4)
        self.assertEqual(brute.stats["definitions_inspected"], 40)
        self.assertEqual(len(selective.nodes), len(brute.nodes))
        backed_off = library.activate("int", (64,), max_active=2, max_proposals=2, backoff=1)
        self.assertGreater(backed_off.stats["definitions_inspected"], selective.stats["definitions_inspected"])

    def test_typed_selection_lowers_only_the_requested_binding(self):
        template = generalize([contrast(i, i - 2) for i in (2, 3, 5)], ["a", "b", "c"])
        library = Library()
        library.language.add(template)
        selection = library.select("int", (10,))
        ref, = selection.refs
        self.assertEqual(template.instantiations, 0)
        binding = ref.template.bind({0: 7})
        self.assertEqual(binding.unresolved, ())
        activation = library.complete(selection, (10,), bindings={ref.identity: binding})
        self.assertEqual(activation.nodes, (contrast(7, 5),))
        self.assertEqual(activation.stats["partial_hypotheses_activated"], 1)
        self.assertEqual(activation.stats["template_instantiations"], 1)


class AbstractionEvidenceTests(unittest.TestCase):
    def test_operand_aliases_do_not_supply_distinct_relational_evidence(self):
        a = term("absdiff", at(0), at(2))
        reversed_a = term("absdiff", at(2), at(0))
        b = term("absdiff", at(1), at(3))
        self.assertIsNone(generalize([a, reversed_a, b], ["one", "alias", "two"]))

    def test_single_typed_expression_hole_preserves_shared_operations(self):
        left = term("absdiff", at(2), at(5))
        witnesses = [term("sub", left, right) for right in
                     (at(0), term("abs", at(7)), term("add", at(2), at(3)))]
        verifier = Library()
        for witness in witnesses:
            verifier.language.observe([witness], "same task", source="consolidation")
        template, = verifier.language.templates.values()
        self.assertEqual(template.holes, ((1,),))
        self.assertEqual(template.parameter_types, ("int",))
        novel = term("sum", term("input"))
        self.assertEqual(template.instantiate((novel,)), term("sub", left, novel))
        with self.assertRaisesRegex(ValueError, "requires int"):
            template.instantiate((term("real", at(1)),))
        restored = Template.restore(json.loads(json.dumps(template.record())))
        self.assertEqual(restored.instantiate((novel,)), term("sub", left, novel))

    def test_coherent_witnesses_include_exact_aliases_and_exclude_duplicates(self):
        vocabulary = Vocabulary()
        actual = [term("absdiff", at(2), at(4)), term("absdiff", at(4), at(2)),
                  term("absdiff", at(0), at(6)), term("abs", contrast(5, 3)),
                  term("absdiff", at(8), at(10)), term("abs", contrast(7, 9))]
        investigations = ("first", "alias", "unrelated", "repeat", "repeat", "third")
        for i, (node, investigation) in enumerate(zip(actual, investigations, strict=True)):
            vocabulary.observe([node], f"task-{i}", investigation=investigation)
        offset, = [template for template in vocabulary.templates.values() if template.dimensions == 1]
        self.assertEqual(offset.formulas, ((0, 0), (0, 2)))
        self.assertEqual(len(offset.supports), 3)
        self.assertEqual(len(offset.conflicting_witnesses), 1)
        self.assertEqual(offset.witness_details[-1]["expression"][0], "abs")
        self.assertEqual(vocabulary.stats["duplicates"], 1)

    def test_exact_witness_alias_preserves_wrapped_native_and_reference_output(self):
        from rca.native import compile_native

        values = np.array([[2**31 - 1, -1], [0, -2**31], [-1, 2**31 - 1]], dtype=np.int32)
        expr = term("abs", term("sub", term("read", 0), term("read", 1)))
        normalized = normalize_witness(expr)
        self.assertEqual(normalized, term("absdiff", at(0), at(1)))
        np.testing.assert_array_equal(evaluate(expr, values), evaluate(normalized, values))
        np.testing.assert_array_equal(compile_native(expr).run(values), compile_native(normalized).run(values))

    def test_partial_binding_preserves_typed_repeated_expression_identity(self):
        def make(operand, column):
            return term("sub", term("sub", operand, at(column)), term("sub", operand, at(9)))

        witnesses = [make(operand, column) for operand, column in
                     ((at(1), 4), (term("abs", at(2)), 5), (contrast(3, 0), 6))]
        template = generalize(witnesses, ("a", "b", "c"), holes=((0, 0), (1, 0)))
        self.assertEqual(template.parameter_types, ("nonnegative", "int"))
        partial = template.bind({0: 8})
        self.assertEqual(partial.unresolved, ((1, "int"),))
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            partial.lower()
        with self.assertRaisesRegex(ValueError, "requires int"):
            partial.bind({1: term("scalar", 1.)})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            partial.bind({0: 7})
        complete = partial.bind({1: at(12)})
        self.assertEqual(complete.lower(), canonical(make(at(12), 8)))


if __name__ == "__main__":
    unittest.main()
