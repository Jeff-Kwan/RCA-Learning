from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.reference2.representation import evaluate as reference_evaluate, term as reference_term
from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.objectives.exact_match import ExactMatch, boolean_loss, integer_loss, product_loss
from v9_py.src.plugins import CapabilityRequest
from v9_py.src.primitives.boolean import BOOLEAN, boolean, xor_matches
from v9_py.src.primitives.integer import INTEGER, integer, integer_type
from v9_py.src.primitives.product import product
from v9_py.src.primitives.sequence import sequence
from v9_py.src.representation import (
    Application, Assessment, Behavior, Context, Discovery, Hypothesis, Input,
    Observations, ObservationScope, Slot, Value,
)
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA, Task
from v9_py.task.costs import StructuralCosts


class SyntheticPluginTests(TestCase):
    def setUp(self):
        self.sequences = sequence(16)
        self.sequence_type = self.sequences.types[0]
        self.language = Language.assemble((boolean, integer, self.sequences))
        self.computation = Computation(self.language, self.sequence_type.identity)
        self.source = Input(self.sequence_type.identity)
        self.x = np.random.default_rng(59).integers(-48, 49, (32, 16), dtype=np.int32)
        self.observations = Observations(ObservationScope("fit"), self.x, self.x)

    def app(self, name, *arguments):
        return Application(name, arguments, self.language.definition(name).output)

    def read(self, position):
        return self.app("seq16.read", self.source, Value(INTEGER, position))

    def test_domain_operations_match_the_frozen_evaluator(self):
        r = reference_term
        read = lambda i: r("read", i)
        cases = [
            (self.read(3), read(3)),
            (self.app("seq16.sum_window", self.source, Value(INTEGER, 2), Value(INTEGER, 3)),
             r("sum_window", 2, 3)),
        ]
        for op in ("add", "sub", "minimum", "lt"):
            cases.append((self.app(f"int.{op}", self.read(0), self.read(1)), r(op, read(0), read(1))))
        a, b = self.app("int.lt", self.read(0), self.read(1)), self.app("int.lt", self.read(2), self.read(3))
        ra, rb = r("lt", read(0), read(1)), r("lt", read(2), read(3))
        for op in ("not", "both", "xor"):
            cases.append((self.app(op, *((a,) if op == "not" else (a, b))),
                          r(op, *((ra,) if op == "not" else (ra, rb)))))
        cases.append((self.app("int.select", a, self.app("int.add", self.read(3), self.read(4)), self.read(6)),
                      r("select", ra, r("add", read(3), read(4)), read(6))))
        shifts = []
        for offset in (-5, -1, 0, 1, 5):
            shifted = self.app("seq16.shift", self.source, Value(INTEGER, offset))
            shifts.append(shifted)
            cases.append((shifted, r("shift", r("input"), offset)))
        cases.append((self.app("seq16.sub", shifts[0], shifts[-1]),
                      r("sub_seq", r("shift", r("input"), -5), r("shift", r("input"), 5))))
        extremes = self.x.copy()
        extremes[:, :2] = (np.iinfo(np.int32).max, np.iinfo(np.int32).min)
        for inputs in (self.x, extremes):
            for actual, reference in cases:
                with self.subTest(definition=actual.definition):
                    result = self.computation.evaluate(actual, replace(self.observations, inputs=inputs)).values
                    expected = reference_evaluate(reference, inputs)
                    np.testing.assert_array_equal(result, expected)
                    self.assertEqual(result.dtype, expected.dtype)

    def test_all_saved_target_expressions_execute_identically_on_four_partitions(self):
        from v9_py.tasks import protocol

        def translate(node):
            if node.op == "input":
                return self.source
            if node.op == "read":
                return self.read(node.args[0])
            if node.op == "sum_window":
                return self.app("seq16.sum_window", self.source,
                                *(Value(INTEGER, value) for value in node.args))
            if node.op == "shift":
                return self.app("seq16.shift", translate(node.args[0]), Value(INTEGER, node.args[1]))
            name = ({"sub_seq": "seq16.sub"} | {op: f"int.{op}" for op in
                    ("add", "sub", "minimum", "lt", "select")}).get(node.op, node.op)
            return self.app(name, *(translate(argument) for argument in node.args))

        count = 0
        for panel in protocol.SEEDS:
            for suite in protocol.SUITES:
                for seed, group, _, tasks in protocol.groups(panel, suite):
                    if suite == "overlap":
                        targets = protocol.overlap_targets(seed, group)
                    elif suite == "depth":
                        width = tasks[0][3]
                        columns = np.random.default_rng(seed + 1901).permutation(10)
                        target, *rest = protocol.comparison_pairs(columns[:2 * width])
                        for operand in rest:
                            target = reference_term("xor", target, operand)
                        targets = (target,)
                    else:
                        targets = tuple(task[1] for task in tasks)
                    rows = protocol.data(suite, seed, group, tasks, range(4))
                    for target, (_, inputs, outputs, _, _) in zip(targets, rows, strict=True):
                        candidate = translate(target)
                        for part, (x, y) in enumerate(zip(inputs, outputs, strict=True)):
                            observations = Observations(ObservationScope(part), x, y)
                            actual = self.computation.evaluate(candidate, observations).values
                            np.testing.assert_array_equal(actual, y)
                            self.assertEqual(actual.dtype, y.dtype)
                        count += 1
        self.assertEqual(count, 477)

    def test_parameter_roles_bounds_partial_binding_and_enumeration(self):
        c = self.computation
        template = self.app("seq16.sum_window", self.source, Slot(1, INTEGER, "parameter"),
                            Slot(2, INTEGER, "parameter"))
        partial = c.bind(template, {1: Value(INTEGER, 15)})
        self.assertEqual(c.validate(partial, allow_slots=True), INTEGER)
        with self.assertRaises(ValueError):
            c.bind(partial, {2: Value(INTEGER, 2)})
        unit = c.bind(partial, {2: Value(INTEGER, 1)})
        np.testing.assert_array_equal(c.evaluate(unit, self.observations).values, self.x[:, 15])
        definition = self.language.definition("seq16.sum_window")
        choices = [v.value for v in definition.enumerate_arguments(2, {1: Value(INTEGER, 13)}, INTEGER)]
        self.assertEqual(choices, [2, 3])
        self.assertEqual(list(definition.enumerate_arguments(2, {1: Value(INTEGER, 15)}, INTEGER)), [])
        for position in (-1, 16):
            with self.assertRaises(ValueError):
                c.validate(self.read(position))
        read_definition = self.language.definition("seq16.read")
        self.assertEqual([v.value for v in read_definition.enumerate_arguments(1, {0: self.source}, INTEGER)],
                         list(range(16)))
        with self.assertRaises(ValueError):
            c.validate(self.app("seq16.read", self.source, Slot(1, INTEGER, "operand")), allow_slots=True)
        for value in (True, 1., 2**31, -(2**31) - 1):
            with self.assertRaises(ValueError):
                c.validate(Value(INTEGER, value))
        # Enumeration limits do not reject mathematically valid wider shifts.
        for offset in (-32, 16, 32):
            output = c.evaluate(self.app("seq16.shift", self.source, Value(INTEGER, offset)), self.observations)
            np.testing.assert_array_equal(output.values, np.zeros_like(self.x))

    def test_width_specific_types_literals_row_selection_and_inheritance(self):
        self.assertIs(sequence(np.int64(16)), self.sequences)
        inherited = Language.assemble((sequence(16), integer, boolean), inherited=self.language)
        c = Computation(inherited, self.sequence_type.identity)
        selected = c.evaluate(self.source, self.observations, ObservationScope("fit", (7, 2, 9)))
        np.testing.assert_array_equal(selected.values, self.x[[7, 2, 9]])
        literal = Value(self.sequence_type.identity, tuple(range(16)))
        np.testing.assert_array_equal(c.evaluate(literal, self.observations).values,
                                      np.broadcast_to(np.arange(16, dtype=np.int32), self.x.shape))
        for bad in (self.x.astype(np.int64), self.x[:, :8], self.x[0]):
            with self.assertRaises(ValueError):
                self.sequence_type.row_count(bad)
        with self.assertRaises(ValueError):
            c.validate(Value(self.sequence_type.identity, (False,) * 16))
        self.assertNotEqual(sequence(8).types[0].identity, self.sequence_type.identity)

    def test_integer_objective_avoids_overflow_and_sequence_loss_is_row_aligned(self):
        objective = ExactMatch(integer_type, integer_loss)
        high, low = np.array([2**31 - 1], dtype=np.int32), np.array([-2**31], dtype=np.int32)
        np.testing.assert_array_equal(objective.loss(high, low), [2**32 - 1])
        rows = replace(self.observations, targets=self.x)
        seq_objective = ExactMatch(self.sequence_type, integer_loss)
        requirement = seq_objective.requirement(rows, self.sequence_type.identity)
        changed = self.x.copy()
        changed[0, 0] += 16
        losses = requirement.loss(changed)
        self.assertEqual(losses.shape, (len(self.x),))
        self.assertEqual(losses[0], 1.)
        self.assertFalse(seq_objective.satisfied(seq_objective.rank(losses, 1., 0.)))
        self.assertTrue(seq_objective.satisfied(seq_objective.rank(requirement.loss(self.x), 100., 0.)))
        with self.assertRaises(ValueError):
            requirement.loss(self.x[:, :1])
        weighted = ExactMatch(integer_type, integer_loss, verification_weights=(.25, .25, .5))
        self.assertEqual(weighted.rank(np.array([0., 0., 10.]), 0., 0.), (1, 5.))
        with self.assertRaises(ValueError):
            weighted.rank(np.zeros(2), 0., 0.)

    def test_xor_matching_uses_fitting_scope_and_retains_structural_alternatives(self):
        a = self.app("int.lt", self.read(0), self.read(1))
        b = self.app("int.lt", self.read(2), self.read(3))
        equivalent_b = self.app("not", self.app("not", b))
        behaviors = tuple(self.computation.evaluate(term, self.observations) for term in (a, b, equivalent_b))
        targets = np.logical_xor(behaviors[0].values, behaviors[1].values)
        observations = replace(self.observations, targets=targets)
        requirement = ExactMatch(boolean.types[0], boolean_loss).requirement(observations, BOOLEAN)
        hypothesis = Hypothesis(Value(BOOLEAN, False), Context(0))
        request = CapabilityRequest(requirement, observations, tuple(self.language.definitions()),
            (Discovery(evidence=behaviors),), self.computation, 1, lambda: True, len(self.x), hypothesis)
        matches = list(xor_matches(request))
        self.assertTrue(matches)
        alternatives = set()
        for match in matches:
            term = match.hypotheses[0].structure
            np.testing.assert_array_equal(self.computation.evaluate(term, observations).values, targets)
            alternatives.update(self.computation.structural_key(arg) for arg in term.arguments)
        self.assertIn(self.computation.structural_key(b), alternatives)
        self.assertIn(self.computation.structural_key(equivalent_b), alternatives)
        wrong_scope = tuple(Behavior(v.structure, ObservationScope("verification"), v.values) for v in behaviors)
        self.assertEqual(list(xor_matches(replace(request, evidence=(Discovery(evidence=wrong_scope),)))), [])
        self.assertEqual(list(xor_matches(replace(request, available=lambda: False))), [])

    def test_integer_and_sequence_tasks_use_unmodified_rca_verification(self):
        verification_x = np.random.default_rng(60).integers(-48, 49, (19, 16), dtype=np.int32)
        cases = (
            (integer_type, integer_loss, Value(INTEGER, 0), self.x[:, 0], verification_x[:, 0]),
            (self.sequence_type, integer_loss, self.source,
             reference_evaluate(reference_term("shift", reference_term("input"), -5), self.x),
             reference_evaluate(reference_term("shift", reference_term("input"), -5), verification_x)),
        )
        for kind, loss, initial, fit_y, verification_y in cases:
            task = Task(self.sequence_type.identity, kind.identity, kind.identity,
                Observations(ObservationScope("fit"), self.x, fit_y),
                Observations(ObservationScope("verification"), verification_x, verification_y),
                (boolean, integer, self.sequences), ExactMatch(kind, loss), Budget(work=500, cpu=2),
                StructuralCosts(), initial)
            engine = RCA(task)
            state = engine.run()
            self.assertTrue(task.objective.satisfied(state.rank), kind.identity)
            np.testing.assert_array_equal(engine.observe(state.program, task.fit.scope).values, fit_y)
            np.testing.assert_array_equal(engine.observe(state.program, task.verification.scope).values, verification_y)
            self.assertTrue(any(isinstance(item, Assessment) and item.root is state.program
                                and item.scope == task.verification.scope for item in state.evidence))

    def test_products_keep_one_program_and_align_component_observations(self):
        bundle = product(integer_type, integer_type)
        kind, pack = bundle.types[0], bundle.definitions[0]
        x, y = np.array([-4, -1, 2, 8], dtype=np.int32), np.array([-7, 1, 3], dtype=np.int32)
        initial = Application(pack.name, (Input(INTEGER), Value(INTEGER, 0)), kind.identity)
        objective = ExactMatch(kind, product_loss(integer_loss, integer_loss))
        task = Task(INTEGER, kind.identity, kind.identity,
            Observations(ObservationScope("fit"), x, (x, x)),
            Observations(ObservationScope("verification"), y, (y, y)),
            (integer, boolean, bundle), objective, Budget(work=60, cpu=1), StructuralCosts(), initial)
        engine = RCA(task)
        state = engine.run()
        self.assertTrue(objective.satisfied(state.rank))
        self.assertEqual(state.program.type, kind.identity)
        outputs = engine.observe(state.program, task.verification.scope).values
        for output in outputs:
            np.testing.assert_array_equal(output, y)
        self.assertIs(product(integer_type, integer_type), bundle)
        self.assertTrue(kind.validate_value((1, 2)))
        self.assertFalse(kind.validate_value((1, True)))
        with self.assertRaises(ValueError):
            kind.row_count((x, y))
        with self.assertRaises(ValueError):
            kind.row_count([x, x])
        selected = kind.select_rows((x, x), (3, 1))
        np.testing.assert_array_equal(selected[0], x[[3, 1]])
        self.assertTrue(kind.behavior_equal(selected, (x[[3, 1]], x[[3, 1]])))

    def test_product_loss_produces_a_boolean_context_requirement(self):
        bundle = product(integer_type, boolean.types[0])
        kind, pack = bundle.types[0], bundle.definitions[0]
        language = Language.assemble((integer, boolean, bundle))
        computation = Computation(language, INTEGER)
        x = np.array([-2, -1, 0, 3], dtype=np.int32)
        gate = Application("int.lt", (Input(INTEGER), Value(INTEGER, 0)), BOOLEAN)
        root = Application(pack.name, (Input(INTEGER), gate), kind.identity)
        observations = Observations(ObservationScope("fit"), x, (x, x >= 0))
        objective = ExactMatch(kind, product_loss(integer_loss, boolean_loss))
        requirement = computation.derive_requirement(root, (1,),
            objective.requirement(observations, kind.identity), observations)
        np.testing.assert_array_equal(requirement.loss(x >= 0), np.zeros(len(x)))
        self.assertEqual(requirement.loss(x < 0).shape, (len(x),))
