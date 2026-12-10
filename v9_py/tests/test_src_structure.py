from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.plugins import Argument, Definition
from v9_py.src.primitives.real import REAL, real
from v9_py.src.representation import Application, Input, Slot, Value
from v9_py.task.squaring import squaring_task


def mul(left, right):
    return Application("mul", (left, right), REAL)


class StructuralTests(TestCase):
    def setUp(self):
        self.language = Language.assemble((real,))
        self.computation = Computation(self.language, REAL)

    def test_partial_binding_preserves_repetition_and_checks_domains(self):
        c = self.computation
        a, b = Slot(0, REAL, "operand"), Slot(1, REAL, "operand")
        term = mul(mul(a, a), b)
        partial = c.bind(term, {0: Input(REAL)})
        self.assertEqual([slot.index for slot in c.unresolved(partial)], [1])
        self.assertTrue(c.structural_equal(c.bind(partial, {1: Value(REAL, 2.)}),
                                          mul(mul(Input(REAL), Input(REAL)), Value(REAL, 2.))))
        for bindings in ({3: Input(REAL)}, {0: Value(REAL, float("nan"))},
                         {0: Slot(1, REAL, "parameter")}):
            with self.assertRaises(ValueError):
                c.bind(term, bindings)
        with self.assertRaisesRegex(ValueError, "repeated slot"):
            c.validate(mul(a, Slot(0, REAL, "parameter")), allow_slots=True)

    def test_schema_expansion_and_caller_slots_are_not_captured(self):
        c = self.computation
        a, b = Slot(0, REAL, "operand"), Slot(1, REAL, "operand")
        inner = Definition("square", (Argument(REAL),), REAL, schema=mul(a, a))
        outer = Definition("nested", (Argument(REAL), Argument(REAL)), REAL,
                           schema=mul(Application("square", (a,), REAL), b))
        self.language.acquired.extend((inner, outer))
        instance = Application("nested", (b, a), REAL)
        expansion = c.instantiate(instance)
        self.assertTrue(c.structural_equal(expansion,
                        mul(Application("square", (b,), REAL), a)))
        bound = c.bind(instance, {0: Value(REAL, 3.), 1: Input(REAL)})
        observations = squaring_task().fit
        np.testing.assert_array_equal(c.evaluate(bound, observations).values,
                                      c.evaluate(c.instantiate(bound), observations).values)
        np.testing.assert_allclose(c.evaluate(bound, observations).values,
                                   observations.inputs**2 * 3)

    def test_literal_identity_uses_type_semantics(self):
        kind = replace(real.types[0], value_key=lambda value: round(float(value), 1))
        self.language.types = (kind,)
        self.assertTrue(self.computation.structural_equal(Value(REAL, 1.01), Value(REAL, 1.02)))
