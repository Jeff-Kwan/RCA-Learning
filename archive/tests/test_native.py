import json
import unittest
from unittest.mock import patch

import numpy as np

from rca.native import OP, compile_native
from rca.representation import evaluate, forward, from_data, subterms, term, to_data


class NativeExecutorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(59)
        self.images = rng.integers(0, 256, (30, 6, 6), dtype=np.uint8)
        self.numbers = rng.integers(-20, 20, (30, 16), dtype=np.int32)

    def test_executes_only_the_reached_branch(self):
        pixel = term("at", 0)
        rare = term("rect", 0, 0, 6, 6)
        simple = term("scalar", 3.)
        predicate = term("threshold", pixel, 20.)
        program = term("choose", predicate, term("real", rare), simple)
        x = self.images.copy()
        x[:, 0, 0] = 25
        with patch("rca.representation.forward", wraps=forward) as reference:
            np.testing.assert_equal(evaluate(program, x), 3.)
            self.assertNotIn("rect", [call.args[0] for call in reference.call_args_list])
        plan = compile_native(program)
        slow = x.copy()
        slow[:, 0, 0] = 10
        value, cheap_cost = plan.run(x, profile=True)
        slow_values, slow_cost = plan.run(slow, profile=True)
        np.testing.assert_equal(value, evaluate(program, x))
        np.testing.assert_equal(slow_values, evaluate(program, slow))
        self.assertGreater(slow_cost, cheap_cost)
        np.testing.assert_equal(plan.run(self.images), evaluate(program, self.images))

    def test_short_circuit_and_lazy_shared_registers(self):
        measure = term("rect", 2, 2, 4, 5)
        positive = term("threshold", measure, 60)
        guard = term("threshold", term("at", 0), 40)
        false_arm = term("both", guard, positive)
        true_arm = term("either", guard, positive)
        for program in (false_arm, true_arm):
            plan = compile_native(program)
            np.testing.assert_equal(plan.run(self.images), evaluate(program, self.images))
        signal = term("real", measure)
        program = term("combine", term("choose", guard, signal, term("scalar", 0)), signal)
        plan = compile_native(program)
        self.assertIn(OP["known"], plan.instructions[:, 0])
        np.testing.assert_equal(plan.run(self.images), evaluate(program, self.images))
        program = term("combine", signal, signal)
        self.assertEqual(np.count_nonzero(compile_native(program).instructions[:, 0] == OP["rect"]), 1)

    def test_tables_default_and_typed_serialization_agree(self):
        a = term("key", term("at", 0), (-8, 4, 7))
        b = term("key", term("at", 1), (1, 3))
        # The deliberately narrow stride exercises the invalid lookup key.
        pair = term("pair_key", a, b, 2)
        row = (1.2, 2.1, -2.7)
        default = (-1.3, 0.4, 2.5)
        program = term("lookup", pair, (row, (7.5, -2.2, 3.8)), default)
        restored = from_data(json.loads(json.dumps(to_data(program))))
        self.assertEqual(program, restored)
        plan = compile_native(restored)
        expected = evaluate(restored, self.numbers)
        np.testing.assert_equal(plan.run(self.numbers), expected)
        self.assertTrue(np.any(np.all(expected == default, axis=1)))
        np.testing.assert_allclose(plan.predict(self.numbers).sum(axis=1), 1)
        larger = compile_native(term("lookup", pair, (row,) * 12, default))
        self.assertEqual(larger.size_bytes - plan.size_bytes, 10 * 3 * 8)

    def test_scalar_and_collection_primitives(self):
        chosen = term("slice", term("input"), 1, 4)
        a, b = term("at", 0), term("at", 1)
        for name in ("length", "count", "sum", "min", "max", "mean"):
            program = term(name, chosen)
            np.testing.assert_equal(compile_native(program).run(self.numbers), evaluate(program, self.numbers))
        for name in ("mul", "floordiv", "maximum", "add", "sub", "absdiff"):
            program = term(name, a, b)
            np.testing.assert_equal(compile_native(program).run(self.numbers), evaluate(program, self.numbers))
        sequence = term("add_seq", term("shift", chosen, 2), chosen)
        np.testing.assert_equal(compile_native(sequence).run(self.images), evaluate(sequence, self.images))
        extreme = np.full((1, 16), (2**31 - 1), np.int32)
        program = term("combine", a, b)
        np.testing.assert_equal(compile_native(program).run(extreme), evaluate(program, extreme))
