import unittest

import numpy as np

from rca.representation import bind, compile_program, from_data, replace, term, to_data
from rca.learner import Bank, Config, Entry, MASK32, learn, minus, plus
from rca.library import Library


class ConsolidatedLearnerTests(unittest.TestCase):
    def test_compiler_template_and_typed_replacement(self):
        a, b, c = (term("read", i) for i in range(3))
        template = ["add", {"argument": "left"}, {"argument": "right"}]
        composed = bind(template, {"left": a, "right": b})
        altered = replace(composed, (1,), c)
        xs = np.arange(32, dtype=np.int32).reshape(2, 16)
        np.testing.assert_equal(compile_program(from_data(to_data(altered)))(xs), xs[:, 0] + xs[:, 2])
        with self.assertRaises(ValueError):
            replace(composed, (1,), term("lt", a, b))

    def test_smaller_alias_does_not_invalidate_dependencies(self):
        base = term("read", 0)
        big = term("add", base, term("const", 0))
        root = term("sub", big, term("read", 1))
        library = Library()
        library.retain(root, "donor")
        bank = Bank(Config())
        values = np.arange(16, dtype=np.int32)
        bank.add(Entry(big, values, values.tobytes()))
        bank.add(Entry(base, values, values.tobytes()))
        self.assertIs(bank.entries("int")[0].expr, base)
        self.assertEqual(bank.replaced, 1)
        xs = np.arange(32, dtype=np.int32).reshape(2, 16)
        restored = Library.restore(library.snapshot())
        prior = next(iter(restored.programs))
        np.testing.assert_equal(compile_program(prior)(xs), xs[:, 0] - xs[:, 1])

    def test_projection_unsigned_32_bit_lanes(self):
        a, b = (31 << 64) | 1, (62 << 64) | MASK32
        self.assertEqual(plus(a, b), 93 << 64)
        self.assertEqual(minus(a, b), ((-31 & MASK32) << 64) | 2)

    def test_joint_program_verified_and_stored(self):
        rng = np.random.default_rng(10)
        x = tuple(rng.integers(-64, 65, (n, 16), dtype=np.int32) for n in (48, 54, 62))
        target = tuple((a[:, 1] < a[:, 2]) ^ (a[:, 4] < a[:, 6]) for a in x)
        archive = Library()
        learned, _ = learn(x, (target,), ("bool",), archive, seconds=1., task="pair")
        self.assertTrue(learned[0]["fit_validation_exact"])
        program = compile_program(from_data(learned[0]["program"]))
        np.testing.assert_equal(program(x[2]), target[2])
        self.assertEqual(len(archive.programs), 1)
