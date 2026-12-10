import unittest
from types import SimpleNamespace

import numpy as np

from rca.context import LocalRequirement, Site
from rca.operands import Operands
from rca.representation import term


class OperandTests(unittest.TestCase):
    def test_control_and_docking_share_compatible_computations(self):
        rng = np.random.default_rng(18)
        x = rng.integers(0, 9, (256, 6), dtype=np.int32)
        root = term("scalar", 0.)
        y = x[:, 0] * x[:, 1]
        context = LocalRequirement(Site((), root), root, x, y, np.zeros(len(y)), "mse")
        read = term("at", 0)
        acquired = term("absdiff", term("at", 2), term("at", 3))
        guard = term("lt", read, acquired)
        origin = SimpleNamespace()
        bank = Operands()
        bank.remember(read)
        bank.remember(acquired, origin)
        bank.remember(guard)
        self.assertEqual(bank.sample(context, {"int"}, 4, directed=True),
                         bank.sample(context, {"int"}, 4, directed=False))
        self.assertEqual(bank.provenance((guard,)), {acquired: origin})

    def test_bank_retains_acquired_operands_under_pressure(self):
        bank = Operands(3)
        acquired = term("absdiff", term("at", 0), term("at", 1))
        bank.remember(acquired, "acquired definition")
        for index in range(8):
            bank.remember(term("at", index))
        self.assertIn(acquired, bank.compatible({"int"}))
        self.assertEqual(len(bank.entries), 3)


if __name__ == "__main__":
    unittest.main()
