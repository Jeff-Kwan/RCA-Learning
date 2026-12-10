from dataclasses import replace
from itertools import product
from unittest import TestCase

import numpy as np

from v9_py.src.frontier import additions
from v9_py.src.representation import Assessment, Discovery
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task


class CompositionTests(TestCase):
    def test_incremental_cartesian_products_do_not_repeat(self):
        first = list(additions(None, (2, 1)))
        next_batch = list(additions((2, 1), (3, 4)))
        self.assertEqual(len(set(first + next_batch)), len(first + next_batch))
        self.assertEqual(set(first + next_batch), set(product(range(3), range(4))))

    def test_fourth_power_uses_a_retained_square(self):
        task = squaring_task()
        from v9_py.src.representation import Input
        from v9_py.src.primitives.real import REAL
        from v9_py.tests.test_src_structure import mul
        x = Input(REAL)
        fit_x, verify_x = np.array([1.2, 1.3]), np.array([1.25, 1.35])
        task = replace(task, initial_program=x,
                       fit=replace(task.fit, inputs=fit_x, targets=fit_x**4),
                       verification=replace(task.verification, inputs=verify_x, targets=verify_x**4),
                       objective=replace(task.objective, target_mse=0.),
                       budget=Budget(work=120))
        engine = RCA(task)
        state = engine.run()
        np.testing.assert_allclose(engine.observe(state.program, task.verification.scope).values,
                                   verify_x**4)
        self.assertIn(engine.computation.structural_key(mul(x, x)), state.frontier.terms)
        self.assertTrue(any(isinstance(item, Assessment) for item in state.evidence))

    def test_unhelpful_discovery_remains_an_operand(self):
        task = squaring_task()
        task = replace(task, fit=replace(task.fit, targets=task.fit.inputs**3),
                       verification=replace(task.verification, targets=task.verification.inputs**3),
                       budget=Budget(work=2))
        engine = RCA(task)
        state = engine.run()
        square = next(item for item in state.evidence if isinstance(item, Discovery)
                      and item.hypotheses).hypotheses[0].structure
        first = next(item for item in state.evidence if isinstance(item, Assessment))
        self.assertGreater(first.rank, first.incumbent_rank)
        self.assertIn(engine.computation.structural_key(square), state.frontier.terms)
        self.assertEqual(engine.budget.services, 2)
