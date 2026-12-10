from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.real import REAL
from v9_py.src.representation import Application, Assessment, Input, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task
from v9_py.tests.test_src_structure import mul


class ReconstructionOnly(LearningPolicies):
    def should_stop(self, state, task):
        return False

    def investigations(self, state, task):
        return ((key, work) for key, work in super().investigations(state, task)
                if work.purpose == "reconstruct" and not work.subject.path)


class ReconstructionTests(TestCase):
    def test_reconstruction_uses_affine_completion_and_reduces_cost(self):
        x = Input(REAL)
        def affine(source, slope, intercept):
            return Application("affine", (source, Value(REAL, slope), Value(REAL, intercept)), REAL)
        root = affine(affine(x, 2., 1.), 3., 4.)
        task = squaring_task()
        fit_x, verify_x = np.arange(-3, 4, dtype=float), np.arange(-4, 5, dtype=float)
        task = replace(task, initial_program=root, budget=Budget(work=12),
                       fit=replace(task.fit, inputs=fit_x, targets=6 * fit_x + 7),
                       verification=replace(task.verification, inputs=verify_x, targets=6 * verify_x + 7))
        engine = RCA(task, policies=ReconstructionOnly())
        state = engine.run()
        self.assertEqual(state.program.definition, "affine")
        self.assertIsInstance(state.program.arguments[0], Input)
        self.assertEqual(state.rank, (0., 4.))
        self.assertLess(task.costs.description(state.program, engine.computation),
                        task.costs.description(root, engine.computation))

    def test_local_reconstruction_match_can_fail_whole_program_verification(self):
        task = squaring_task()
        root = mul(mul(Input(REAL), Input(REAL)), Value(REAL, 1.))
        fit_x, verify_x = np.array([0., 1., 0., 1.]), np.array([-1., 2.])
        task = replace(task, initial_program=root, budget=Budget(work=8),
                       fit=replace(task.fit, inputs=fit_x, targets=fit_x**2),
                       verification=replace(task.verification, inputs=verify_x, targets=verify_x**2))
        engine = RCA(task, policies=ReconstructionOnly())
        state = engine.run()
        candidate = next(item for item in state.evidence if isinstance(item, Assessment)
                         and isinstance(item.root, Application) and item.root.definition == "affine" and isinstance(item.root.arguments[0], Input))
        np.testing.assert_array_equal(candidate.evidence[0].values, task.fit.targets)
        self.assertGreater(candidate.rank, candidate.incumbent_rank)
        self.assertIsNot(state.program, candidate.root)
        self.assertEqual(state.rank[0], 0.)
