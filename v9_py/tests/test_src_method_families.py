from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.objectives.squared_error import SquaredError
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.real import REAL, real_addition
from v9_py.src.representation import Application, Context, Discovery, Hypothesis, Input, Slot, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task


class MethodFamilyTests(TestCase):
    def test_free_fixed_repeated_and_joint_coefficients_share_verification(self):
        x, a, b = Input(REAL), Slot(0, REAL, 'parameter'), Slot(1, REAL, 'parameter')
        affine = lambda source, slope, intercept: Application('affine', (source, slope, intercept), REAL)
        cases = [
            (affine(x, a, b), lambda x: 2*x + 3),
            (affine(x, Slot(7, REAL, 'parameter'), Slot(8, REAL, 'parameter')), lambda x: 2*x + 3),
            (affine(x, Value(REAL, 2.), b), lambda x: 2*x + 3),
            (affine(x, a, a), lambda x: 2*x + 2),
            (Application('add', (affine(x, a, Value(REAL, 0.)),
                affine(Application('mul', (x, x), REAL), b, Value(REAL, 0.))), REAL),
             lambda x: 2*x + 3*x*x),
        ]
        for term, target in cases:
            with self.subTest(term=term):
                task = squaring_task()
                task = replace(task, language=task.language + (real_addition,), objective=SquaredError(1e-20),
                    fit=replace(task.fit, targets=target(task.fit.inputs)),
                    verification=replace(task.verification, targets=target(task.verification.inputs)),
                    budget=Budget(work=3))
                class FitOnly(RCA):
                    def investigate(self, investigation):
                        context = Context(self.state.revision)
                        yield from self.complete(Hypothesis(term, context), self.derive_requirement(context, task.fit.scope))
                engine = FitOnly(task)
                state = engine.run()
                self.assertEqual(state.revision, 1)
                np.testing.assert_allclose(engine.observe(state.program, task.verification.scope).values,
                                           task.verification.targets, atol=1e-12)

    def test_additive_pullback_preserves_loss(self):
        task = squaring_task()
        task = replace(task, language=task.language + (real_addition,), budget=Budget(work=0))
        engine = RCA(task)
        engine.run()
        x = Input(REAL)
        root = Application('add', (x, x), REAL)
        requirement = task.objective.requirement(task.fit, REAL)
        local = engine.computation.derive_requirement(root, (0,), requirement, task.fit)
        self.assertEqual(local.specialization.guarantee, 'loss')
        trial = task.fit.inputs + .5
        np.testing.assert_allclose(local.loss(trial), local.specialization.requirement.loss(trial))

    def test_numerical_missing_ingredient_returns_through_shared_completion(self):
        x = Input(REAL)
        task = squaring_task()
        task = replace(task, language=task.language + (real_addition,), budget=Budget(work=40),
            objective=SquaredError(1e-20), fit=replace(task.fit, targets=task.fit.inputs + task.fit.inputs**2),
            verification=replace(task.verification, targets=task.verification.inputs + task.verification.inputs**2))
        partial = Application('add', (x, Slot(9, REAL, 'operand')), REAL)
        class Seed(RCA):
            def investigate(self, investigation):
                if investigation.purpose == 'explore':
                    context = Context(self.state.revision)
                    yield from self.complete(Hypothesis(partial, context), self.derive_requirement(context, task.fit.scope))
                    yield from self.complete(Hypothesis(Application('mul', (x, x), REAL)),
                                             self.derive_requirement(Context(self.state.revision), task.fit.scope))
                else:
                    yield from super().investigate(investigation)
        class Dependencies(LearningPolicies):
            def investigations(self, state, task):
                for key, investigation in super().investigations(state, task):
                    if key == 'ordinary' or isinstance(investigation.subject, Hypothesis):
                        yield key, investigation
        engine = Seed(task, policies=Dependencies())
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertTrue(any(pending.hypothesis.requirements for pending in state.pending.values()))
        self.assertEqual(state.program.definition, 'add')
