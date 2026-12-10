from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.plugins import Argument, Definition
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.boolean import BOOLEAN, boolean, complementary_matches
from v9_py.src.primitives.real import REAL, real, real_choice
from v9_py.src.representation import Application, Assessment, Input, Slot, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task
from v9_py.task.squaring import squaring_task
from v9_py.tests.test_src_structure import mul


class ContextTests(TestCase):
    def test_local_loss_changes_one_occurrence_and_repeated_schema_argument(self):
        task = squaring_task()
        language = Language.assemble((real,))
        c = Computation(language, REAL)
        x = Input(REAL)
        root = mul(x, x)
        requirement = task.objective.requirement(task.fit, REAL)
        local = c.derive_requirement(root, (0,), requirement, task.fit)
        trial = task.fit.inputs + 1
        np.testing.assert_allclose(local.loss(trial), requirement.loss(trial * task.fit.inputs))
        language.acquired.append(Definition("square", (Argument(REAL),), REAL,
                                            schema=mul(Slot(0, REAL, "operand"),
                                                       Slot(0, REAL, "operand"))))
        local = c.derive_requirement(Application("square", (x,), REAL), (0,), requirement, task.fit)
        np.testing.assert_allclose(local.loss(trial), requirement.loss(trial**2))

    def test_affine_parameters_fit_and_verify_through_rca(self):
        task = squaring_task()
        task = replace(task, fit=replace(task.fit, targets=2.5 * task.fit.inputs - .75),
                       verification=replace(task.verification, targets=2.5 * task.verification.inputs - .75),
                       budget=Budget(work=20))
        engine = RCA(task)
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertEqual(state.program.definition, "affine")
        self.assertFalse(engine.computation.unresolved(state.program))
        np.testing.assert_allclose(engine.observe(state.program, task.verification.scope).values,
                                   task.verification.targets, atol=1e-12)

    def test_exact_complement_matching_solves_a_gate_under_squared_error(self):
        template = negation_task()
        task = squaring_task()
        calls = []

        def record_matches(request):
            calls.append(request)
            yield from complementary_matches(request)

        gates = replace(boolean, definitions=(replace(boolean.definitions[0], propose=record_matches),))
        root = Application("choose_real", (Input(BOOLEAN), Value(REAL, 1.), Value(REAL, 0.)), REAL)
        task = replace(task, input_type=BOOLEAN, initial_program=root,
                       fit=replace(template.fit, targets=template.fit.targets.astype(float) + .01),
                       verification=replace(template.verification,
                                            targets=template.verification.targets.astype(float) - .01),
                       language=(gates, replace(real, definitions=()), real_choice), budget=Budget(work=30))
        class GateOnly(LearningPolicies):
            def investigations(self, state, task):
                # Isolate the local capability; allocation itself is tested separately.
                return ((key, work) for key, work in super().investigations(state, task)
                        if work.purpose == "complete" and work.subject.path == (0,))

        engine = RCA(task, policies=GateOnly())
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertTrue(any(request.hypothesis.context.path == (0,) for request in calls))
        candidate = next(item for item in state.evidence if isinstance(item, Assessment)
                         and item.root is state.program)
        self.assertEqual(candidate.modification.context.path, (0,))
        self.assertEqual(candidate.modification.replacement.definition, "not")
        self.assertEqual(candidate.scope, task.verification.scope)
        self.assertLess(candidate.rank, candidate.incumbent_rank)
        request = next(request for request in calls if request.hypothesis.context.path == (0,))
        self.assertEqual(request.pullback.guarantee, "loss")
        np.testing.assert_allclose(request.requirement.loss(template.fit.inputs),
                                   request.pullback.requirement.loss(template.fit.inputs))

    def test_declared_parameter_enumeration_uses_the_same_completion(self):
        task = squaring_task()
        definition = Definition("constant", (Argument(REAL, "parameter"),), REAL,
            execute=lambda invocation: np.full(invocation.size, invocation.argument(0).value),
            enumerate_arguments=lambda position, known, kind: (Value(REAL, 2.),))
        task = replace(task, language=(replace(real, definitions=(definition,)),),
                       fit=replace(task.fit, targets=np.full(64, 2.)),
                       verification=replace(task.verification, targets=np.full(64, 2.)))
        state = RCA(task).run()
        self.assertEqual(state.program.definition, "constant")
        self.assertEqual(state.revision, 1)
