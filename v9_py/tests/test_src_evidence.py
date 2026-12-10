from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.plugins import Definition
from v9_py.src.primitives.real import REAL
from v9_py.src.representation import Behavior, Context, Input, Investigation, ObservationScope, RequirementEvidence, Value
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task
from v9_py.tests.test_src_structure import mul


class EvidenceTests(TestCase):
    def test_selected_rows_remain_aligned_and_scopes_are_distinct(self):
        task = squaring_task()
        engine = RCA(task)
        engine.run()
        scope = ObservationScope(task.fit.scope.partition, (5, 2, 9))
        x = Input(REAL)
        behavior = engine.observe(x, scope)
        np.testing.assert_array_equal(behavior.values, task.fit.inputs[[5, 2, 9]])
        self.assertIs(behavior, engine.observe(Input(REAL), scope))
        requirement = engine.derive_requirement(Context(engine.state.revision), scope)
        np.testing.assert_allclose(requirement.loss(behavior.values),
                                   (task.fit.inputs[[5, 2, 9]] - task.fit.targets[[5, 2, 9]])**2)
        verification = engine.observe(x, ObservationScope(task.verification.scope.partition, (5, 2, 9)))
        self.assertFalse(engine.computation.behavior_equal(behavior, verification))
        self.assertNotEqual(engine.computation.behavior_key(behavior),
                            engine.computation.behavior_key(verification))
        with self.assertRaises(ValueError):
            engine.observe(x, ObservationScope(task.fit.scope.partition, ()))
        with self.assertRaises(ValueError):
            engine.observe(x, ObservationScope(task.fit.scope.partition, (99,)))
        with self.assertRaises(ValueError):
            engine.observe(x, ObservationScope(task.fit.scope.partition, (2, 2)))

    def test_requirements_depend_on_surroundings_and_raw_behavior_does_not(self):
        task = squaring_task()
        engine = RCA(task)
        state = engine.run()
        x = Input(REAL)
        state.program = mul(x, Value(REAL, 2.))
        first = engine.derive_requirement(Context(state.revision, (0,)), task.fit.scope)
        behavior = engine.observe(x, task.fit.scope)
        state.program = mul(mul(x, x), Value(REAL, 2.))
        state.revision += 1
        self.assertIs(first, engine.derive_requirement(Context(state.revision, (0,)), task.fit.scope))
        state.program = mul(x, Value(REAL, 3.))
        state.revision += 1
        context = Context(state.revision, (0,))
        second = engine.derive_requirement(context, task.fit.scope)
        self.assertIsNot(first, second)
        records = engine.applicable_evidence(Investigation("complete", context), task.fit.scope)
        requirements = [e.requirement for record in records for e in record.evidence
                        if isinstance(e, RequirementEvidence)]
        self.assertEqual(requirements, [second])
        self.assertTrue(all(e.scope == task.fit.scope for record in records for e in record.evidence
                            if isinstance(e, Behavior)))
        state.language.acquired.append(Definition("unused", (), REAL, schema=Value(REAL, 1.)))
        state.language.revision += 1
        self.assertIs(behavior, engine.observe(x, task.fit.scope))
        with self.assertRaisesRegex(ValueError, "fitting evidence"):
            engine.applicable_evidence(Investigation("complete", context), task.verification.scope)

    def test_misaligned_observation_identity_is_rejected(self):
        task = squaring_task()
        fit = replace(task.fit, scope=ObservationScope("fit", (0,) * 64))
        with self.assertRaisesRegex(ValueError, "row identities"):
            RCA(replace(task, fit=fit)).run()
