from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.language import Language
from v9_py.src.plugins import Argument, Definition
from v9_py.src.primitives.real import REAL, real, real_addition
from v9_py.src.representation import Application, Context, Hypothesis, Input, Slot, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task


class SchemaCompletionTests(TestCase):
    def test_nested_schema_reuses_primitive_joint_completion(self):
        schema = Application('affine', (Slot(0, REAL, 'operand'), Slot(1, REAL, 'parameter'),
                                       Slot(1, REAL, 'parameter')), REAL)
        language = Language.assemble((real,))
        definition = Definition('tied', (Argument(REAL), Argument(REAL, 'parameter')), REAL, schema=schema)
        language.retain(definition)
        language.retain(Definition('nested', definition.inputs, REAL,
            schema=Application('tied', (Slot(0, REAL, 'operand'), Slot(1, REAL, 'parameter')), REAL)))
        task = squaring_task()
        task = replace(task, inherited_language=language, budget=Budget(work=3),
            fit=replace(task.fit, targets=2*task.fit.inputs + 2),
            verification=replace(task.verification, targets=2*task.verification.inputs + 2))
        class SchemaOnly(RCA):
            def investigate(self, investigation):
                context = Context(self.state.revision)
                term = Application('nested', (Input(REAL), Slot(7, REAL, 'parameter')), REAL)
                yield from self.complete(Hypothesis(term, context), self.derive_requirement(context, task.fit.scope))
        engine = SchemaOnly(task)
        state = engine.run()
        self.assertEqual(state.program.definition, 'nested')
        self.assertEqual(state.revision, 1)
        expanded = engine.computation.instantiate(state.program)
        np.testing.assert_allclose(engine.observe(expanded, task.verification.scope).values,
                                   engine.observe(state.program, task.verification.scope).values)

    def test_acquired_additive_context_inherits_loss_pullback(self):
        task = squaring_task()
        language = Language.assemble((real, real_addition))
        language.retain(Definition('plus_two', (Argument(REAL),), REAL,
            schema=Application('add', (Slot(0, REAL, 'operand'), Value(REAL, 2.)), REAL)))
        task = replace(task, language=(real, real_addition), inherited_language=language, budget=Budget(work=0))
        engine = RCA(task)
        engine.run()
        root = Application('plus_two', (Input(REAL),), REAL)
        local = engine.computation.derive_requirement(root, (0,), task.objective.requirement(task.fit, REAL), task.fit)
        self.assertEqual(local.specialization.guarantee, 'loss')
        np.testing.assert_allclose(local.loss(task.fit.inputs), local.specialization.requirement.loss(task.fit.inputs))
