from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.real import REAL, real
from v9_py.src.representation import Application, Context, Hypothesis, Input, Slot
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task


class DependencyTests(TestCase):
    def test_published_behavior_reopens_its_own_exhausted_matcher(self):
        from itertools import repeat
        from v9_py.src.primitives.boolean import BOOLEAN, boolean
        from v9_py.src.representation import Discovery, Value
        from v9_py.task.negation import negation_task

        source, late = Input(BOOLEAN), Value(BOOLEAN, False)
        reactive_key = "evidence", ("directed", ()), "not"
        consumed = []

        def match(request):
            cursor = request.index("late-cut", lambda: [0])
            operands = request.bank_operands(BOOLEAN, cursor[0], cursor[0] + request.work_limit)
            cursor[0] += len(operands)
            for operand in operands:
                consumed.append(type(operand.structure))
                if operand.structure is late:
                    yield Discovery(hypotheses=(Hypothesis(
                        Application("not", (source,), BOOLEAN), request.hypothesis.context),))

        class Controlled(RCA):
            def investigate(self, investigation):
                if investigation.evidence_method is not None:
                    yield from super().investigate(investigation)
                elif investigation.purpose == "explore":
                    while not (reactive_key in self.agenda.entries and self.agenda.entries[reactive_key].resolved):
                        yield Discovery()
                    requirement = self.derive_requirement(Context(0), self.task.fit.scope)
                    yield from self.complete(Hypothesis(late), requirement)
                else:
                    yield from repeat(Discovery())

        plugin = replace(boolean, definitions=(replace(boolean.definitions[0], on_evidence=match, propose=None),))
        engine = Controlled(replace(negation_task(Budget(work=30)), language=(plugin,)))
        state = engine.run()
        self.assertEqual(consumed, [Input, Value])
        self.assertTrue(engine.task.objective.satisfied(state.rank))
        self.assertEqual(state.contributions[-1][0], reactive_key)
        self.assertFalse(engine.agenda.entries[("directed", ())].resolved)

    def test_later_operand_completes_repeated_slot_after_commit(self):
        x = Input(REAL)
        slot = Slot(7, REAL, 'operand')
        partial = Application('mul', (slot, slot), REAL)
        task = squaring_task()
        task = replace(task, language=(replace(real, definitions=real.definitions[:1]),),
            fit=replace(task.fit, targets=task.fit.inputs**4),
            verification=replace(task.verification, targets=task.verification.inputs**4),
            budget=Budget(work=40))
        class SeedDependency(RCA):
            def initialize(self):
                state = super().initialize()
                self.state = state
                requirement = self.derive_requirement(Context(0), task.fit.scope)
                self.defer(Hypothesis(partial, Context(0)), requirement)
                return state
        class DependencyOnlyAfterSeed(LearningPolicies):
            def investigations(self, state, task):
                for key, investigation in super().investigations(state, task):
                    if ((key == 'ordinary' and state.frontier.revision <= 1)
                            or isinstance(investigation.subject, Hypothesis)):
                        yield key, investigation
        engine = SeedDependency(task, policies=DependencyOnlyAfterSeed())
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertGreaterEqual(state.revision, 1)
        self.assertTrue(any(item.services for key, item in engine.agenda.entries.items()
                            if isinstance(key, tuple) and key[0] == 'pending'))
        np.testing.assert_allclose(engine.observe(state.program, task.verification.scope).values,
                                   task.verification.targets)

    def test_duplicate_dependency_and_irrelevant_growth(self):
        task = replace(squaring_task(), budget=Budget(work=0))
        engine = RCA(task)
        engine.run()
        requirement = task.objective.requirement(task.fit, REAL)
        hypothesis = Hypothesis(Application('mul', (Slot(0, REAL, 'operand'), Input(REAL)), REAL))
        engine.defer(hypothesis, requirement)
        engine.defer(hypothesis, requirement)
        self.assertEqual(len(engine.state.pending), 1)
        offers = dict(engine.policies.investigations(engine.state, task))
        key = next(key for key in offers if isinstance(key, tuple) and key[0] == 'pending')
        engine.state.language.revision += 1
        self.assertEqual(offers[key].revision, dict(engine.policies.investigations(engine.state, task))[key].revision)

    def test_pending_bindings_continue_after_their_own_commit(self):
        from v9_py.src.representation import Value
        task = squaring_task()
        x = Input(REAL)
        square = Application('mul', (x, x), REAL)
        partial = Application('mul', (Slot(0, REAL, 'operand'), Slot(0, REAL, 'operand')), REAL)
        task = replace(task, initial_program=Value(REAL, 0.), budget=Budget(work=12),
            fit=replace(task.fit, targets=task.fit.inputs**4),
            verification=replace(task.verification, targets=task.verification.inputs**4))
        class Seed(RCA):
            def initialize(self):
                state = super().initialize()
                self.state = state
                state.frontier.remember(square)
                self.defer(Hypothesis(partial, Context(0)), task.objective.requirement(task.fit, REAL))
                return state
        class PendingOnly(LearningPolicies):
            def investigations(self, state, task):
                return ((key, investigation) for key, investigation in super().investigations(state, task)
                        if isinstance(investigation.subject, Hypothesis))
        engine = Seed(task, policies=PendingOnly())
        state = engine.run()
        self.assertEqual(state.revision, 2)
        self.assertTrue(task.objective.satisfied(state.rank))

    def test_boolean_partner_request_uses_a_later_discovery(self):
        from v9_py.src.primitives.boolean import BOOLEAN, boolean, xor_matches
        from v9_py.src.representation import Value
        from v9_py.task.negation import negation_task
        task = negation_task(Budget(work=30))
        task = replace(task, language=(replace(boolean, definitions=(boolean.definitions[2],)),))
        class Seed(RCA):
            def investigate(self, investigation):
                if investigation.purpose == 'explore':
                    context = Context(self.state.revision)
                    requirement = self.derive_requirement(context, task.fit.scope)
                    request = self.request(requirement, Hypothesis(self.state.program, context))
                    for discovery in xor_matches(request):
                        yield from self.completed(discovery, requirement)
                    yield from self.complete(Hypothesis(Value(BOOLEAN, True)), requirement)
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
        self.assertEqual(state.program.definition, 'xor')
        self.assertTrue(any(pending.hypothesis.requirements for pending in state.pending.values()))
