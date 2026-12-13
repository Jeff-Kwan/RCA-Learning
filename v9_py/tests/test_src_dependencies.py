from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.plugins import Argument, Definition, PrimitivePlugin
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.real import REAL, real
from v9_py.src.representation import Application, Context, Discovery, Hypothesis, Input, ObservationScope, Slot, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task


class PendingOnly(LearningPolicies):
    def investigations(self, state, task):
        return ((key, investigation) for key, investigation in super().investigations(state, task)
                if isinstance(investigation.subject, Hypothesis))


class DependencyTests(TestCase):
    def test_operand_demand_fits_a_template_of_a_different_output_type(self):
        from v9_py.src.objectives.exact_boolean import ExactBoolean
        from v9_py.src.objectives.squared_error import SquaredErrorRequirement
        from v9_py.src.primitives.boolean import BOOLEAN, boolean

        real_fitter = replace(real.definitions[1], propose=None)
        positive = Definition("positive", (Argument(REAL),), BOOLEAN,
            execute=lambda call: call.argument(0).values > 0, row_local=True)
        language = (replace(real, definitions=(real_fitter,)),
                    replace(boolean, definitions=(positive,)))
        task = squaring_task()
        x = np.array([-1., -.25, .25, 1.])
        v = np.array([-.75, -.125, .125, .75])
        fit = replace(task.fit, inputs=x, targets=2*x + 1 > 0)
        verification = replace(task.verification, inputs=v, targets=2*v + 1 > 0)
        task = replace(task, language=language, output_type=BOOLEAN, target_type=BOOLEAN, fit=fit,
                       verification=verification, objective=ExactBoolean(), budget=Budget(work=12),
                       initial_program=Application("positive", (Input(REAL),), BOOLEAN))

        class Seed(RCA):
            def initialize(self):
                self.state = state = super().initialize()
                sketch = Application("positive", (Slot(0, REAL, "operand"),), BOOLEAN)
                demand = SquaredErrorRequirement(fit.scope, 2*x + 1)
                self.defer(Hypothesis(sketch, Context(0), ((0, demand),)),
                           self.derive_requirement(Context(0), fit.scope))
                return state

        engine = Seed(task, policies=PendingOnly())
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertEqual(state.program.arguments[0].definition, "affine")
        self.assertFalse(state.frontier.recipes)

    def test_inadmissible_deferred_binding_is_charged_and_later_binding_commits(self):
        slot = Slot(0, REAL, "operand")
        partial = Application("constant_plus_one", (slot,), REAL)

        def admissible(arguments):
            return isinstance(arguments[0], Value)

        definition = Definition("constant_plus_one", (Argument(REAL),), REAL,
            execute=lambda call: np.full(call.size, call.argument(0).value + 1.),
            admissible=admissible)
        task = squaring_task()
        task = replace(task, language=(real, PrimitivePlugin("restricted", definitions=(definition,))),
            fit=replace(task.fit, targets=np.full(64, 3.)),
            verification=replace(task.verification, targets=np.full(64, 3.)),
            budget=Budget(work=8))

        class Seed(RCA):
            def initialize(self):
                self.state = state = super().initialize()
                state.frontier.remember(Value(REAL, 2.))
                self.defer(Hypothesis(partial, Context(0)), self.derive_requirement(Context(0), task.fit.scope))
                return state

        engine = Seed(task, policies=PendingOnly())
        state = engine.run()
        self.assertEqual(state.program.definition, "constant_plus_one")
        self.assertTrue(task.objective.satisfied(state.rank))
        pending, = state.pending.values()
        self.assertEqual(len(pending.attempted), 2)
        service, = (entry for key, entry in engine.agenda.entries.items()
                    if isinstance(key, tuple) and key[0] == "pending")
        self.assertEqual(service.expenditure, 2)

        def broken(arguments):
            raise ValueError("plugin failure")

        broken_plugin = PrimitivePlugin("restricted", definitions=(replace(definition, admissible=broken),))
        with self.assertRaisesRegex(ValueError, "plugin failure"):
            Seed(replace(task, language=(real, broken_plugin)), policies=PendingOnly()).run()

    def test_distinct_operand_demands_are_both_investigated(self):
        seen = []
        slot = Slot(0, REAL, "operand")
        partial = Application("mul", (slot, slot), REAL)

        def propose(request):
            wanted = float(request.requirement.target[0])
            seen.append(wanted)
            yield Discovery(hypotheses=(Hypothesis(Value(REAL, wanted)),))

        def admissible(arguments):
            return all(isinstance(argument, Value) for argument in arguments)

        plugin = replace(real, definitions=(replace(real.definitions[0], propose=propose, admissible=admissible),))
        task = replace(squaring_task(), language=(plugin,), budget=Budget(work=8))
        first, second = (task.objective.requirement(replace(task.fit, targets=np.full(64, value)), REAL)
                         for value in (2., 3.))

        class Seed(RCA):
            def initialize(self):
                self.state = state = super().initialize()
                requirement = self.derive_requirement(Context(0), task.fit.scope)
                for demand in (first, first, second):
                    self.defer(Hypothesis(partial, requirements=((0, demand),)), requirement)
                return state

        engine = Seed(task, policies=PendingOnly())
        state = engine.run()
        self.assertEqual(len(state.pending), 2)
        self.assertEqual(set(seen), {2., 3.})
        self.assertTrue(all(item.services for key, item in engine.agenda.entries.items()
                            if isinstance(key, tuple) and key[0] == "pending"))
        changed = replace(task, fit=replace(task.fit, inputs=task.fit.inputs.copy()))
        self.assertEqual(list(engine.policies.investigations(state, changed)), [])

    def test_boolean_demands_deduplicate_only_when_losses_and_scope_match(self):
        from v9_py.src.primitives.boolean import BOOLEAN, BooleanLossRequirement
        from v9_py.task.negation import negation_task

        task = negation_task(Budget(work=0))
        engine = RCA(task)
        engine.run()
        parent = task.objective.requirement(task.fit, BOOLEAN)
        slot = Slot(0, BOOLEAN, "operand")
        partial = Application("xor", (Input(BOOLEAN), slot), BOOLEAN)
        loss = np.zeros(len(task.fit.inputs))
        demand = BooleanLossRequirement(task.fit.scope, loss, np.ones_like(loss))
        equivalent = replace(demand, false_loss=loss.copy())
        different = replace(demand, true_loss=loss)
        reversed_rows = ObservationScope(task.fit.scope.partition, tuple(reversed(range(len(loss)))))
        routed = replace(demand, scope=reversed_rows)
        for requirement in (demand, equivalent, different, routed):
            engine.defer(Hypothesis(partial, requirements=((0, requirement),)), parent)
        self.assertEqual(len(engine.state.pending), 3)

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
                        yield from self.resolve_results((discovery,), requirement)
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
