from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.objectives.exact_boolean import ExactBooleanRequirement
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.boolean import BOOLEAN, boolean, logical_on_evidence, xor_on_evidence
from v9_py.src.primitives.integer import INTEGER, select_on_evidence
from v9_py.src.representation import (
    Application, Behavior, Context, Discovery, Hypothesis, Input, Investigation,
    ObservationScope, ProgramModification, Value,
)
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task
from v9_py.task.squaring import squaring_task
from v9_py.tasks.__main__ import declare_task
from v9_py.tests.test_src_indexed_completion import task_for


class LifecycleProgressTests(TestCase):
    def test_masked_conjunction_probes_late_operand_and_skips_impossible_anchor(self):
        engine = RCA(task_for(lambda x: x[:, 0], 0))
        engine.run()
        engine.budget.limits = Budget(work=100)
        scope = engine.task.fit.scope
        target = np.array([True, False, False])
        operands = [Behavior(Application(name, (), BOOLEAN), scope, np.asarray(values, dtype=bool))
                    for name, values in (("impossible", (0, 1, 1)), ("left", (1, 1, 0)), ("right", (1, 0, 1)))]
        bank = operands[:2]
        request = engine.request(engine.derive_requirement(Context(0), scope))
        request = replace(request, size=3, requirement=ExactBooleanRequirement(scope, target),
            hypothesis=Hypothesis(Value(BOOLEAN, False), Context(0)),
            bank_operands=lambda kind, start, stop: tuple(bank[start:stop]))
        first = list(logical_on_evidence(request, "both"))
        self.assertEqual(sum(len(d.hypotheses) for d in first), 0)
        bank.append(operands[-1])
        second = list(logical_on_evidence(request, "both"))
        results = {tuple(arg.definition for arg in h.structure.arguments)
                   for d in second for h in d.hypotheses}
        self.assertEqual(results, {("left", "right"), ("right", "left")})
        self.assertEqual(list(logical_on_evidence(request, "both")), [])

    def test_product_targets_are_independent_and_queued_edits_rebase(self):
        x = np.arange(20, dtype=np.int32).reshape(10, 2)
        splits = (x,)*4
        rows = tuple((name, splits, (np.full(len(x), value, dtype=np.int32),)*4, "int", index)
                     for index, (name, value) in enumerate((("a", 2), ("b", 3))))
        task = replace(declare_task(rows, 1.), budget=Budget(work=30))

        class OnePublication(LearningPolicies):
            def investigations(self, state, task):
                yield "publication", Investigation("prepare", "publication")

        class Publish(RCA):
            def investigate(self, investigation):
                for i, value in enumerate((2, 3)):
                    context = Context(0, (i,))
                    requirement = self.derive_requirement(context, task.fit.scope)
                    np.testing.assert_array_equal(requirement.specialization.requirement.target, task.fit.targets[i])
                    change = ProgramModification(context, Value(INTEGER, value))
                    yield Discovery(modifications=(change,))

        engine = Publish(task, policies=OnePublication(service_width=2, observation_rows=4))
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertEqual(state.revision, 2)

    def test_staged_verification_finishes_one_candidate_in_one_service(self):
        task = replace(squaring_task(), budget=Budget(work=2))
        engine = RCA(task, policies=LearningPolicies(observation_rows=8))
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertEqual(engine.agenda.entries["verify"].services, 1)
        self.assertEqual(engine.agenda.entries["verify"].expenditure, 8)

    def test_additive_pair_evidence_is_shared_across_requirements_and_revisions(self):
        engine = RCA(task_for(lambda x: x[:, 0], 0))
        engine.run()
        engine.budget.limits = Budget(work=100)
        scope = engine.task.fit.scope
        method = engine.state.language.definition("int.sub").on_evidence
        values = np.random.default_rng(713).integers(-1000, 1000, size=(6, 16), dtype=np.int32)
        terms = [Value(INTEGER, i + 42) for i in range(len(values))]
        bank = [Behavior(term, scope, row) for term, row in zip(terms, values, strict=True)]
        visible = bank[:4]
        first_target = values[0] + values[1] - values[2] - values[3]
        late_target = values[4] + values[5] - values[0] - values[1]

        def request(target, context, scope=scope):
            req = engine.derive_requirement(Context(0), engine.task.fit.scope)
            return replace(engine.request(req), requirement=replace(req, target=target, scope=scope),
                hypothesis=Hypothesis(Value(INTEGER, 0), context),
                index=lambda key, factory: engine.index(scope, key, factory),
                size=len(target), work_limit=2,
                bank_operands=lambda kind, start, stop: visible[start:stop])

        def event_value(event):
            if event.hypotheses:
                left, right = event.hypotheses[0].structure.arguments
                return sum(values[terms.index(arg)] for arg in left.arguments) - sum(
                           values[terms.index(arg)] for arg in right.arguments)

        first = method(request(first_target, Context(0, (0,))))
        second = method(request(late_target, Context(0, (1,))))

        for _ in range(2):
            self.assertFalse(next(first).hypotheses)
            self.assertFalse(next(second).hypotheses)
        ready = next(first)
        np.testing.assert_array_equal(event_value(ready), first_target)
        self.assertGreater(ready.work, 1)
        pairs, = (index[0] for (stored_scope, _, key), index in engine._indexes.items()
                  if stored_scope == scope and key[0] == "additive-pairs")
        self.assertEqual(len(pairs.values), 9)
        self.assertFalse(next(second).hypotheses)
        self.assertEqual(len(pairs.values), 10)
        before = tuple(pairs.values)
        visible.extend(bank[4:])
        match = next(event for event in second if event.hypotheses)
        np.testing.assert_array_equal(event_value(match), late_target)
        self.assertGreater(match.work, 1)
        self.assertLessEqual(len(pairs.values), 21)
        self.assertGreater(len(pairs.values), len(before))
        self.assertEqual(tuple(pairs.values[:len(before)]), before)

        # A new target gets the same pair facts and independent probes. A
        # revision change with the same target does not replay completed work.
        revision = method(request(first_target, Context(1, (0,))))
        self.assertFalse(next(revision).hypotheses)
        separate = ObservationScope(scope.partition, tuple(reversed(range(len(first_target)))))
        next(method(request(first_target, Context(1, (0,)), separate)))
        pair_indexes = [(stored_scope, index[0]) for (stored_scope, _, key), index in engine._indexes.items()
                        if key[0] == "additive-pairs"]
        self.assertEqual([stored_scope for stored_scope, _ in pair_indexes], [scope, separate])
        self.assertIsNot(pair_indexes[0][1], pair_indexes[1][1])

    def test_completed_bank_match_is_published_and_charged_in_the_same_service(self):
        callbacks = []

        def match(request):
            callbacks.append("match")
            term = Application("not", (Input(BOOLEAN),), BOOLEAN)
            yield Discovery(hypotheses=(Hypothesis(term, request.hypothesis.context),), work=17)

        class OneMatcher(LearningPolicies):
            def investigations(self, state, task):
                yield "matching", Investigation("complete", Context(state.revision), evidence_method="not")

        class Trace(RCA):
            def enqueue_verification(self, change, evidence, history, source):
                callbacks.append(("publication", self.agenda.services))
                return super().enqueue_verification(change, evidence, history, source)

        primitive = replace(boolean.definitions[0], on_evidence=match)
        plugin = replace(boolean, definitions=(primitive,))
        task = replace(negation_task(Budget(work=2)), language=(plugin,))
        engine = Trace(task, policies=OneMatcher())
        state = engine.run()
        self.assertEqual(callbacks, ["match", ("publication", 0)])
        self.assertEqual(engine.agenda.entries["matching"].services, 1)
        self.assertEqual(engine.agenda.entries["matching"].expenditure, 17)
        self.assertTrue(task.objective.satisfied(state.rank))

    def test_live_bank_projection_is_scoped_to_the_observation_source(self):
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        engine.run()
        engine.budget.limits = Budget(work=100)
        source = engine.task.fit
        requirement = engine.derive_requirement(Context(0), source.scope)
        old = engine.request(requirement, bank=True)
        term = Value(engine.task.output_type, 2.)
        engine.state.frontier.remember(term)
        self.assertEqual(old.bank_operands(term.type, 1, 2)[0].structure, term)
        index = old.index("scoped", object)
        engine.task = replace(engine.task, fit=replace(source, inputs=source.inputs + 1))
        new = engine.request(engine.derive_requirement(Context(0), source.scope), bank=True)
        self.assertFalse(old.available())
        self.assertFalse(old.bank_operands(term.type, 0, 2))
        self.assertIs(old.index("scoped", object), index)
        self.assertIsNot(new.index("scoped", object), index)

    def test_xor_pair_recipes_are_shared_and_late_signatures_are_visible(self):
        engine = RCA(task_for(lambda x: x[:, 0], 0))
        engine.run()
        engine.budget.limits = Budget(work=100)
        scope = engine.task.fit.scope
        values = np.random.default_rng(1709).integers(0, 2, (5, 41), dtype=bool)
        terms = [Application(f"bit{i}", (), BOOLEAN) for i in range(len(values))]
        operands = [Behavior(term, scope, row) for term, row in zip(terms, values, strict=True)]
        bank = operands[:4]
        base = engine.request(engine.derive_requirement(Context(0), scope))

        def match(rows, path):
            target = np.logical_xor.reduce(values[rows], axis=0)
            request = replace(base, size=len(target), work_limit=4,
                requirement=ExactBooleanRequirement(scope, target),
                hypothesis=Hypothesis(Value(BOOLEAN, False), Context(0, path)),
                bank_operands=lambda kind, start, stop: bank[start:stop])
            return xor_on_evidence(request)

        first = match([0, 1, 2, 3], (0,))
        later = match([0, 1, 2, 4], (1,))
        hit = next(first)
        self.assertTrue(hit.hypotheses)
        self.assertGreater(hit.work, 1)
        self.assertFalse(next(later).hypotheses)
        pairs, = (index[3] for (_, _, key), index in engine._indexes.items() if key[0] == "xor-evidence")
        self.assertEqual(len(pairs.values), 10)

        bank.append(operands[-1])
        hit = next(later)
        self.assertTrue(hit.hypotheses)
        self.assertGreater(hit.work, 1)
        leaves = [child for pair in hit.hypotheses[0].structure.arguments for child in pair.arguments]
        self.assertCountEqual(leaves, [terms[i] for i in (0, 1, 2, 4)])
        self.assertEqual(len(pairs.values), 15)

    def test_shared_route_checks_preserve_all_matching_branch_structures(self):
        engine = RCA(task_for(lambda x: np.maximum(x[:, 0], x[:, 1]), 0))
        engine.run()
        engine.budget.limits = Budget(work=100)
        task = engine.task
        source = Input(task.input_type)
        left, right = (Application("seq2.read", (source, Value(INTEGER, i)), INTEGER) for i in (0, 1))
        gate = Application("int.lt", (left, right), BOOLEAN)
        alias = Application("int.add", (right, Value(INTEGER, 0)), INTEGER)
        for operand in (left, right, gate):
            engine.observe(operand, task.fit.scope)
        context = Context(0)
        requirement = engine.derive_requirement(context, task.fit.scope)
        request = engine.request(requirement, Hypothesis(engine.state.program, context), bank=True)
        results = select_on_evidence(request)
        first = next(results)
        self.assertTrue(first.hypotheses)
        self.assertGreater(first.work, 1)
        engine.observe(alias, task.fit.scope)
        proposed = {h.structure.arguments for result in results for h in result.hypotheses}
        self.assertIn((gate, alias, left), proposed)
        self.assertEqual(first.hypotheses[0].structure.arguments, (gate, right, left))

    def test_moving_a_provider_preserves_raw_evidence_and_revises_contextual_work(self):
        x = np.arange(20, dtype=np.int32).reshape(10, 2)
        rows = tuple((name, (x,)*4, (x[:, 0],)*4, "int", i) for i, name in enumerate(("a", "b")))
        task = replace(declare_task(rows, 1.), budget=Budget(work=0))

        class MovingSite(LearningPolicies):
            path = (0,)

            def investigations(self, state, task):
                yield "site", Investigation("complete", Context(state.revision, self.path))

        policy = MovingSite()
        engine = RCA(task, policies=policy)
        engine.run()
        engine.budget.limits = Budget(work=20)
        engine.agenda.refresh(engine.investigation_offers())
        key = ("evidence", "site", "int.sub")
        before = engine.work_identity(engine.agenda.entries[key])
        first = engine.index(task.fit.scope, "raw", object)
        policy.path = (1,)
        engine.agenda.refresh(engine.investigation_offers())
        self.assertEqual(engine.agenda.entries[key].investigation.subject.path, (1,))
        self.assertNotEqual(engine.work_identity(engine.agenda.entries[key]), before)
        self.assertIs(engine.index(task.fit.scope, "raw", object), first)
