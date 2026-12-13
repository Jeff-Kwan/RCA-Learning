from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.plugins import Argument, Definition
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.boolean import BOOLEAN, boolean, complementary_matches
from v9_py.src.primitives.real import REAL, real, real_choice
from v9_py.src.representation import Application, Assessment, Discovery, Hypothesis, Input, Slot, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task
from v9_py.task.squaring import squaring_task
from v9_py.tests.test_src_structure import mul


class ContextTests(TestCase):
    def test_scope_dependent_branch_ranks_by_actual_substitution(self):
        task = squaring_task()
        observations = replace(task.fit, inputs=np.array([-2., -1., 1., 3.]), targets=np.zeros(4))
        positive = Definition("positive", (Argument(REAL),), BOOLEAN,
                              execute=lambda call: call.argument(0).values > 0, row_local=True)
        def centered(call):
            x = call.argument(0).values
            return x - x.mean()

        center = Definition("center", (Argument(REAL),), REAL, execute=centered)
        plugin = replace(real, definitions=(positive, center))
        c = Computation(Language.assemble((plugin, boolean, real_choice)), REAL)
        x = Input(REAL)
        root = Application("choose_real", (Application("positive", (x,), BOOLEAN), x, Value(REAL, 0.)), REAL)
        trial = Application("center", (x,), REAL)
        requirement = task.objective.requirement(observations, REAL)
        local = c.derive_requirement(root, (1,), requirement, observations)
        behavior = c.evaluate(trial, observations)
        actual = c.evaluate(c.substitute(root, (1,), trial), observations)
        np.testing.assert_array_equal(local.loss_of(behavior), requirement.loss(actual.values))
        self.assertNotEqual(local.priority_rank(behavior), local.rank(local.loss(behavior.values), 0., 0.))

    def test_unattached_enumeration_needs_no_predictive_requirement(self):
        task = squaring_task()
        def fit(request):
            self.fail("Fitting received no mathematical demand")
        definition = Definition("literal", (Argument(REAL, "parameter"),), REAL,
            execute=lambda call: np.full(call.size, call.argument(0).value), complete=fit,
            enumerate_arguments=lambda position, known, kind: (Value(REAL, 2.),))
        task = replace(task, language=(replace(real, definitions=(definition,)),), budget=Budget(work=0))
        engine = RCA(task)
        engine.run()
        engine.budget.limits = Budget(work=1)
        term = Application("literal", (Slot(0, REAL, "parameter"),), REAL)
        result, = engine.complete(Hypothesis(term))
        self.assertFalse(result.modifications)
        np.testing.assert_array_equal(result.evidence[0].values, np.full(64, 2.))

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

    def test_batch_applicability_is_cached_and_optional_for_boolean_docking(self):
        template = negation_task()
        checked, called = [], []

        def skip(input_type, root, path):
            self.assertEqual(input_type, BOOLEAN)
            self.assertEqual(root.output_type, REAL)
            self.assertEqual(tuple((definition.name, index) for definition, index in path), (("choose_real", 0),))
            checked.append(root)
            return False

        def skipped(request):
            self.fail("A provider that proved inapplicability received service")

        def match(request):
            called.append(request)
            return next(complementary_matches(replace(request, index=None)), None)

        negate = replace(boolean.definitions[0], propose=None, propose_batch=match)
        dormant = replace(negate, name="dormant", propose_batch=skipped, can_propose_batch=skip)
        uncertain = replace(negate, name="uncertain", propose_batch=lambda request: Discovery(),
                            can_propose_batch=lambda *args: None)
        gates = replace(boolean, definitions=(dormant, negate, uncertain))
        root = Application("choose_real", (Input(BOOLEAN), Value(REAL, 1.), Value(REAL, 0.)), REAL)
        task = replace(squaring_task(), input_type=BOOLEAN, initial_program=root,
                       fit=replace(template.fit, targets=template.fit.targets.astype(float) + .01),
                       verification=replace(template.verification,
                                            targets=template.verification.targets.astype(float) - .01),
                       language=(gates, replace(real, definitions=()), real_choice), budget=Budget(work=20))

        class GateOnly(LearningPolicies):
            def investigations(self, state, task):
                return ((key, work) for key, work in super().investigations(state, task)
                        if work.purpose == "complete" and work.subject.path == (0,))

        engine = RCA(task, policies=GateOnly())
        state = engine.run()
        self.assertTrue(called)
        self.assertEqual(state.program.arguments[0].definition, "not")
        self.assertTrue(any(isinstance(item, Assessment) and item.root is state.program
                            and item.scope == task.verification.scope for item in state.evidence))
        self.assertEqual(len(checked), 1)
        offers = dict(engine.investigation_offers())
        key = ("propose", "contextual")
        self.assertEqual([key], [offered for offered in offers if offered[0] == "propose"])
        site, = offers[key].subject
        self.assertEqual([item.name for item in engine._site_offers[site.subject][1]],
                         ["not", "uncertain"])
        self.assertIs(site, dict(engine.investigation_offers())[key].subject[0])
        engine.task = replace(task, fit=replace(task.fit))
        self.assertNotEqual(offers[key].revision, dict(engine.investigation_offers())[key].revision)
        self.assertEqual(len(checked), 3)
