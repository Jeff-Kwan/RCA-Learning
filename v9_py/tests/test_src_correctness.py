from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.objectives.squared_error import SquaredErrorRequirement
from v9_py.src.plugins import Argument, Definition, PrimitivePlugin
from v9_py.src.primitives.boolean import BOOLEAN, boolean
from v9_py.src.primitives.real import REAL, real
from v9_py.src.representation import Application, Input, ObservationScope, Observations, Pullback, Slot, Value
from v9_py.src.representation import Assessment, Behavior, Context, Discovery, Hypothesis, Investigation, RequirementEvidence, Witness
from v9_py.src.objectives.exact_boolean import ExactBoolean
from v9_py.src.policies import LearningPolicies
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.costs import StructuralCosts
from v9_py.task.squaring import squaring_task
from v9_py.tests.test_src_reconstruction import ReconstructionOnly
from v9_py.tests.test_src_structure import mul


class RoutedExecutionTests(TestCase):
    def test_repeated_subset_evaluation_does_not_retain_temporary_observations(self):
        computation = Computation(Language.assemble((real,)), REAL)
        source = Observations(ObservationScope("fit"), np.arange(4, dtype=float), None)
        scope = ObservationScope("fit", (3, 1))
        term = Input(REAL)
        for _ in range(20):
            behavior = computation.evaluate(term, source, scope)
            self.assertEqual(behavior.scope, scope)
            np.testing.assert_array_equal(behavior.values, [3., 1.])
        self.assertEqual(len(computation._sizes), 1)
        other = Observations(source.scope, np.arange(10, 15, dtype=float), None)
        np.testing.assert_array_equal(computation.evaluate(term, other, scope).values, [13., 11.])
        self.assertEqual(len(computation._sizes), 2)
        with self.assertRaises(ValueError):
            computation.evaluate(term, source, ObservationScope("fit", (4,)))

    def setUp(self):
        self.visits = []

        def values(invocation, index, scope=None):
            result = invocation.argument(index, scope)
            size = invocation.size if scope is None else len(scope.rows)
            return np.full(size, result.value) if isinstance(result, Value) else result.values

        def route(invocation):
            gate = values(invocation, 0)
            output = np.empty(invocation.size)
            for flag, index in ((True, 1), (False, 2)):
                positions = np.flatnonzero(gate == flag)[::-1]
                if len(positions):
                    output[positions] = values(invocation, index, invocation.subset(positions))
            return output

        def logarithm(invocation):
            x = values(invocation, 0)
            if np.any(x <= 0):
                raise ValueError("log needs positive inputs on its active route")
            self.visits.append(invocation.scope)
            return np.log(x)

        declarations = PrimitivePlugin("routes", definitions=(
            Definition("positive", (Argument(REAL),), BOOLEAN, execute=lambda call: values(call, 0) > 0),
            Definition("negative", (Argument(REAL),), REAL, execute=lambda call: -values(call, 0)),
            Definition("log", (Argument(REAL),), REAL, execute=logarithm),
            Definition("route", (Argument(BOOLEAN), Argument(REAL), Argument(REAL)), REAL, execute=route),
        ))
        self.language = Language.assemble((real, boolean, declarations))
        self.c = Computation(self.language, REAL)
        formals = (Slot(0, BOOLEAN, "operand"), Slot(1, REAL, "operand"), Slot(2, REAL, "operand"))
        inner = Definition("inner", declarations.definitions[-1].inputs, REAL,
                           schema=Application("route", formals, REAL))
        self.language.retain(inner)
        self.language.retain(Definition("outer", inner.inputs, REAL, schema=Application("inner", (
            formals[0], Application("inner", formals, REAL), formals[2]), REAL)))
        x = Input(REAL)
        self.root = Application("outer", (Application("positive", (x,), BOOLEAN),
            Application("log", (x,), REAL),
            Application("log", (Application("negative", (x,), REAL),), REAL)), REAL)
        self.obs = Observations(ObservationScope("routes", (11, 4, 29, 8)),
                                np.array([-2., 3., -5., 7.]), np.zeros(4))

    def test_nested_schema_arguments_are_lazy_and_rows_keep_their_identity(self):
        actual = self.c.evaluate(self.root, self.obs)
        np.testing.assert_allclose(actual.values, np.log(abs(self.obs.inputs)))
        self.assertTrue(all(scope.partition == "routes" for scope in self.visits))
        self.assertEqual({row for scope in self.visits for row in scope.rows}, {11, 4, 29, 8})
        np.testing.assert_array_equal(actual.values,
                                      self.c.evaluate(self.c.instantiate(self.root), self.obs).values)
        selected = self.c.evaluate(self.root, self.obs, ObservationScope("routes", (8, 11)))
        np.testing.assert_allclose(selected.values, np.log([7., 2.]))

    def test_contextual_overrides_follow_nested_bindings_and_routes(self):
        requirement = SquaredErrorRequirement(self.obs.scope, self.obs.targets)
        cache = {}
        local = self.c.derive_requirement(self.root, (1,), requirement, self.obs, cache=cache)
        replacements = np.array([101., 102., 103., 104.])
        np.testing.assert_allclose(local.loss(replacements),
                                   np.array([np.log(2), 102., np.log(5), 104.])**2)
        self.assertTrue(self.visits)
        self.visits.clear()
        np.testing.assert_allclose(local.loss(replacements + 1),
                                   np.array([np.log(2), 103., np.log(5), 105.])**2)
        self.assertEqual(self.visits, [])

        gate = self.c.derive_requirement(self.root, (0,), requirement, self.obs, cache=cache)
        with self.assertRaisesRegex(ValueError, "active route"):
            gate.loss(np.zeros(4, dtype=bool))
        with self.assertRaisesRegex(ValueError, "scope"):
            self.c.derive_requirement(self.root, (1,), replace(requirement, scope=ObservationScope("wrong")), self.obs)

    def test_execution_cache_isolated_from_schema_bindings_routing_and_overrides(self):
        cache = {}
        original = self.c.evaluate(self.root, self.obs, cache=cache)
        selected = self.c.evaluate(self.root, self.obs, ObservationScope('routes', (8, 11)), cache=cache)
        np.testing.assert_allclose(selected.values, np.log([7., 2.]))
        modified = self.c.substitute(self.root, (1,), Value(REAL, 10.))
        np.testing.assert_allclose(self.c.evaluate(modified, self.obs, cache=cache).values,
                                  [np.log(2.), 10., np.log(5.), 10.])
        override = Behavior(self.root.arguments[1], self.obs.scope, np.array([101., 102., 103., 104.]))
        replayed = self.c._evaluate(self.root, self.obs, 4, {(1,): override}, cache=cache)
        np.testing.assert_allclose(replayed.values, [np.log(2.), 102., np.log(5.), 104.])
        self.assertIs(self.c.evaluate(self.root, self.obs, cache=cache), original)
        with self.assertRaises(ValueError):
            self.c.evaluate(self.root, self.obs, ObservationScope('routes', (99,)), cache=cache)

    def test_contextual_completion_does_not_require_inactive_rows_to_execute(self):
        task = replace(squaring_task(), initial_program=self.root, language=(), inherited_language=self.language,
                       fit=self.obs, verification=replace(self.obs, scope=ObservationScope("verify", self.obs.scope.rows)),
                       budget=Budget(work=10))
        engine = RCA(task)
        # Only initialization is needed to isolate a local completion without changing P.
        from v9_py.src.scheduler import RunBudget
        engine.budget = RunBudget(task.budget)
        from v9_py.src.workflow import BehaviorCache
        engine._behaviors, engine._requirements, engine._unavailable_behaviors = BehaviorCache(), {}, set()
        engine._requirement_objective = task.objective
        engine.state = engine.initialize()
        context = Context(0, (1,))
        requirement = engine.derive_requirement(context, task.fit.scope)
        discovery, = engine.complete(Hypothesis(self.root.arguments[1], context), requirement)
        self.assertTrue(discovery.modifications)
        self.assertEqual(discovery.evidence[0].scope, task.fit.scope)
        np.testing.assert_allclose(discovery.evidence[0].values, np.log(abs(self.obs.inputs)))
        self.assertEqual(len(tuple(engine.verify(discovery))), 1)
        for _ in range(10):
            engine.applicable_evidence(Investigation("complete", context), task.fit.scope)
        self.assertTrue(engine._unavailable_behaviors)

    def test_routed_argument_scope_validation_and_parameter_binding(self):
        def inspect(call):
            self.assertIsInstance(call.argument(1), Value)
            self.assertEqual(call.subset((1, 0)).rows, (4, 11))
            np.testing.assert_array_equal(call.argument(0, call.subset(())).values, [])
            for positions in ((-1,), (2,), (0, 0), (0.5,)):
                with self.assertRaises(ValueError):
                    call.subset(positions)
            with self.assertRaises(ValueError):
                call.argument(0, ObservationScope("other", (11,)))
            with self.assertRaises(ValueError):
                call.argument(0, ObservationScope("routes", (29,)))
            return call.argument(0).values + call.argument(1).value

        primitive = Definition("offset", (Argument(REAL), Argument(REAL, "parameter")), REAL, execute=inspect)
        language = Language.assemble((real, PrimitivePlugin("offset", definitions=(primitive,))))
        language.retain(Definition("offset_schema", primitive.inputs, REAL, schema=Application("offset", (
            Slot(0, REAL, "operand"), Slot(1, REAL, "parameter")), REAL)))
        root = Application("offset_schema", (Input(REAL), Value(REAL, 3.)), REAL)
        c = Computation(language, REAL)
        behavior = c.evaluate(root, self.obs, ObservationScope("routes", (11, 4)))
        np.testing.assert_array_equal(behavior.values, [1., 6.])

    def test_pullback_roles_alignment_and_guarantee_composition(self):
        seen = []
        def pull(requirement, index, known):
            seen.append(known[1])
            return Pullback(requirement, "loss")

        offset = replace(real.definitions[1], pullback=pull)
        identity = lambda call: call.argument(0).values
        wrappers = PrimitivePlugin("wrappers", definitions=(
            Definition("minimizer", (Argument(REAL),), REAL, execute=identity,
                       pullback=lambda req, i, known: Pullback(req, "minimizer")),
            Definition("identity", (Argument(REAL),), REAL, execute=identity,
                       pullback=lambda req, i, known: Pullback(req, "loss")),
        ))
        language = Language.assemble((replace(real, definitions=(offset,)), wrappers))
        c = Computation(language, REAL)
        requirement = SquaredErrorRequirement(self.obs.scope, self.obs.targets)
        affine = Application("affine", (Input(REAL), Value(REAL, 1.), Value(REAL, 0.)), REAL)
        c.derive_requirement(affine, (0,), requirement, self.obs)
        self.assertIsInstance(seen[0], Value)
        with self.assertRaisesRegex(ValueError, "Parameter"):
            c.derive_requirement(affine, (1,), requirement, self.obs)
        root = Application("minimizer", (Application("identity", (Input(REAL),), REAL),), REAL)
        local = c.derive_requirement(root, (0, 0), requirement, self.obs)
        self.assertEqual(local.specialization.guarantee, "surrogate")
        bad = replace(wrappers.definitions[1], name="bad", pullback=lambda req, i, known:
                      Pullback(replace(req, scope=ObservationScope("other")), "loss"))
        broken = Computation(Language.assemble((real, PrimitivePlugin("bad", definitions=(bad,)))), REAL)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            broken.derive_requirement(Application("bad", (Input(REAL),), REAL), (0,), requirement, self.obs)


class CompletionContractTests(TestCase):
    def mixed_engine(self, enumerate_parameters=True):
        self.completions = []
        def complete(request):
            self.completions.append(request.requirement.output_type)
            self.assertEqual(request.requirement.output_type, REAL)
            yield Discovery(hypotheses=(Hypothesis(Value(REAL, 3.), request.hypothesis.context),))

        parameter = Definition("parameter", (Argument(REAL, "parameter"),), REAL,
            execute=lambda call: np.full(call.size, call.argument(0).value), complete=complete,
            enumerate_arguments=(lambda i, known, kind: (Value(REAL, 2.),)) if enumerate_parameters else None)
        positive = Definition("positive", (Argument(REAL),), BOOLEAN,
                              execute=lambda call: call.argument(0).values > 0)
        task = squaring_task()
        task = replace(task, output_type=BOOLEAN, target_type=BOOLEAN, objective=ExactBoolean(),
            language=(replace(real, definitions=()), replace(boolean, definitions=()),
                      PrimitivePlugin("mixed", definitions=(parameter, positive))),
            initial_program=Application("positive", (Input(REAL),), BOOLEAN), budget=Budget(work=1),
            fit=replace(task.fit, targets=task.fit.inputs <= 0),
            verification=replace(task.verification, targets=task.verification.inputs <= 0))
        engine = RCA(task)
        engine.run()
        return engine

    def test_mixed_intermediate_uses_enumeration_without_incompatible_completion(self):
        engine = self.mixed_engine()
        self.assertEqual(self.completions, [])
        intermediate = next(term for term in engine.state.frontier.terms.values()
                            if isinstance(term, Application) and term.definition == "parameter")
        np.testing.assert_array_equal(engine.observe(intermediate, engine.task.fit.scope).values, np.full(64, 2.))
        self.assertEqual(engine.state.revision, 0)

    def test_incompatible_unresolved_intermediate_is_deferred(self):
        engine = self.mixed_engine(enumerate_parameters=False)
        self.assertEqual(self.completions, [])
        deferred = next(h for record in engine.state.evidence if isinstance(record, Discovery)
                        for h in record.hypotheses if engine.computation.unresolved(h.structure))
        self.assertIsNone(deferred.context)
        engine.budget.limits = Budget(work=2)
        requirement = SquaredErrorRequirement(engine.task.fit.scope, np.full(64, 3.))
        completed = tuple(engine.complete(deferred, requirement))
        self.assertEqual(self.completions, [REAL])
        self.assertTrue(any(isinstance(e, Behavior) for record in completed for e in record.evidence))

    def test_new_observations_with_same_scope_do_not_reuse_old_evidence(self):
        engine = RCA(squaring_task())
        state = engine.run()
        context = Context(state.revision)
        old_behavior = engine.observe(Input(REAL), engine.task.fit.scope)
        old_requirement = engine.derive_requirement(context, engine.task.fit.scope)
        engine.task = replace(engine.task, fit=replace(engine.task.fit,
            inputs=engine.task.fit.inputs + 10, targets=engine.task.fit.targets + 20))
        new_behavior = engine.observe(Input(REAL), engine.task.fit.scope)
        new_requirement = engine.derive_requirement(context, engine.task.fit.scope)
        self.assertIsNot(old_behavior, new_behavior)
        self.assertIsNot(old_requirement, new_requirement)
        records = engine.applicable_evidence(Investigation("complete", context), engine.task.fit.scope)
        self.assertFalse(any(e is old_behavior or isinstance(e, RequirementEvidence) and e.requirement is old_requirement
                             for record in records for e in record.evidence))

    def test_reconstruction_replacements_use_the_acquired_region_target(self):
        task = squaring_task()
        language = Language.assemble((replace(real, definitions=real.definitions[:1]),))
        slot = Slot(0, REAL, "operand")
        language.retain(Definition("square", (Argument(REAL),), REAL, schema=mul(slot, slot)))
        root = Application("square", (Input(REAL),), REAL)
        task = replace(task, initial_program=root, language=(), inherited_language=language,
            fit=replace(task.fit, targets=task.fit.inputs),
            verification=replace(task.verification, targets=task.verification.inputs), budget=Budget(work=6))
        engine = RCA(task, policies=ReconstructionOnly())
        state = engine.run()
        self.assertIs(state.program, root)  # Input is a better predictor but does not reconstruct the square.
        local = next(e for record in state.evidence if isinstance(record, Discovery) for e in record.evidence
                     if isinstance(e, RequirementEvidence) and e.behavior is not None)
        self.assertGreater(local.rank, local.incumbent_rank)
        self.assertEqual(local.requirement.scope, task.fit.scope)
        program_values = engine.computation.evaluate(root, task.fit).values
        discrepancy = task.objective.discrepancy(Behavior(root, task.fit.scope, program_values))
        self.assertEqual(local.rank[0], float(discrepancy.loss(local.behavior.values).mean()))
        self.assertFalse(any(isinstance(record, Assessment) for record in state.evidence))

    def test_acquired_schema_can_be_reconstructed_by_ordinary_replace(self):
        task = squaring_task()
        language = Language.assemble((replace(real, definitions=real.definitions[:1]),))
        language.retain(Definition("identity", (Argument(REAL),), REAL,
                                   schema=mul(Slot(0, REAL, "operand"), Value(REAL, 1.))))
        task = replace(task, initial_program=Application("identity", (Input(REAL),), REAL),
            language=(), inherited_language=language, fit=replace(task.fit, targets=task.fit.inputs),
            verification=replace(task.verification, targets=task.verification.inputs), budget=Budget(work=3))
        state = RCA(task, policies=ReconstructionOnly()).run()
        self.assertIsInstance(state.program, Input)
        self.assertEqual(state.rank, (0., 1.))

    def test_reconstruction_requests_do_not_receive_cached_predictive_requirements(self):
        engine = RCA(replace(squaring_task(), budget=Budget(work=10)))
        state = engine.run()
        context = Context(state.revision)
        prediction = engine.derive_requirement(context, engine.task.fit.scope)
        reconstruction = engine.task.objective.discrepancy(engine.observe(state.program, engine.task.fit.scope))
        request = engine.request(reconstruction, Hypothesis(state.program, context))
        records = [e for record in request.evidence for e in record.evidence if isinstance(e, RequirementEvidence)]
        self.assertEqual([e.requirement for e in records], [reconstruction])
        self.assertIsNot(records[0].requirement, prediction)


class CostAndBudgetTests(TestCase):
    def test_parameter_bindings_survive_a_program_commit(self):
        from v9_py.src.objectives.exact_match import ExactMatch, integer_loss
        from v9_py.src.primitives.integer import INTEGER, integer_type
        from v9_py.src.primitives.sequence import sequence
        from v9_py.src.workflow import Task
        plugin = sequence(16)
        read = plugin.definitions[0]
        enumerations = []
        def parameters(position, known, kind):
            enumerations.append(position)
            yield from read.enumerate_arguments(position, known, kind)
        plugin = replace(plugin, definitions=(replace(read, enumerate_arguments=parameters),))
        fit = np.tile(np.arange(16, dtype=np.int32), (8, 1))
        verification = fit + 2
        task = Task(plugin.types[0].identity, INTEGER, INTEGER,
            Observations(ObservationScope("fit"), fit, fit[:, 1]),
            Observations(ObservationScope("verification"), verification, verification[:, 1]),
            (plugin,), ExactMatch(integer_type, integer_loss), Budget(work=100, cpu=1),
            StructuralCosts(), Value(INTEGER, 1000))
        engine = RCA(task)
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertEqual(state.program.arguments[1].value, 1)
        self.assertEqual(state.revision, 2)
        self.assertEqual(enumerations, [1])
        attempts = [item for item in state.evidence if isinstance(item, Assessment)]
        self.assertTrue(any(item.modification.context.revision == 1
                            and isinstance(item.root, Application) and item.root.arguments[1].value == 1
                            for item in attempts))
        for observations in (task.fit, task.verification):
            np.testing.assert_array_equal(engine.observe(state.program, observations.scope).values,
                                          observations.targets)

    def test_unbounded_parameter_enumeration_does_not_monopolize_construction(self):
        from itertools import count
        constant = Definition("constants", (Argument(REAL, "parameter"),), REAL,
            execute=lambda call: np.full(call.size, call.argument(0).value),
            enumerate_arguments=lambda i, known, kind: (Value(REAL, float(n)) for n in count(1000)))
        task = replace(squaring_task(), language=(replace(real, definitions=(constant, real.definitions[0])),),
                       budget=Budget(work=6))
        engine = RCA(task)
        state = engine.run()
        self.assertEqual(state.program.definition, "mul")
        self.assertTrue(task.objective.satisfied(state.rank))

    def test_inadmissible_enumerated_values_consume_attempts_without_aborting(self):
        values = []
        def enumerate_values(position, known, kind):
            self.assertEqual(position, 0)
            for value in (-1., 1.):
                values.append(value)
                yield Value(REAL, value)
        definition = Definition("positive_constant", (Argument(REAL, "parameter"),), REAL,
            execute=lambda call: np.full(call.size, call.argument(0).value),
            admissible=lambda args: args[0].value > 0, enumerate_arguments=enumerate_values)
        task = replace(squaring_task(), language=(replace(real, definitions=(definition,)),), budget=Budget(work=1))
        engine = RCA(task)
        state = engine.run()
        self.assertEqual(values, [-1.])
        self.assertIs(state.program, task.initial_program)
        self.assertEqual(engine.budget.services, 1)

    def test_large_capability_batch_is_serviced_one_candidate_at_a_time(self):
        candidates = tuple(Hypothesis(Value(REAL, float(i))) for i in range(20))
        definition = Definition("batch", (), REAL, execute=lambda call: np.zeros(call.size),
                                propose=lambda request: (Discovery(hypotheses=candidates),))
        class DirectedOnly(LearningPolicies):
            def investigations(self, state, task):
                return ((key, work) for key, work in super().investigations(state, task) if work.purpose == "complete")
        task = replace(squaring_task(), language=(replace(real, definitions=(definition,)),), budget=Budget(work=3))
        engine = RCA(task, policies=DirectedOnly())
        engine.run()
        attempted = [h for record in engine.state.evidence if isinstance(record, Discovery) for h in record.hypotheses]
        self.assertEqual(len(attempted), 3)
        self.assertEqual([h.structure.value for h in attempted], [0., 1., 2.])

    def test_definition_charge_is_once_and_duplicate_witnesses_do_not_inflate_utility(self):
        engine = RCA(replace(squaring_task(), budget=Budget(work=10)))
        engine.run()
        x = Input(REAL)
        witnesses = (Witness(mul(x, x), ()), Witness(mul(mul(x, x), mul(x, x)), ()))
        modification, = engine.abstract(witnesses)
        check = engine.verify_abstraction(modification)
        self.assertEqual(check.utility, 1.)  # 1 + 3 saved, minus the three-node definition.
        duplicate = replace(modification, witnesses=modification.witnesses + modification.witnesses)
        self.assertEqual(engine.verify_abstraction(duplicate).utility, 1.)

        class IncludedCosts(StructuralCosts):
            def description(self, term, computation):
                cost = super().description(term, computation)
                if isinstance(term, Application) and computation.language.definition(term.definition).schema is not None:
                    cost += 1.5  # This model distributes the body charge across the two uses.
                return cost

            def definition_description(self, definition, computation):
                return 0.

        engine.task = replace(engine.task, costs=IncludedCosts())
        self.assertEqual(engine.verify_abstraction(modification).utility, 1.)

    def test_empty_and_nonprogressing_capability_results_are_bounded(self):
        for empty in (True, False):
            calls = []
            def propose(request):
                while True:
                    calls.append(request.limit)
                    yield Discovery() if empty else Discovery(hypotheses=(Hypothesis(
                        Application("stuck", (Slot(0, REAL, "parameter"),), REAL), request.hypothesis.context),))

            definition = Definition("stuck", (Argument(REAL, "parameter"),), REAL,
                complete=lambda request: (Discovery(hypotheses=(request.hypothesis,)),), propose=propose)
            task = replace(squaring_task(), language=(replace(real, definitions=(definition,)),), budget=Budget(work=3))
            class DirectedOnly(LearningPolicies):
                def investigations(self, state, task):
                    return ((key, work) for key, work in super().investigations(state, task) if work.purpose == "complete")
            engine = RCA(task, policies=DirectedOnly())
            engine.run()
            self.assertEqual(calls, [1, 1, 1])
            self.assertEqual(engine.budget.services, 3)
            self.assertEqual(engine.state.revision, 0)

    def test_no_completion_work_after_expiry_and_acquisition_obeys_limit(self):
        engine = RCA(replace(squaring_task(), budget=Budget(work=10)), policies=LearningPolicies(service_width=2))
        state = engine.run()
        for value in range(10, 15):
            state.frontier.remember(Value(REAL, float(value)))
        from unittest.mock import patch
        with patch.object(engine.computation, "evaluate", wraps=engine.computation.evaluate) as evaluate:
            engine.applicable_evidence(Investigation("complete", Context(state.revision)), engine.task.fit.scope)
            self.assertEqual(evaluate.call_count, 2)
        engine.budget.limits = Budget(work=engine.budget.services)
        with patch.object(engine, "observe", wraps=engine.observe) as observe:
            self.assertEqual(tuple(engine.complete(Hypothesis(Input(REAL)),
                SquaredErrorRequirement(engine.task.fit.scope, engine.task.fit.targets))), ())
            self.assertEqual(observe.call_count, 0)
