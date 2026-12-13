from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.plugins import Argument, Definition
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.real import REAL, real
from v9_py.src.representation import Application, Context, Input, Slot
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task


class IncrementalIndexTests(TestCase):
    def test_eviction_preserves_logical_evidence_order_and_scope(self):
        import numpy as np
        from v9_py.src.representation import ObservationScope, Value
        from v9_py.tests.test_src_structure import mul

        engine = RCA(replace(squaring_task(), budget=Budget(work=0, cache_bytes=1024)))
        engine.run()
        fit = engine.task.fit
        scope = ObservationScope(fit.scope.partition, (9, 1, 3))
        term = mul(Input(REAL), Value(REAL, 2.))
        first = engine.observe(term, scope)
        for value in range(3, 80):
            engine.observe(mul(Input(REAL), Value(REAL, float(value))), scope)
        key = engine.computation.structural_key(term)
        self.assertNotIn(key, engine._behaviors.execution[fit][scope])
        records = engine._behaviors.records(scope, fit)
        self.assertIs(records[0].evidence[0], first)
        np.testing.assert_array_equal(first.values, 2 * fit.inputs[[9, 1, 3]])
        self.assertIs(engine._behaviors.records(scope, fit), records)
        stats = engine._behaviors.payloads.report()
        self.assertLessEqual(stats["peak"], 1024)
        self.assertGreater(stats["recomputed"], 0)

    def test_cache_charges_shared_numpy_buffers_once(self):
        import numpy as np
        from v9_py.src.memory import PayloadCache, ScopePayloads, buffers
        from v9_py.src.representation import Behavior, ObservationScope

        owner = np.arange(64, dtype=float)
        cache = PayloadCache(owner.nbytes, lambda behavior: buffers(behavior.values))
        scope = ObservationScope("fit")
        values = ScopePayloads(cache, object(), scope)
        values[0] = Behavior(Input(REAL), scope, owner[::2])
        values[1] = Behavior(Input(REAL), scope, owner[1::2])
        self.assertEqual(cache.bytes, owner.nbytes)
        self.assertEqual(len(values), 2)
        values[2] = Behavior(Input(REAL), scope, owner.copy())
        self.assertEqual(tuple(values), (2,))
    def test_cached_argument_access_still_rejects_malformed_outputs(self):
        import numpy as np
        from v9_py.src.plugins import PrimitivePlugin
        from v9_py.src.representation import Observations, ObservationScope
        calls = []
        def invalid(invocation):
            calls.append(1)
            return np.ones(invocation.size + 1)
        declaration = Definition('invalid', (Argument(REAL),), REAL, execute=invalid)
        language = Language.assemble((real, PrimitivePlugin('bad', definitions=(declaration,))))
        language.retain(Definition('invalid_schema', (Argument(REAL),), REAL,
            schema=Application('invalid', (Slot(0, REAL, 'operand'),), REAL)))
        computation = Computation(language, REAL)
        observations = Observations(ObservationScope('fit'), np.arange(3, dtype=float), np.zeros(3))
        cache = {}
        root = Application('invalid_schema', (Input(REAL),), REAL)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, 'Output rows'):
                computation.evaluate(root, observations, cache=cache)
        self.assertEqual(len(calls), 2)
        self.assertNotIn(computation.structural_key(root), cache[observations.scope])

    def test_observation_preparation_is_reused_only_for_its_source(self):
        import numpy as np
        from v9_py.src.primitives.integer import INTEGER, integer
        from v9_py.src.primitives.sequence import sequence
        from v9_py.src.representation import Observations, ObservationScope, Value
        plugin = sequence(16)
        count = []
        kind = plugin.types[0]
        def rows(values):
            count.append(1)
            return kind.row_count(values)
        language = Language.assemble((integer, replace(plugin, types=(replace(kind, row_count=rows),))))
        computation = Computation(language, kind.identity)
        observations = Observations(ObservationScope('fit'), np.ones((3, 16), dtype=np.int32), np.ones(3))
        read = next(d for d in plugin.definitions if d.name.endswith('.read'))
        root = Application(read.name, (Input(kind.identity), Value(INTEGER, 0)), INTEGER)
        cache = {}
        computation.evaluate(root, observations, cache=cache)
        initial = len(count)
        computation.evaluate(root, observations, cache=cache)
        self.assertEqual(len(count), initial)
        with self.assertRaises(ValueError):
            computation.evaluate(root, replace(observations, inputs=np.ones((3, 4), dtype=np.int32)))
        np.testing.assert_array_equal(computation.evaluate(root,
            replace(observations, inputs=np.full((4, 16), 2, dtype=np.int32))).values, [2, 2, 2, 2])

    def test_structural_cost_cache_keeps_repeated_occurrences_and_custom_models(self):
        from v9_py.task.costs import StructuralCosts
        from v9_py.tests.test_src_structure import mul
        computation = Computation(Language.assemble((real,)), REAL)
        x = Input(REAL)
        square = mul(x, x)
        root = mul(square, square)
        costs = StructuralCosts()
        self.assertEqual(costs.description(root, computation), 7)
        self.assertEqual(len(costs._descriptions), 3)
        self.assertEqual(costs.definition_description(Definition('fourth', (), REAL, schema=root), computation), 7)
        class MutableCosts(StructuralCosts):
            extra = 0
            def description(self, term, computation):
                return super().description(term, computation) + self.extra
        custom = MutableCosts()
        self.assertEqual(custom.description(root, computation), 7)
        custom.extra = 1
        self.assertEqual(custom.description(root, computation), 14)

    def test_behavior_records_are_lazy_and_do_not_wrap_verification(self):
        from v9_py.src.representation import Value
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        engine.run()
        x = Input(REAL)
        fit = engine.observe(x, engine.task.fit.scope)
        engine.observe(x, engine.task.verification.scope)
        cache = engine._behaviors
        self.assertFalse(cache._snapshots)
        first = cache.records(engine.task.fit.scope, engine.task.fit)
        self.assertIs(first[0].evidence[0], fit)
        engine.observe(Value(REAL, 2.), engine.task.fit.scope)
        second = cache.records(engine.task.fit.scope, engine.task.fit)
        self.assertEqual(len(second), 2)
        self.assertIs(first[0], second[0])
        self.assertNotIn((engine.task.verification.scope, engine.task.verification), cache._snapshots)
        del cache[engine.computation.structural_key(x), engine.task.fit.scope, engine.task.fit]
        self.assertEqual(len(cache.records(engine.task.fit.scope, engine.task.fit)), 1)

    def test_fitting_request_reuses_execution_without_publishing_a_discovery(self):
        import numpy as np
        from v9_py.src.representation import ObservationScope
        from v9_py.tests.test_src_structure import mul

        class InitializeOnly(LearningPolicies):
            def investigations(self, state, task):
                return ()

        engine = RCA(squaring_task(), policies=InitializeOnly())
        engine.run()
        fit = engine.task.fit
        term = mul(Input(REAL), Input(REAL))
        outer = engine.observe(mul(term, term), fit.scope)
        requirement = engine.derive_requirement(Context(0), fit.scope)
        request = engine.request(requirement)
        key = engine.computation.structural_key(term)
        cached = engine._behaviors.execution[fit][fit.scope][key]
        self.assertIs(request.evaluate(term), cached)
        np.testing.assert_array_equal(outer.values, cached.values ** 2)
        self.assertNotIn((key, fit.scope, fit), engine._behaviors)

        scope = ObservationScope(fit.scope.partition, (5, 1))
        sampled = engine.request(engine.derive_requirement(Context(0), scope)).evaluate(term)
        self.assertEqual(sampled.scope, scope)
        np.testing.assert_array_equal(sampled.values, cached.values[[5, 1]])

        new_fit = replace(fit, inputs=np.full_like(fit.inputs, 7.))
        engine.task = replace(engine.task, fit=new_fit)
        new = engine.request(engine.derive_requirement(Context(0), scope)).evaluate(term)
        np.testing.assert_array_equal(new.values, [49., 49.])

    def test_attachment_keeps_current_discoveries_and_only_revises_eligible_contexts(self):
        from v9_py.src.representation import Discovery, Hypothesis, Investigation, ProgramModification
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        engine.run()
        root, local = Context(0), Context(0, (1,))
        term = Input(REAL)
        discovery = Discovery(hypotheses=(Hypothesis(term, root), Hypothesis(term, local)),
            modifications=(ProgramModification(root, term), ProgramModification(local, term)))
        ordinary = Investigation("explore", root)
        pending = Investigation("complete", Hypothesis(term, local))
        self.assertIs(engine.attach_investigation(discovery, ordinary), discovery)
        engine.state.revision = 1
        updated = engine.attach_investigation(discovery, ordinary)
        self.assertEqual([h.context.revision for h in updated.hypotheses], [1, 0])
        self.assertEqual([m.context.revision for m in updated.modifications], [1, 0])
        self.assertIs(engine.attach_investigation(updated, ordinary), updated)
        contextual = engine.attach_investigation(updated, pending)
        self.assertEqual([h.context.revision for h in contextual.hypotheses], [1, 1])

    def test_binding_shares_unchanged_and_repeated_subtrees(self):
        from v9_py.tests.test_src_structure import mul
        computation = Computation(Language.assemble((real,)), REAL)
        fixed = mul(Input(REAL), Input(REAL))
        changing = mul(Slot(0, REAL, 'operand'), fixed)
        root = mul(changing, changing)
        bound = computation.bind(root, {0: Input(REAL)})
        self.assertIs(bound.arguments[0], bound.arguments[1])
        self.assertIs(bound.arguments[0].arguments[1], fixed)
        self.assertIs(computation.bind(root, {}), root)
        with patch.object(computation, '_validate', wraps=computation._validate) as validate:
            computation.validate(bound)
            self.assertEqual(validate.call_count, 0)  # Fully bound validation was already complete.

    def test_execution_reuse_does_not_publish_children_or_cross_observation_sources(self):
        import numpy as np
        from v9_py.tests.test_src_structure import mul
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        engine.run()
        x = Input(REAL)
        square = mul(x, x)
        root = mul(square, square)
        fit = engine.observe(root, engine.task.fit.scope)
        key = engine.computation.structural_key
        records = engine._behaviors.by_scope[engine.task.fit.scope, engine.task.fit]
        self.assertEqual(tuple(records), (key(root),))
        # Both primitive subtrees can execute once while only the requested root is evidence.
        self.assertIn(key(square), engine._behaviors.execution[engine.task.fit][engine.task.fit.scope])
        np.testing.assert_allclose(fit.values, engine.task.fit.inputs**4)
        verification = engine.observe(root, engine.task.verification.scope)
        np.testing.assert_allclose(verification.values, engine.task.verification.inputs**4)
        engine.task = replace(engine.task, fit=replace(engine.task.fit, inputs=engine.task.fit.inputs + 1))
        np.testing.assert_allclose(engine.observe(root, engine.task.fit.scope).values, engine.task.fit.inputs**4)
        engine._behaviors.clear()
        self.assertFalse(engine._behaviors.execution)

    def test_evidence_cursor_and_records_preserve_order_allowance_and_clear(self):
        from v9_py.src.representation import Investigation, Value
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        engine.run()
        engine.budget.limits = Budget(work=100)
        for value in (2., 3.):
            engine.state.frontier.remember(Value(REAL, value))
        investigation = Investigation('complete', None)
        scope = engine.task.fit.scope
        records = []
        for _ in range(3):
            records.append(engine.applicable_evidence(investigation, scope))
        self.assertEqual([len(part) for part in records], [1, 2, 3])
        self.assertIs(records[0][0], records[2][0])
        with patch.object(engine.computation, 'structural_key', wraps=engine.computation.structural_key) as key:
            self.assertIs(engine.applicable_evidence(investigation, scope), records[-1])
            self.assertEqual(key.call_count, 0)
        engine.state.frontier.remember(Value(REAL, 4.))
        self.assertEqual(len(engine.applicable_evidence(investigation, scope)), 4)
        engine._behaviors.clear()
        restarted = engine.applicable_evidence(investigation, scope)
        self.assertEqual(len(restarted), 1)
        self.assertIsInstance(restarted[0].evidence[0].structure, Input)

    def test_offer_site_cache_preserves_order_and_revision_reactivation(self):
        from v9_py.tests.test_src_structure import mul
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        state = engine.run()
        with patch.object(engine.computation, 'occurrences', wraps=engine.computation.occurrences) as walk:
            first = tuple(engine.policies.investigations(state, engine.task))
            state.frontier.revision += 1
            second = tuple(engine.policies.investigations(state, engine.task))
            self.assertEqual(walk.call_count, 1)
        self.assertEqual([key for key, _ in first], [key for key, _ in second])
        self.assertNotEqual(first[0][1].revision, second[0][1].revision)
        state.program = mul(state.program, state.program)
        state.revision += 1
        changed = dict(engine.policies.investigations(state, engine.task))
        self.assertIn(('directed', (1,)), changed)
        self.assertEqual(changed['ordinary'].subject.revision, state.revision)

    def test_weighted_objective_keeps_numpy_average_results_and_validation(self):
        import numpy as np
        from v9_py.src.objectives.exact_match import ExactMatch, boolean_loss
        from v9_py.src.primitives.boolean import boolean
        weights = (0.5, 0., 0.125, 0.125)
        objective = ExactMatch(boolean.types[0], boolean_loss, verification_weights=weights)
        for loss in (np.array([0., 1., 1., 0.]), np.array([0.1, 1.e-15, 1.e9, 5.])):
            self.assertEqual(objective.rank(loss, 0, 0)[1], float(np.average(loss, weights=weights)))
        with self.assertRaises(ValueError):
            objective.rank(np.zeros(3), 0, 0)
        with self.assertRaises(ValueError):
            replace(objective, verification_weights=(0., 0.))
        for invalid in (np.full(4, np.nan), np.full(4, -1.), np.zeros(3)):
            broken = replace(objective, row_loss=lambda a, b: invalid)
            with self.assertRaises(ValueError):
                broken.loss(np.zeros(4, dtype=bool), np.zeros(4, dtype=bool))

    def test_behavior_reuse_does_not_cache_mutable_objective_or_cost_assessment(self):
        from v9_py.src.representation import Discovery, ProgramModification
        from v9_py.tests.test_src_structure import mul
        class Costs:
            size = 1.
            def description(self, term, computation):
                return self.size
            def execution(self, term, observations, computation):
                return 0.
        costs = Costs()
        engine = RCA(replace(squaring_task(), costs=costs, budget=Budget(work=0)))
        engine.run()
        engine.budget.limits = Budget(work=10)
        engine.state.rank = engine._rank(engine.observe(engine.state.program, engine.task.verification.scope))
        root = mul(Input(REAL), Input(REAL))
        discovery = Discovery(modifications=(ProgramModification(Context(0), root, 'compose'),))
        first, = engine.verify(discovery)
        costs.size = 100.
        second, = engine.verify(discovery)
        self.assertNotEqual(first.rank, second.rank)
        self.assertIs(first.evidence[-1], second.evidence[-1])

    def test_immutable_identity_and_validation_survive_retention_changes(self):
        language = Language.assemble((real,))
        slot = Slot(0, REAL, 'operand')
        language.retain(Definition('square', (Argument(REAL),), REAL,
            schema=Application('mul', (slot, slot), REAL)))
        computation = Computation(language, REAL)
        term = Application('square', (Input(REAL),), REAL)
        with patch.object(computation, '_validate', wraps=computation._validate) as validate:
            computation.validate(term)
            count = validate.call_count
            language.set_retained(())
            computation.validate(term)
            self.assertEqual(validate.call_count, count)
        self.assertIs(computation.structural_key(term), computation.structural_key(term))
        invalid = Application('square', (Slot(0, REAL, 'operand'),), REAL)
        computation.validate(invalid, allow_slots=True)
        with self.assertRaises(ValueError):
            computation.validate(invalid)

    def test_witness_index_matches_full_history_without_repeated_scans(self):
        from v9_py.src.representation import Assessment, ProgramModification
        engine = RCA(replace(squaring_task(), budget=Budget(work=8)))
        state = engine.run()
        expected = {}
        for item in state.evidence:
            if (isinstance(item, Assessment) and item.valid
                    and isinstance(item.modification, ProgramModification)
                    and isinstance(item.modification.replacement, Application)):
                term = item.modification.replacement
                expected.setdefault(engine.computation.structural_key(term), term)
        witnesses = state.verified_witnesses()
        self.assertEqual(tuple(expected), tuple(engine.computation.structural_key(w.structure) for w in witnesses))
        self.assertIs(state.verified_witnesses(), witnesses)
        state.evidence.append(state.evidence[-1])
        self.assertEqual(len(state.verified_witnesses()), len(witnesses))

    def test_interleaved_xor_projection_extends_each_structure_once(self):
        from v9_py.src.primitives.boolean import BOOLEAN, xor_matches
        from v9_py.src.representation import Hypothesis, Value
        from v9_py.task.negation import negation_task
        engine = RCA(negation_task(Budget(work=0)))
        engine.run()
        engine.budget.limits = Budget(work=1000)
        def remember(term):
            engine.state.frontier.remember(term)
            engine.observe(term, engine.task.fit.scope)
        for term in (Input(BOOLEAN), Value(BOOLEAN, False), Value(BOOLEAN, True)):
            remember(term)
        context = Context(0)
        requirement = engine.derive_requirement(context, engine.task.fit.scope)
        def request():
            return engine.request(requirement, Hypothesis(engine.state.program, context))
        with patch('v9_py.src.primitives.boolean._MATCH_BATCH_BYTES', 4):
            first = xor_matches(request())
            projection = None
            while projection is None or not projection['packed']:
                next(first)
                projection = next((value for (_, _, key), value in engine._indexes.items()
                                   if key[0] == 'xor-projection'), None)
            remember(Application('not', (Input(BOOLEAN),), BOOLEAN))
            list(xor_matches(request()))
            list(first)
        self.assertEqual(len(projection['packed']), 4)
        self.assertEqual(sum(len(bucket) for bucket in projection['index'].values()), 4)

    def test_xor_projection_returns_when_budget_expires_before_packing(self):
        from v9_py.src.primitives.boolean import BOOLEAN, xor_matches
        from v9_py.src.representation import Value
        from v9_py.task.negation import negation_task

        engine = RCA(negation_task(Budget(work=0)))
        engine.run()
        engine.budget.limits = Budget(work=1)
        for term in (Input(BOOLEAN), Value(BOOLEAN, False)):
            engine.state.frontier.remember(term)
            engine.observe(term, engine.task.fit.scope)
        requirement = engine.derive_requirement(Context(0), engine.task.fit.scope)
        request = replace(engine.request(requirement), work_limit=1)
        matches = xor_matches(request)
        for _ in range(2):  # Both raw operands are indexed before projection packing.
            self.assertFalse(next(matches).hypotheses)
        engine.budget.services = 1
        self.assertEqual(list(matches), [])

    def test_behavior_views_follow_scope_identity_and_clear(self):
        from v9_py.src.representation import ObservationScope
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        engine.run()
        term = Input(REAL)
        scope = ObservationScope('fit', (3, 1))
        behavior = engine.observe(term, scope)
        key = engine.computation.structural_key(term)
        self.assertIs(engine._behaviors.by_scope[scope, engine.task.fit][key], behavior)
        self.assertIs(engine._behaviors.by_term[key, engine.task.fit][scope], behavior)
        other = replace(engine.task.fit, inputs=engine.task.fit.inputs.copy())
        self.assertNotIn((scope, other), engine._behaviors.by_scope)
        engine._behaviors.clear()
        self.assertFalse(engine._behaviors.by_scope)
        self.assertFalse(engine._behaviors.by_term)

    def test_pair_batches_preserve_recipes_collisions_and_charge_all_work(self):
        import numpy as np
        from v9_py.src.primitives.matching import pair_matches, signature
        from v9_py.src.primitives.integer import INTEGER
        from v9_py.src.representation import Hypothesis, Value
        from v9_py.tests.test_src_indexed_completion import task_for
        engine = RCA(task_for(lambda x: x[:, 0], 0))
        engine.run()
        engine.budget.limits = Budget(work=1000)
        for value in range(4):
            term = Value(INTEGER, value)
            engine.state.frontier.remember(term)
            engine.observe(term, engine.task.fit.scope)
        context = Context(0)
        requirement = engine.derive_requirement(context, engine.task.fit.scope)
        request = engine.request(requirement, Hypothesis(engine.state.program, context))
        outcomes = []
        collision = lambda values: 0
        for width in (1, 3, 64):
            engine._indexes.clear()
            iterator = pair_matches(replace(request, work_limit=width), 'int.add', INTEGER,
                                    np.add, np.subtract, fingerprint=collision)
            work = 0
            while True:
                discovery = next(iterator)
                work += discovery.work
                bank = request.index(('raw', INTEGER, signature), lambda: None)
                pairs = bank.pairs.get(('int.add', collision))
                if pairs is not None and len(pairs['recipes']) == 16:
                    break
            self.assertEqual(work, 4 + 16)
            self.assertEqual(len(pairs['values']), 7)
            self.assertEqual(len(pairs['lookup'][0]), 16)
            outcomes.append([(engine.computation.structural_key(a.structure),
                              engine.computation.structural_key(b.structure), v.tobytes())
                             for a, b, v in pairs['recipes']])
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[1], outcomes[2])

    def test_generalization_cache_preserves_witness_bindings(self):
        from v9_py.src.representation import Value
        language = Language.assemble((real,))
        computation = Computation(language, REAL)
        terms = tuple(Application('mul', (Input(REAL), Value(REAL, value)), REAL) for value in (2., 3.))
        first = computation.generalize(terms)
        self.assertIs(computation.generalize(terms), first)
        for witness in first[1]:
            rebuilt = computation.bind(first[0], dict(witness.bindings))
            self.assertTrue(computation.structural_equal(rebuilt, witness.structure))
        reversed_result = computation.generalize(terms[::-1])
        self.assertIsNot(reversed_result, first)
        self.assertTrue(computation.structural_equal(reversed_result[1][0].structure, terms[1]))

    def test_inverse_ranking_shares_observed_scores_without_discarding_aliases(self):
        import numpy as np
        from v9_py.src.plugins import CapabilityRequest
        from v9_py.src.primitives.integer import INTEGER, integer
        from v9_py.src.primitives.matching import inverse_matches
        from v9_py.src.representation import Behavior, Discovery, Observations, ObservationScope, Value
        language = Language.assemble((integer,))
        computation = Computation(language, INTEGER)
        scope = ObservationScope('fit')
        observations = Observations(scope, np.zeros(3, dtype=np.int32), np.full(3, 5, dtype=np.int32))
        terms = tuple(term for value in (0, 1) for term in (
            Value(INTEGER, value), Application('int.add', (Value(INTEGER, value), Value(INTEGER, 0)), INTEGER)))
        evidence = tuple(Discovery(evidence=(computation.evaluate(term, observations),)) for term in terms)
        class Requirement:
            output_type = INTEGER
            calls = 0
            def loss(self, values):
                self.calls += 1
                return np.abs(values - 5)
        requirement = Requirement()
        requirement.scope = scope
        request = CapabilityRequest(requirement, observations, tuple(language.definitions()), evidence,
                                    computation, 1, lambda: True, 3, work_limit=64)
        results = list(inverse_matches(request, 'int.add', INTEGER, np.add, lambda t, a: (t-a,)))
        completed = [h.structure for d in results for h in d.hypotheses if not computation.unresolved(h.structure)]
        self.assertEqual(len({computation.structural_key(term) for term in completed}), 16)
        self.assertEqual(requirement.calls, 8)  # Four anchors, two observed signatures per anchor.
