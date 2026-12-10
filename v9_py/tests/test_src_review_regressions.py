from dataclasses import replace
from itertools import islice, repeat
from unittest import TestCase

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.objectives.squared_error import SquaredError
from v9_py.src.plugins import Argument, Definition, ParameterRelation, PrimitivePlugin
from v9_py.src.primitives.boolean import BOOLEAN, boolean
from v9_py.src.primitives.integer import INTEGER
from v9_py.src.primitives.matching import pair_matches, signature
from v9_py.src.primitives.real import REAL, real, real_addition, real_choice
from v9_py.src.representation import (
    Application, Context, Discovery, Hypothesis, Input, ObservationScope, ProgramModification, Slot, Value,
)
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task
from v9_py.tests.test_src_indexed_completion import task_for
from v9_py.tests.test_src_pair_completion import RootMethods


class ReviewRegressions(TestCase):
    def test_nested_parameter_uses_its_own_definition_domain(self):
        task = task_for(lambda x: x[:, 0], 0)
        engine = RCA(task)
        engine.run()
        engine.budget.limits = Budget(work=20)
        source = Input(task.input_type)
        shift = Application('seq2.shift', (source, Slot(7, 'int32', 'parameter')), task.input_type)
        term = Application('seq2.read', (shift, Value('int32', 0)), 'int32')
        requirement = engine.derive_requirement(Context(0), task.fit.scope)
        results = list(engine.complete(Hypothesis(term, Context(0)), requirement))
        resolved = [hypothesis.structure for result in results for hypothesis in result.hypotheses
                    if not engine.computation.unresolved(hypothesis.structure)]
        self.assertEqual(len(resolved), 11)
        self.assertEqual({term.arguments[0].arguments[1].value for term in resolved}, set(range(-5, 6)))

    def test_nonprogressing_parameter_enumeration_does_not_recurse(self):
        slot = Slot(7, REAL, 'parameter')
        definition = Definition('parameter', (Argument(REAL, 'parameter'),), REAL,
            execute=lambda call: np.full(call.size, call.argument(0).value),
            enumerate_arguments=lambda position, known, kind: repeat(slot))
        task = replace(squaring_task(), budget=Budget(work=0),
                       language=(replace(real, definitions=(definition,)),))
        engine = RCA(task)
        engine.run()
        engine.budget.limits = Budget(work=3)
        term = Application('parameter', (slot,), REAL)
        requirement = task.objective.requirement(task.fit, REAL)
        results = list(islice(engine.complete(Hypothesis(term, Context(0)), requirement), 3))
        self.assertEqual(len(results), 3)
        self.assertEqual(len(engine.state.pending), 1)
        self.assertTrue(all(not result.modifications for result in results))

    def test_routed_missing_operand_keeps_its_narrower_requirement(self):
        gate = Definition('positive', (Argument(REAL),), BOOLEAN,
                          execute=lambda call: call.argument(0).values > 0)
        source = Input(REAL)
        root = Application('choose_real', (Application('positive', (source,), BOOLEAN), source, Value(REAL, 0.)), REAL)
        task = replace(squaring_task(), initial_program=root, budget=Budget(work=0),
                       language=(real, real_addition, real_choice, boolean, PrimitivePlugin('gate', definitions=(gate,))))
        engine = RCA(task)
        engine.run()
        engine.budget.limits = Budget(work=20)
        context = Context(0, (1,))
        requirement = engine.derive_requirement(context, task.fit.scope)
        partial = Application('add', (source, Slot(9, REAL, 'operand')), REAL)
        list(engine.complete(Hypothesis(partial, context), requirement))
        pending = next(item for item in engine.state.pending.values() if item.hypothesis.requirements)
        demand = pending.hypothesis.requirements[0][1]
        self.assertEqual(demand.scope.rows, tuple(np.flatnonzero(task.fit.inputs > 0)))
        self.assertEqual(pending.requirement.scope, task.fit.scope)
        invalid = replace(partial, arguments=(source, Slot(9, REAL, 'operand')))
        with self.assertRaises(ValueError):
            engine.defer(Hypothesis(invalid, context, ((9, replace(demand, scope=ObservationScope('verification'))),)), requirement)

    def test_addition_without_affine_does_not_propose_an_undeclared_operation(self):
        task = squaring_task()
        task = replace(task, language=(replace(real, definitions=()), real_addition), budget=Budget(work=50),
                       fit=replace(task.fit, targets=task.fit.inputs + 1),
                       verification=replace(task.verification, targets=task.verification.inputs + 1))
        engine = RCA(task, policies=RootMethods(service_width=4))
        state = engine.run()
        engine.computation.validate(state.program)
        self.assertFalse(any(isinstance(term, Application) and term.definition == 'affine'
                             for term in state.frontier.terms.values()))

    def test_row_dependent_execution_is_not_verified_from_independent_chunks(self):
        source = Input(REAL)
        def propose(request):
            yield Discovery(hypotheses=(Hypothesis(Application('demean', (source,), REAL), request.hypothesis.context),))
        definition = Definition('demean', (Argument(REAL),), REAL,
            execute=lambda call: call.argument(0).values - call.argument(0).values.mean(), propose=propose)
        values = np.array([-2., -1., 1., 2.])
        targets = np.array([-.5, .5, -.5, .5])
        task = squaring_task()
        task = replace(task, language=(replace(real, definitions=(definition,)),), initial_program=Value(REAL, 0.),
            objective=SquaredError(0), budget=Budget(work=20), fit=replace(task.fit, inputs=values, targets=targets),
            verification=replace(task.verification, inputs=values, targets=targets))
        for rows in (None, 2):
            engine = RCA(task, policies=RootMethods(observation_rows=rows))
            state = engine.run()
            self.assertEqual(state.revision, 0)
            self.assertEqual(state.rank[0], .25)
            term = Application('demean', (source,), REAL)
            engine._behaviors.clear()
            engine.observe(term, ObservationScope('fit', (0, 1)))
            observed = engine.observe(term, task.fit.scope).values
            np.testing.assert_array_equal(observed, engine.computation.evaluate(term, task.fit).values)

    def test_row_locality_requires_both_schema_body_and_actual_arguments(self):
        batch = Definition('demean', (Argument(REAL),), REAL,
            execute=lambda call: call.argument(0).values - call.argument(0).values.mean())
        language = Language.assemble((real, PrimitivePlugin('batch', definitions=(batch,))))
        formal = Slot(0, REAL, 'operand')
        language.retain(Definition('square', (Argument(REAL),), REAL,
            schema=Application('mul', (formal, formal), REAL)))
        language.retain(Definition('batch_schema', (Argument(REAL),), REAL,
            schema=Application('demean', (formal,), REAL), row_local=True))
        computation = Computation(language, REAL)
        source = Input(REAL)
        self.assertTrue(computation.row_local(Application('square', (source,), REAL)))
        self.assertFalse(computation.row_local(Application('batch_schema', (source,), REAL)))
        self.assertFalse(computation.row_local(Application('square',
            (Application('demean', (source,), REAL),), REAL)))

    def test_staged_acquisition_preserves_root_candidates_after_commit(self):
        def candidates(request):
            iterator = request.index(('one-shot-candidates',), lambda: iter([Value(REAL, 1.), Value(REAL, 3.)]))
            for term in iterator:
                yield Discovery(hypotheses=(Hypothesis(term, request.hypothesis.context),))
        provider = Definition('provider', (), REAL, execute=lambda call: np.zeros(call.size), propose=candidates)
        task = squaring_task()
        task = replace(task, language=(replace(real, definitions=(provider,)),), initial_program=Value(REAL, 0.),
            objective=SquaredError(0), budget=Budget(work=20), fit=replace(task.fit, targets=np.full(64, 3.)),
            verification=replace(task.verification, targets=np.full(64, 3.)))
        for rows in (None, 64):
            state = RCA(task, policies=RootMethods(observation_rows=rows)).run()
            self.assertEqual(state.rank[0], 0.)
            self.assertEqual(state.program.value, 3.)
            self.assertEqual(state.revision, 2)

        class Batched(RCA):
            def investigate(self, investigation):
                yield Discovery(modifications=tuple(ProgramModification(Context(self.state.revision),
                    Value(REAL, value)) for value in (1., 3.)))
        state = Batched(task, policies=RootMethods(observation_rows=64)).run()
        self.assertEqual(state.rank[0], 0.)
        self.assertEqual(state.revision, 2)

    def test_interleaved_pair_investigations_keep_recipe_operands_valid(self):
        engine = RCA(task_for(lambda x: x[:, 0] + 1, 0))
        engine.run()
        engine.budget.limits = Budget(work=1000)
        def remember(value):
            term = Value(INTEGER, value)
            engine.state.frontier.remember(term)
            engine.observe(term, engine.task.fit.scope)
        remember(0)
        remember(1)
        context = Context(0)
        requirement = engine.derive_requirement(context, engine.task.fit.scope)
        def request():
            return engine.request(requirement, Hypothesis(engine.state.program, context))
        collide = lambda values: 0
        first_request = request()
        first = pair_matches(first_request, 'int.add', INTEGER, np.add, np.subtract, fingerprint=collide)
        bank = None
        while bank is None or not bank.pairs.get(('int.add', collide), {}).get('recipes'):
            next(first)
            bank = first_request.index(('raw', INTEGER, signature), lambda: None)
        remember(2)
        list(pair_matches(request(), 'int.add', INTEGER, np.add, np.subtract, fingerprint=collide))
        results = list(first)
        for result in results:
            for hypothesis in result.hypotheses:
                engine.computation.validate(hypothesis.structure)
        self.assertTrue(any(result.hypotheses for result in results))
        self.assertEqual(bank.pairs[('int.add', collide)]['size'], 3)
        self.assertEqual(len(bank.pairs[('int.add', collide)]['recipes']), 9)

    def test_parameter_relation_cannot_relabel_an_operand_slot(self):
        language = Language.assemble((real,))
        body = Application('affine',
            (Slot(1, REAL, 'operand'), Slot(0, REAL, 'parameter'), Value(REAL, 0.)), REAL)
        relation = ParameterRelation(Slot(1, REAL, 'parameter'), (0,), lambda values: values[0], ('identity',))
        definition = Definition('invalid_role', (Argument(REAL, 'parameter'),), REAL,
                                schema=body, relations=(relation,))
        with self.assertRaisesRegex(ValueError, 'Parameter relation'):
            language.retain(definition)
