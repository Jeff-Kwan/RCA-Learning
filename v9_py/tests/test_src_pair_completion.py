from dataclasses import replace
from unittest import TestCase
import numpy as np
from v9_py.src.objectives.squared_error import SquaredError
from v9_py.src.primitives.integer import INTEGER, integer_type
from v9_py.src.primitives.real import REAL, real, real_addition
from v9_py.src.primitives.matching import pair_matches, signature
from v9_py.src.policies import LearningPolicies
from v9_py.src.representation import Application, Context, Hypothesis, Input, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task
from v9_py.tests.test_src_indexed_completion import task_for


class RootMethods(LearningPolicies):
    def investigations(self,state,task):
        return ((key,work) for key,work in super().investigations(state,task)
                if work.purpose=='prepare' or key==('directed',()))


class PairCompletionTests(TestCase):
    def test_xor_join_probes_early_and_consumes_late_evidence_without_reindexing(self):
        from itertools import product
        from v9_py.src.objectives.exact_boolean import ExactBooleanRequirement
        from v9_py.src.plugins import CapabilityRequest
        from v9_py.src.primitives.boolean import BOOLEAN, _packed, xor_pairs
        from v9_py.src.representation import Behavior, Discovery, Observations, ObservationScope
        engine = RCA(task_for(lambda x: x[:, 0], 0))
        engine.run()
        scope = engine.task.fit.scope
        values = np.random.default_rng(12).integers(0, 2, (10, 79)).astype(bool)
        values[4] = values[0]  # An observational alias with different syntax.
        terms = [Application(f'bit{i}', (), BOOLEAN) for i in range(len(values))]
        target = np.logical_xor.reduce(values[:4], axis=0)
        records = [Discovery(evidence=(Behavior(term, scope, value),))
                   for term, value in zip(terms, values)]
        published = records[:3]
        request = CapabilityRequest(ExactBooleanRequirement(scope, target), Observations(scope, None, target),
            (), tuple(published), engine.computation, 1, lambda: True, len(target),
            index=lambda key, factory: engine.index(scope, key, factory), work_limit=2,
            latest_evidence=lambda: tuple(published))
        iterator = xor_pairs(request)
        first = next(iterator)
        published.extend(records[3:])
        bank = request.index(('raw', BOOLEAN, _packed), lambda: None)
        work = first.work
        found = []
        combined = 0
        for event in iterator:
            work += event.work
            if event.hypotheses:
                combined += event.work > 1
                if not found:
                    self.assertLess(len(bank.pairs['xor'][1]), len(terms)**2)
                root = event.hypotheses[0].structure
                found.append(tuple(terms.index(term) for pair in root.arguments for term in pair.arguments))
        expected = {indices for indices in product(range(len(terms)), repeat=4)
                    if np.array_equal(np.logical_xor.reduce(values[list(indices)], axis=0), target)}
        self.assertEqual(set(found), expected)
        self.assertEqual(len(found), len(expected))
        self.assertEqual(work, len(terms) + 2 * len(terms)**2 + len(expected) - combined)

    def test_preparation_publishes_pairs_for_both_types(self):
        from v9_py.src.primitives.boolean import BOOLEAN
        engine = RCA(task_for(lambda x: x[:, 0] + 100, 0, width=3))
        engine.run()
        engine.budget.limits = Budget(work=100)
        engine.state.rank = engine._rank(engine.observe(engine.state.program, engine.task.verification.scope))
        offer = next(item for key, item in engine.policies.investigations(engine.state, engine.task)
                     if key == ('prepare', 'seq3.read'))
        records = list(engine.investigate(offer))
        for name, kind, op in (('int.lt', BOOLEAN, np.less), ('int.add', INTEGER, np.add),
                               ('int.minimum', INTEGER, np.minimum)):
            pairs = [b for record in records for b in record.evidence
                     if isinstance(b.structure, Application) and b.structure.definition == name]
            self.assertEqual(len(pairs), 9)
            for behavior in pairs:
                i, j = (arg.arguments[1].value for arg in behavior.structure.arguments)
                x = engine.task.fit.inputs
                np.testing.assert_array_equal(behavior.values, op(x[:, i], x[:, j]))
                self.assertEqual(behavior.structure.type, kind)
                self.assertIs(engine.observe(behavior.structure, behavior.scope).values, behavior.values)

    def test_conditional_matches_routes_and_whole_program_verification_checks_new_rows(self):
        from v9_py.src.primitives.boolean import BOOLEAN
        from v9_py.src.primitives.integer import select_on_evidence
        task = task_for(lambda x: np.maximum(x[:, 0], x[:, 1]), 0)
        for mismatch in (False, True):
            current = replace(task, verification=replace(task.verification,
                targets=np.zeros_like(task.verification.targets) if mismatch else task.verification.targets))
            engine = RCA(current)
            engine.run()
            engine.budget.limits = Budget(work=100)
            engine.state.rank = engine._rank(engine.observe(engine.state.program, current.verification.scope))
            context = Context(0)
            local = engine.derive_requirement(context, current.fit.scope)
            source = Input(current.input_type)
            left, right = (Application('seq2.read', (source, Value(INTEGER, i)), INTEGER) for i in (0, 1))
            gate = Application('int.lt', (left, right), BOOLEAN)
            for operand in (left, right, gate):
                engine.observe(operand, current.fit.scope)
            request = engine.request(local, Hypothesis(engine.state.program, context))
            matches = [event for event in select_on_evidence(request) if event.hypotheses
                       and event.hypotheses[0].structure.arguments == (gate, right, left)]
            self.assertEqual(len(matches), 1)
            discovery, = engine.resolve_results(matches, local)
            assessment, = engine.verify(discovery)
            self.assertEqual(current.objective.satisfied(assessment.rank), not mismatch)
            self.assertEqual(engine._improves(assessment), not mismatch)

    def test_conditional_snapshot_and_live_join_match_exhaustive_routes(self):
        from itertools import product
        from v9_py.src.primitives.boolean import BOOLEAN
        from v9_py.src.primitives.integer import select_on_evidence
        from v9_py.src.representation import ObservationScope

        engine = RCA(task_for(lambda x: np.maximum(x[:, 0], x[:, 1]), 0))
        engine.run()
        engine.budget.limits = Budget(work=100)
        fit = engine.task.fit
        scope = ObservationScope(fit.scope.partition, (8, 2, 0, 1, 3, 4, 5, 6, 7))
        source = Input(engine.task.input_type)
        a, b = (Application("seq2.read", (source, Value(INTEGER, i)), INTEGER) for i in (0, 1))
        alias = Application("int.add", (b, Value(INTEGER, 0)), INTEGER)
        terms = (a, b, alias, Value(INTEGER, 0))
        gate = Application("int.lt", (a, b), BOOLEAN)
        gates = (Value(BOOLEAN, False), gate, Value(BOOLEAN, True), Application("int.lt", (b, a), BOOLEAN))
        values = {term: engine.observe(term, scope).values for term in (*terms, *gates)}
        context = Context(0)
        requirement = engine.derive_requirement(context, scope)
        expected = {args for args in product(gates, terms, terms)
                    if np.array_equal(np.where(*(values[term] for term in args)), requirement.target)}
        self.assertTrue(any(alias in args for args in expected))
        for live in (False, True):
            request = engine.request(requirement, Hypothesis(engine.state.program, context), bank=live)
            results = [
                hypothesis.structure.arguments
                for event in select_on_evidence(replace(request, work_limit=2))
                for hypothesis in event.hypotheses
            ]
            self.assertCountEqual(results, expected)

    def test_pair_discovery_and_analytical_fitting_cooperate(self):
        x=Input(REAL)
        square=Application('mul',(x,x),REAL)
        task=squaring_task()
        fit=np.arange(-2,3,dtype=float);verify=np.arange(-3,4,dtype=float)
        source=replace(real,definitions=tuple(replace(d,propose=None) for d in real.definitions))
        task=replace(task,language=(source,real_addition),initial_program=square,
            fit=replace(task.fit,inputs=fit,targets=2*(fit+fit**2)+3),
            verification=replace(task.verification,inputs=verify,targets=2*(verify+verify**2)+3),
            objective=SquaredError(0.),budget=Budget(work=100))
        engine=RCA(task,policies=RootMethods(service_width=4));state=engine.run()
        self.assertEqual(state.rank[0],0.)
        self.assertEqual(state.program.definition,'affine')
        self.assertEqual(state.program.arguments[0].definition,'add')
        np.testing.assert_array_equal(engine.observe(state.program,task.verification.scope).values,task.verification.targets)

    def test_incremental_recipes_and_colliding_fingerprints_remain_probes(self):
        task=task_for(lambda x:x[:,0]+x[:,1]+1,0)
        engine=RCA(task);engine.run()
        engine.budget.limits=Budget(work=1000)
        engine.state.rank=engine._rank(engine.observe(engine.state.program,task.verification.scope))
        for value in (0,1,2):
            term=Value(INTEGER,value)
            engine.state.frontier.remember(term)
            engine.observe(term,task.fit.scope)
        context=Context(engine.state.revision)
        requirement=engine.derive_requirement(context,task.fit.scope)
        request=engine.request(requirement,Hypothesis(engine.state.program,context))
        collide=lambda values:0
        method=lambda:pair_matches(request,'int.add',INTEGER,np.add,np.subtract,fingerprint=collide)
        discoveries=list(method())
        bank=request.index(('raw',INTEGER,signature),lambda:None)
        pairs=bank.pairs[('int.add',collide)]
        count=len(pairs['recipes'])
        list(method())
        self.assertEqual(len(pairs['recipes']),count)
        old_size=len(bank.entries)
        added=Value(INTEGER,3)
        engine.state.frontier.remember(added)
        engine.observe(added,task.fit.scope)
        request=engine.request(requirement,Hypothesis(engine.state.program,context))
        list(method())
        self.assertEqual(len(pairs['recipes']),(old_size+1)**2)
        self.assertEqual(len(pairs['recipes'])-count,2*old_size+1)
        assessed=[a for d in discoveries for completed in engine.resolve_results((d,),requirement) for a in engine.verify(completed)]
        self.assertTrue(any(a.rank[0]!=0 for a in assessed))
        self.assertTrue(all(a.scope==task.verification.scope for a in assessed))

    def test_boolean_four_operand_join_learns_through_rca(self):
        from v9_py.src.plugins import Definition, Argument, PrimitivePlugin
        from v9_py.src.primitives.boolean import BOOLEAN, boolean
        from v9_py.src.primitives.sequence import sequence
        from v9_py.src.objectives.exact_boolean import ExactBoolean
        from v9_py.src.representation import Discovery, Observations, ObservationScope
        from v9_py.src.workflow import Task
        from v9_py.task.costs import StructuralCosts
        sequences=sequence(4);kind=sequences.types[0].identity
        x=np.array([[bool(i & (1<<j)) for j in range(4)] for i in range(16)],dtype=np.int32)
        def prepare(request):
            for i in range(4):
                yield Discovery(hypotheses=(Hypothesis(Application(f'bit{i}',(Input(kind),),BOOLEAN)),))
        bits=tuple(Definition(f'bit{i}',(Argument(kind),),BOOLEAN,
            execute=lambda call,i=i:call.argument(0).values[:,i].astype(bool),prepare=prepare if i==0 else None) for i in range(4))
        task=Task(kind,BOOLEAN,BOOLEAN,
            Observations(ObservationScope('fit'),x,np.logical_xor.reduce(x,axis=1)),
            Observations(ObservationScope('verification'),x[::-1],np.logical_xor.reduce(x[::-1],axis=1)),
            (replace(sequences,definitions=()),replace(boolean,definitions=(boolean.definitions[2],)),PrimitivePlugin('bits',definitions=bits)),
            ExactBoolean(),Budget(work=300),StructuralCosts(),Value(BOOLEAN,False))
        engine=RCA(task,policies=RootMethods(service_width=4));state=engine.run()
        self.assertEqual(state.rank[0],0)
        self.assertEqual(state.program.definition,'xor')
        self.assertTrue(any(isinstance(arg,Application) and arg.definition=='xor' for arg in state.program.arguments))
