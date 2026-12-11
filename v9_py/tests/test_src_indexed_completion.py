from dataclasses import replace
from unittest import TestCase
import numpy as np
from v9_py.src.objectives.exact_match import ExactMatch, integer_loss
from v9_py.src.primitives.integer import INTEGER, integer, integer_type
from v9_py.src.primitives.sequence import sequence
from v9_py.src.primitives.matching import raw_index, signature
from v9_py.src.representation import Application, Context, Hypothesis, Input, Observations, ObservationScope, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA, Task
from v9_py.src.policies import LearningPolicies
from v9_py.task.costs import StructuralCosts


def task_for(target, budget=100, width=2):
    plugin=sequence(width)
    rng=np.random.default_rng(59)
    x=rng.integers(-5,6,(12,width),dtype=np.int32)
    y=rng.integers(-5,6,(16,width),dtype=np.int32)
    return Task(plugin.types[0].identity,INTEGER,INTEGER,
        Observations(ObservationScope('fit'),x,target(x)),
        Observations(ObservationScope('verification'),y,target(y)),
        (integer,plugin),ExactMatch(integer_type,integer_loss),Budget(work=budget),StructuralCosts(),Value(INTEGER,0))


class IndexedCompletionTests(TestCase):
    def test_indexed_learning_survives_eviction(self):
        task = task_for(lambda x: x[:, 0] - x[:, 1], 200)
        task = replace(task, budget=replace(task.budget, cache_bytes=256))
        engine = RCA(task, policies=LearningPolicies(service_width=4))
        state = engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertGreater(engine._behaviors.payloads.evictions, 0)
        self.assertLessEqual(engine._behaviors.payloads.peak, 256)
        np.testing.assert_array_equal(engine.observe(state.program, task.verification.scope).values,
                                      task.verification.targets)

    def test_preparation_and_integer_inverse_learning(self):
        for name,target in (("int.add",lambda x:x[:,0]+x[:,1]),("int.sub",lambda x:x[:,0]-x[:,1]),("int.absdiff",lambda x:abs(x[:,0]-x[:,1])),("int.minimum",lambda x:np.minimum(x[:,0],x[:,1]))):
            task=task_for(target,200)
            task=replace(task, language=(replace(integer,definitions=tuple(d for d in integer.definitions if d.name==name)),
                                        replace(task.language[1],definitions=task.language[1].definitions[:1])))
            class DirectedPreparation(LearningPolicies):
                def investigations(self, state, task):
                    return ((key, work) for key, work in super().investigations(state, task)
                            if work.purpose == 'prepare' or key == ('directed', ()))
            engine=RCA(task,policies=DirectedPreparation(service_width=4))
            state=engine.run()
            self.assertTrue(task.objective.satisfied(state.rank),state.rank)
            np.testing.assert_array_equal(engine.observe(state.program,task.verification.scope).values,task.verification.targets)

    def test_index_reuse_rows_identity_aliases_and_reclamation(self):
        task=task_for(lambda x:x[:,0],100)
        engine=RCA(task);engine.run()
        def bank(scope):
            requirement=engine.derive_requirement(Context(engine.state.revision),scope)
            request=engine.request(requirement)
            iterator=raw_index(request,INTEGER,signature)
            while True:
                try:next(iterator)
                except StopIteration as stop:return stop.value
        first=bank(task.fit.scope)
        count=len(first.entries)
        self.assertIs(bank(task.fit.scope),first)
        self.assertEqual(len(first.entries),count)
        alias=Application('int.add',(engine.state.program,Value(INTEGER,0)),INTEGER)
        engine.state.frontier.remember(alias)
        behavior=engine.observe(alias,task.fit.scope)
        self.assertIs(bank(task.fit.scope),first)
        self.assertGreaterEqual(len(first.buckets[signature(behavior.values)]),2)
        reversed_scope=ObservationScope('fit',tuple(reversed(range(12))))
        self.assertIsNot(bank(reversed_scope),first)
        state=engine.state
        engine._indexes.clear()
        self.assertTrue(state.frontier.terms)
        np.testing.assert_array_equal(engine.observe(state.program,task.verification.scope).values,task.verification.targets)

    def test_wrapping_inverse_preserves_original_loss(self):
        task=task_for(lambda x:x[:,0],0)
        engine=RCA(task);engine.run()
        from v9_py.src.primitives.matching import InverseRequirement
        target=np.array([-(2**31)],dtype=np.int32)
        req=ExactMatch(integer_type,integer_loss).requirement(Observations(ObservationScope('tiny'),target,target),INTEGER)
        known=np.array([2**31-1],dtype=np.int32)
        inverse=InverseRequirement(req,known,np.add,INTEGER)
        np.testing.assert_array_equal(inverse.loss(np.array([1],dtype=np.int32)),[0])

    def test_sequence_inverse_uses_the_same_lifecycle(self):
        plugin=sequence(2);kind=plugin.types[0]
        task=task_for(lambda x:x[:,0],100)
        source=Input(kind.identity)
        shifted=Application('seq2.shift',(source,Value(INTEGER,1)),kind.identity)
        def target(x):
            right=np.zeros_like(x);right[:,1:]=x[:,:-1]
            return x-right
        task=replace(task,target_type=kind.identity,output_type=kind.identity,initial_program=shifted,
            objective=ExactMatch(kind,integer_loss),fit=replace(task.fit,targets=target(task.fit.inputs)),
            verification=replace(task.verification,targets=target(task.verification.inputs)))
        engine=RCA(task,policies=LearningPolicies(service_width=4));state=engine.run()
        self.assertEqual(state.rank[0],0)

    def test_failed_exact_lookup_still_proposes_useful_approximation(self):
        task=task_for(lambda x:x[:,0]+x[:,1]+1,200)
        addition=replace(next(d for d in integer.definitions if d.name=='int.add'),prepare=None,join=None)
        task=replace(task,language=(replace(integer,definitions=(addition,)),
            replace(task.language[1],definitions=task.language[1].definitions[:1])))
        class Methods(LearningPolicies):
            def investigations(self,state,task):
                return ((key,work) for key,work in super().investigations(state,task)
                        if work.purpose=='prepare' or key==('directed',()))
        engine=RCA(task,policies=Methods(service_width=4));state=engine.run()
        improvements=[item for item in state.evidence if hasattr(item,'valid') and item.valid
                      and item.rank is not None and item.rank[0]==1 and item.rank < item.incumbent_rank]
        self.assertTrue(improvements)
        self.assertLess(state.rank[1],1.01)
        self.assertGreater(state.revision,0)

    def test_observation_identity_and_semantic_rebinding_cannot_reuse_old_index(self):
        from v9_py.src.language import Language
        task=task_for(lambda x:x[:,0],100)
        engine=RCA(task);engine.run()
        first=engine.index(task.fit.scope,('probe',),dict)
        changed=replace(task.fit,inputs=task.fit.inputs[::-1],targets=task.fit.targets[::-1])
        engine.task=replace(task,fit=changed)
        self.assertIsNot(engine.index(changed.scope,('probe',),dict),first)
        conflicting=replace(integer,definitions=(replace(integer.definitions[0],execute=lambda call:None),))
        with self.assertRaisesRegex(ValueError,'Conflicting definition'):
            Language.assemble((conflicting,),inherited=engine.state.language)
