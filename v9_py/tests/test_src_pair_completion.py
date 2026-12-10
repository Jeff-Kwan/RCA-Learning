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
        assessed=[a for d in discoveries for completed in engine.completed(d,requirement) for a in engine.verify(completed)]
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
