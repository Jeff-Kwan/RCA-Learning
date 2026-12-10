from dataclasses import replace
from unittest import TestCase
import numpy as np
from v9_py.src.primitives.boolean import BOOLEAN, boolean, BooleanLossRequirement, _logical_pullback
from v9_py.src.primitives.real import REAL, real, real_choice
from v9_py.src.plugins import Definition, Argument, PrimitivePlugin
from v9_py.src.representation import Application, Behavior, Context, Input, ObservationScope, Slot, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task
from v9_py.task.negation import negation_task


class MaskedCompletionTests(TestCase):
    def test_logical_masks_preserve_losses_on_unconstrained_rows(self):
        scope=ObservationScope('fit')
        req=BooleanLossRequirement(scope,np.array([0.,2.,0.]),np.array([1.,0.,0.]))
        known=Behavior(Input(BOOLEAN),scope,np.array([False,True,True]))
        for operation in (np.logical_and,np.logical_or,np.logical_xor):
            pulled=_logical_pullback(operation,req,1,{0:known})
            self.assertEqual(pulled.guarantee,'loss')
            for values in (np.array([False,True,False]),np.array([True,False,True])):
                np.testing.assert_array_equal(pulled.requirement.loss(values),req.loss(operation(known.values,values)))

    def test_conditional_pullback_fits_only_routed_observations(self):
        task=squaring_task()
        gate=Definition('positive',(Argument(REAL),),BOOLEAN,execute=lambda call:call.argument(0).values>0)
        x=Input(REAL)
        root=Application('choose_real',(Application('positive',(x,),BOOLEAN),x,Value(REAL,0.)),REAL)
        task=replace(task,language=task.language+(boolean,real_choice, PrimitivePlugin('gate',definitions=(gate,))),
            initial_program=root,budget=Budget(work=0),fit=replace(task.fit,targets=np.where(task.fit.inputs>0,2*task.fit.inputs+1,0)))
        engine=RCA(task);engine.run()
        req=engine.computation.derive_requirement(root,(1,),task.objective.requirement(task.fit,REAL),task.fit)
        self.assertEqual(req.specialization.guarantee,'minimizer')
        self.assertEqual(req.specialization.requirement.scope.rows,tuple(np.flatnonzero(task.fit.inputs>0)))
        engine.budget.limits=Budget(work=5)
        request=engine.request(req)
        self.assertEqual(len(request.observations.inputs),len(req.specialization.requirement.scope.rows))
        self.assertTrue((request.observations.inputs>0).all())

    def test_masked_logical_completion_learns_complementary_operands(self):
        from v9_py.tests.test_src_pair_completion import RootMethods
        for name,target in (('both',False),('either',True)):
            task=negation_task(Budget(work=50))
            logical=next(d for d in boolean.definitions if d.name==name)
            negation=replace(boolean.definitions[0],propose=None)
            task=replace(task,initial_program=Application('not',(Input(BOOLEAN),),BOOLEAN),
                language=(replace(boolean,definitions=(negation,logical)),),
                fit=replace(task.fit,targets=np.full(len(task.fit.inputs),target)),
                verification=replace(task.verification,targets=np.full(len(task.verification.inputs),target)))
            engine=RCA(task,policies=RootMethods(service_width=4));state=engine.run()
            self.assertEqual(state.rank[0],0)
            self.assertEqual(state.program.definition,name)

    def test_routed_fitting_and_staged_verification_never_evaluate_inactive_branch(self):
        from v9_py.src.objectives.squared_error import SquaredError
        from v9_py.src.policies import LearningPolicies
        def positive_sqrt(call):
            values=call.argument(0).values
            if np.any(values<=0):raise ValueError('Inactive negative row executed')
            return np.sqrt(values)
        gate=Definition('positive',(Argument(REAL),),BOOLEAN,execute=lambda call:call.argument(0).values>0)
        sqrt=Definition('positive_sqrt',(Argument(REAL),),REAL,execute=positive_sqrt)
        x=Input(REAL);branch=Application('positive_sqrt',(x,),REAL)
        root=Application('choose_real',(Application('positive',(x,),BOOLEAN),branch,Value(REAL,0.)),REAL)
        task=squaring_task()
        fit=np.array([-4.,-1.,1.,4.,9.,16.]);verify=np.array([-9.,-1.,4.,9.,16.,25.])
        def target(values):
            outputs=np.zeros_like(values);active=values>0
            outputs[active]=2*np.sqrt(values[active])+1
            return outputs
        task=replace(task,initial_program=root,language=(real,boolean,real_choice,PrimitivePlugin('routed',definitions=(gate,sqrt))),
            fit=replace(task.fit,inputs=fit,targets=target(fit)),
            verification=replace(task.verification,inputs=verify,targets=target(verify)),
            objective=SquaredError(0.),budget=Budget(work=100))
        class BranchOnly(LearningPolicies):
            def investigations(self,state,task):
                return ((key,work) for key,work in super().investigations(state,task) if key==('directed',(1,)))
        engine=RCA(task,policies=BranchOnly(service_width=4,observation_rows=2));state=engine.run()
        self.assertEqual(state.rank[0],0)
        self.assertEqual(state.program.arguments[1].definition,'affine')

    def test_coupled_losses_use_replay_not_a_false_rowwise_guarantee(self):
        class Coupled:
            scope=ObservationScope('coupled')
            output_type=BOOLEAN
            def loss(self,values):
                return np.full(len(values),float(np.sum(values)**2))
        req=Coupled()
        known=Behavior(Input(BOOLEAN),req.scope,np.array([True,False,True]))
        pulled=_logical_pullback(np.logical_xor,req,1,{0:known})
        self.assertEqual(pulled.guarantee,'loss')
        for values in (np.array([False,True,True]),np.array([True,False,True])):
            np.testing.assert_array_equal(pulled.requirement.loss(values),req.loss(np.logical_xor(known.values,values)))
        self.assertNotIsInstance(pulled.requirement,BooleanLossRequirement)
