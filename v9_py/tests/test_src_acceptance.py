from dataclasses import replace
from unittest import TestCase
import numpy as np
from v9_py.src.representation import AcceptanceConstraint, Application, Context, Discovery, Input, ProgramModification, Value
from v9_py.src.primitives.boolean import BOOLEAN, boolean
from v9_py.src.primitives.product import product, independent_constraints
from v9_py.src.objectives.exact_match import ExactMatch, boolean_loss, product_loss
from v9_py.src.policies import LearningPolicies
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task


class AcceptanceTests(TestCase):
    def test_fitting_constraint_is_explicit_and_cannot_be_bypassed(self):
        task=negation_task(Budget(work=1))
        task=replace(task,fit=replace(task.fit,targets=task.fit.inputs))
        self.assertEqual(RCA(task).run().revision,1)
        constraint=AcceptanceConstraint('fit-exact',task.fit.scope,np.array_equal)
        state=RCA(replace(task,constraints=(constraint,))).run()
        self.assertEqual(state.revision,0)
        self.assertTrue(state.feasible)

    def test_established_obligation_survives_aggregate_improvement(self):
        base=negation_task(Budget(work=3))
        pair=product(boolean.types[0],boolean.types[0])
        kind=pair.types[0]
        name=pair.definitions[0].name
        initial=Application(name,(Input(BOOLEAN),Value(BOOLEAN,False)),kind.identity)
        fit=(base.fit.inputs,np.ones(len(base.fit.inputs),dtype=bool))
        verify=(base.verification.inputs,np.ones(len(base.verification.inputs),dtype=bool))
        task=replace(base,target_type=kind.identity,output_type=kind.identity,language=(boolean,pair),
            initial_program=initial,fit=replace(base.fit,targets=fit),verification=replace(base.verification,targets=verify),
            objective=ExactMatch(kind,product_loss(boolean_loss,boolean_loss)),
            constraints=independent_constraints(base.verification.scope,(boolean.types[0],boolean.types[0])))
        bad=Application(name,(Value(BOOLEAN,False),Value(BOOLEAN,True)),kind.identity)
        good=Application(name,(Input(BOOLEAN),Value(BOOLEAN,True)),kind.identity)
        class Offers(RCA):
            def investigate(self, investigation):
                for term in (bad,good):
                    yield Discovery(modifications=(ProgramModification(Context(self.state.revision),term),))
        engine=Offers(task,policies=LearningPolicies(service_width=2));state=engine.run()
        self.assertTrue(task.objective.satisfied(state.rank))
        self.assertEqual(state.established,{('component',0),('component',1)})
        rejected=[item for item in state.evidence if hasattr(item,'valid') and not item.valid]
        self.assertTrue(rejected)
        self.assertEqual(state.revision,1)
        unconstrained=Offers(replace(task,constraints=()),policies=LearningPolicies(service_width=1)).run()
        self.assertEqual(unconstrained.established,frozenset())
