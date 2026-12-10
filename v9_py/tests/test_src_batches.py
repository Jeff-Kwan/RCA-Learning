from dataclasses import replace
from unittest import TestCase
from v9_py.src.policies import LearningPolicies
from v9_py.src.representation import Context, Discovery, ProgramModification
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task


class BatchTests(TestCase):
    def test_large_verification_batch_spends_one_event_per_candidate(self):
        class Batch(RCA):
            def investigate(self, investigation):
                yield Discovery(modifications=tuple(ProgramModification(Context(0), self.state.program) for _ in range(100)))
        engine = Batch(negation_task(Budget(work=1)), policies=LearningPolicies(service_width=3))
        state = engine.run()
        self.assertEqual(sum(hasattr(item, 'valid') for item in state.evidence), 3)
        self.assertEqual(engine.agenda.services, 1)
        self.assertEqual(state.revision, 0)

    def test_empty_batches_are_bounded_and_continue_without_replay(self):
        probes=[]
        class Batch(RCA):
            def investigate(self, investigation):
                for i in range(100):
                    probes.append((investigation.purpose, i))
                    yield Discovery()
        engine = Batch(negation_task(Budget(work=4)), policies=LearningPolicies(service_width=3))
        engine.run()
        self.assertEqual(len(probes),12)
        self.assertEqual(len(set(probes)),12)
        self.assertEqual(engine.agenda.services,4)

    def test_one_capability_exhausting_does_not_exhaust_other_methods(self):
        from v9_py.src.plugins import Definition
        from v9_py.src.primitives.boolean import BOOLEAN, boolean
        from v9_py.src.representation import Application, Hypothesis
        calls=[]
        def exhausted(request):
            calls.append('empty')
            yield Discovery(status='exhausted')
            raise AssertionError('Exhausted capability resumed')
        def solving(request):
            calls.append('solve')
            yield Discovery(hypotheses=(Hypothesis(Application('not',(request.hypothesis.structure,),BOOLEAN),request.hypothesis.context),))
        task=negation_task(Budget(work=5))
        first=replace(boolean.definitions[0],propose=exhausted,join=solving)
        task=replace(task,language=(replace(boolean,definitions=(first,)),))
        class Directed(LearningPolicies):
            def investigations(self,state,task):
                return ((key,work) for key,work in super().investigations(state,task) if key==('directed',()))
        engine=RCA(task,policies=Directed(service_width=2));state=engine.run()
        self.assertEqual(calls,['empty','solve'])
        self.assertEqual(state.rank[0],0)
        self.assertEqual(engine.agenda.services,1)
