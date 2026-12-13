from dataclasses import replace
from unittest import TestCase
from v9_py.src.policies import LearningPolicies
from v9_py.src.representation import Context, Discovery, ProgramModification
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task


class BatchTests(TestCase):
    def test_batch_width_preserves_candidates_priority_and_work_without_republishing_evidence(self):
        from v9_py.src.primitives.boolean import BOOLEAN
        from v9_py.src.representation import Hypothesis, RequirementEvidence, Value

        task = negation_task(Budget(work=0))
        engine = RCA(task)
        engine.run()
        engine.budget.limits = Budget(work=10)
        context = Context(0)
        requirement = engine.derive_requirement(context, task.fit.scope)
        left, right = (Value(BOOLEAN, value) for value in (False, True))
        behavior = engine.observe(right, task.fit.scope)
        evidence = RequirementEvidence(requirement, (context, task.fit), behavior)
        changes = tuple(ProgramModification(context, term) for term in (left, right))
        hypothesis = Hypothesis(right)

        def split(width):
            if width == 1:
                return tuple(Discovery(
                    evidence=(behavior,) if i == 0 else (), hypotheses=(hypothesis,) if i == 0 else (),
                    modifications=(change,), priority_evidence=evidence if i == 1 else None)
                    for i, change in enumerate(changes))
            return (Discovery(evidence=(behavior,), hypotheses=(hypothesis,), modifications=changes,
                              priority_evidence=evidence, work=len(changes)),)

        singles, batch = (tuple(engine.resolve_results(split(width))) for width in (1, 2))
        self.assertEqual([item.modifications for item in batch], [item.modifications for item in singles])
        self.assertEqual([item.priority_evidence for item in batch], [None, evidence])
        self.assertEqual([item.evidence for item in batch], [(behavior,), ()])
        self.assertEqual([item.hypotheses for item in batch], [(hypothesis,), ()])
        self.assertEqual(sum(item.work for item in batch), sum(item.work for item in singles))

    def test_capability_batch_resolves_edits_without_replaying_evidence_or_work(self):
        from v9_py.src.primitives.boolean import BOOLEAN
        from v9_py.src.representation import Hypothesis, Value

        engine = RCA(negation_task(Budget(work=0)))
        engine.run()
        engine.budget.limits = Budget(work=10)
        context = Context(0)
        fit = engine.task.fit
        requirement = engine.derive_requirement(context, fit.scope)
        first, second = (Value(BOOLEAN, value) for value in (False, True))
        evidence = engine.observe(second, fit.scope)

        def findings():
            yield Discovery(evidence=(evidence,), modifications=(ProgramModification(context, first),),
                            hypotheses=(Hypothesis(second, context),), work=7, status="exhausted")
            self.fail("An exhausted capability was resumed")

        events = list(engine.resolve_results(findings(), requirement))
        self.assertEqual([event.work for event in events], [7, 1, 1])
        self.assertEqual(events[0].evidence, (evidence,))
        self.assertFalse(events[0].modifications)
        self.assertEqual([event.modifications[0].replacement for event in events[1:]], [first, second])
        self.assertTrue(all(event.status == "pending" for event in events))

    def test_service_retains_a_resolved_edit_structure_once(self):
        from unittest.mock import patch
        from v9_py.src.primitives.boolean import BOOLEAN
        from v9_py.src.representation import Hypothesis, Value

        term = Value(BOOLEAN, True)

        class Publisher(RCA):
            def investigate(self, investigation):
                context = Context(self.state.revision)
                edit = ProgramModification(context, term)
                yield Discovery(evidence=(self.observe(term, self.task.fit.scope),),
                                hypotheses=(Hypothesis(term, context),), modifications=(edit,))

        engine = Publisher(negation_task(Budget(work=0)))
        engine.run()
        engine.budget.limits = Budget(work=1)
        engine.agenda.refresh(engine.investigation_offers())
        frontier = engine.state.frontier
        with patch.object(frontier, "remember", wraps=frontier.remember) as remember:
            engine.step(engine.agenda.entries["ordinary"])
        remember.assert_called_once_with(term)

    def test_contextual_batch_sites_share_one_agenda_entry_and_rotate(self):
        from v9_py.src.primitives.real import REAL, real, real_addition
        from v9_py.src.representation import Application, Input, Value
        from v9_py.task.squaring import squaring_task

        calls = []

        def counted(name):
            def batch(request):
                path = request.hypothesis.context.path
                calls.append((name, path))
                seen = request.index((name, path), list)
                if not seen:
                    seen.append(True)
                    return Discovery()
            return batch

        class ProposalsOnly(RCA):
            def investigation_offers(self):
                return ((key, work) for key, work in super().investigation_offers()
                        if work.purpose == "propose")

        plugins = tuple(replace(plugin, definitions=tuple(
            replace(item, propose_batch=counted(item.name)) if item.name in ("mul", "add") else item
            for item in plugin.definitions)) for plugin in (real, real_addition))
        root = Application("mul", (Input(REAL), Value(REAL, 2.)), REAL)
        task = replace(squaring_task(), initial_program=root, budget=Budget(work=30),
                       language=plugins)
        engine = ProposalsOnly(task)
        engine.run()
        self.assertEqual(set(engine.agenda.entries), {("propose", ("directed", ())), ("propose", "contextual")})
        paths = [path for _, path in calls if path]
        self.assertEqual(paths[:4], [(0,), (1,), (0,), (1,)])
        self.assertEqual({name for name, path in calls if not path}, {"mul", "add"})
        self.assertTrue(all(item.resolved for item in engine.agenda.entries.values()))

    def test_large_duplicate_batch_verifies_the_edit_only_once(self):
        class Batch(RCA):
            def investigate(self, investigation):
                yield Discovery(modifications=tuple(ProgramModification(Context(0), self.state.program) for _ in range(100)))
        engine = Batch(negation_task(Budget(work=2)), policies=LearningPolicies(service_width=3))
        state = engine.run()
        self.assertEqual(sum(hasattr(item, 'valid') for item in state.evidence), 1)
        self.assertEqual(engine.agenda.services, 2)
        self.assertEqual(state.revision, 0)

    def test_empty_batches_are_bounded_and_continue_without_replay(self):
        from v9_py.src.primitives.boolean import boolean
        probes=[]
        class Batch(RCA):
            def investigate(self, investigation):
                for i in range(100):
                    probes.append((investigation.purpose, i))
                    yield Discovery()
        task = replace(negation_task(Budget(work=4)), language=(replace(boolean, definitions=()),))
        engine = Batch(task, policies=LearningPolicies(service_width=3))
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
        self.assertEqual(engine.agenda.services,2)

    def test_root_replacement_progress_leaves_room_for_fresh_requests(self):
        import numpy as np

        from v9_py.src.plugins import Definition
        from v9_py.src.primitives.real import REAL, real
        from v9_py.src.representation import Hypothesis, Input, Value
        from v9_py.task.squaring import squaring_task

        events = []
        requests = []

        def propose(request):
            parent = request.hypothesis
            requests.append(parent)
            events.append("proposal")
            if len(requests) == 1:
                return Discovery(work=4)
            elif len(requests) == 2:
                return Discovery(hypotheses=(Hypothesis(Value(REAL, 1.5), parent.context),))

        class Directed(LearningPolicies):
            def investigations(self, state, task):
                return ((key, work) for key, work in super().investigations(state, task)
                        if key == ("directed", ()))

            def select_investigation(self, state, task, opportunities):
                return next((item for item in opportunities if item.key == "verify"),
                            super().select_investigation(state, task, opportunities))

        class Recording(RCA):
            def initialize(self):
                state = super().initialize()
                for value in range(10, 100):
                    state.frontier.remember(Value(REAL, float(value)))
                return state

            def complete(self, hypothesis, requirement, **kwargs):
                term = hypothesis.structure
                if isinstance(term, Input) or isinstance(term, Value) and term.value != 1.5:
                    events.append("input" if isinstance(term, Input) else term.value)
                yield from super().complete(hypothesis, requirement, **kwargs)

        task = squaring_task()
        definition = Definition("provider", (), REAL, execute=lambda call: np.zeros(call.size), propose_batch=propose)
        fit, verification = (replace(part, inputs=np.full_like(part.inputs, -1.),
                                    targets=np.full_like(part.targets, 2.))
                             for part in (task.fit, task.verification))
        task = replace(task, fit=fit, verification=verification, budget=Budget(work=12),
                       language=(replace(real, definitions=(definition,)),), initial_program=Value(REAL, 0.))
        engine = Recording(task, policies=Directed())
        state = engine.run()
        self.assertEqual([event for event in events if event != "proposal"][:3], ["input", 10., 11.])
        self.assertIn("proposal", events[:2])
        self.assertLess(events.index("proposal", 2), events.index(11.))
        self.assertEqual([request.context.revision for request in requests], [0, 0, 1])
        self.assertEqual(requests[-1].structure.value, 1.5)
        self.assertEqual(state.rank[0], .25)
        self.assertEqual(engine.agenda.services, 12)
        proposal = engine.agenda.entries[("propose", ("directed", ()))]
        self.assertTrue(proposal.resolved)
        self.assertEqual(proposal.expenditure, 6)
