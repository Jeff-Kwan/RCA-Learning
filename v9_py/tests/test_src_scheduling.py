from dataclasses import replace
from unittest import TestCase

from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.boolean import boolean
from v9_py.src.representation import Context, Discovery, Investigation
from v9_py.src.scheduler import Agenda, Budget
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task


class SchedulingTests(TestCase):
    def test_withdrawal_reactivation_and_once_per_service_accounting(self):
        agenda = Agenda()
        policy = LearningPolicies()
        offers = [(name, Investigation("explore", Context(0), revision=0)) for name in ("a", "b")]
        agenda.refresh(offers)
        first = policy.select_investigation(None, None, agenda.eligible())
        agenda.finish(first, revision=0, gain=2., status="exhausted")
        agenda.refresh(offers[:1])
        self.assertEqual(agenda.eligible(), ())
        agenda.refresh([("a", replace(offers[0][1], revision=1)), offers[1]])
        second = policy.select_investigation(None, None, agenda.eligible())
        self.assertEqual(second.key, "b")
        agenda.finish(second, revision=0, gain=None, status="pending")
        self.assertEqual([item.services for item in agenda.entries.values()], [1, 1])
        self.assertEqual(agenda.services, 2)
        self.assertEqual(policy.select_investigation(None, None, agenda.eligible()).key, "a")

    def test_pending_work_survives_pool_growth_and_both_methods_receive_service(self):
        class KeepWorking(LearningPolicies):
            def should_stop(self, state, task):
                return False

        engine = RCA(negation_task(Budget(work=8)), policies=KeepWorking())
        engine.run()
        self.assertGreater(engine.agenda.entries["ordinary"].services, 1)
        self.assertGreater(engine.agenda.entries[("directed", ())].services, 0)
        self.assertEqual(sum(item.services for item in engine.agenda.entries.values()), 8)
        self.assertEqual(engine.agenda.services, engine.budget.services)

    def test_exhausted_work_terminates_without_a_time_limit(self):
        task = negation_task(Budget(work=100))
        task = replace(task, language=(replace(boolean, definitions=()),))
        engine = RCA(task)
        state = engine.run()
        self.assertIs(state.program, task.initial_program)
        self.assertLess(engine.budget.services, 100)
        self.assertEqual(engine.agenda.eligible(), ())

    def test_evidence_only_batches_continue_without_duplicate_service_credit(self):
        class EvidenceRCA(RCA):
            def investigate(self, investigation):
                yield Discovery()
                yield Discovery()

        task = replace(negation_task(Budget(work=6)), language=(replace(boolean, definitions=()),))
        engine = EvidenceRCA(task)
        engine.run()
        self.assertEqual(engine.agenda.services, 6)
        self.assertTrue(all(item.services == 3 for item in engine.agenda.entries.values()))
        self.assertEqual(engine.agenda.eligible(), ())

    def test_productivity_changes_allocation_without_starving_waiting_work(self):
        agenda, policy = Agenda(), LearningPolicies()
        offers = [(name, Investigation("complete", Context(0), revision=0)) for name in ('productive', 'waiting')]
        agenda.refresh(offers)
        for _ in range(20):
            item = policy.select_investigation(None, None, agenda.eligible())
            agenda.finish(item, revision=0, gain=1. if item.key == 'productive' else None, status='pending')
        productive, waiting = agenda.entries.values()
        self.assertGreater(productive.services, waiting.services)
        self.assertGreater(waiting.services, 0)
        self.assertEqual(productive.services + waiting.services, 20)
