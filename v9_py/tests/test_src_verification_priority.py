from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.real import REAL
from v9_py.src.representation import (
    Assessment, Context, Discovery, Hypothesis, Investigation, ObservationScope, ProgramModification,
    RequirementEvidence, Value,
)
from v9_py.src.scheduler import Budget
from v9_py.src.telemetry import Telemetry
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task


def run_candidates(offers, *, fit=4., verification=.2):
    """Publish a controlled burst through one ordinary provider and drain the agenda."""
    task = squaring_task()
    task = replace(task, initial_program=Value(REAL, 0.),
        fit=replace(task.fit, targets=np.full_like(task.fit.targets, fit)),
        verification=replace(task.verification, targets=verification + np.linspace(-.02, .02, 64)),
        objective=replace(task.objective, target_mse=0.), budget=Budget(work=60))

    class OneSource(LearningPolicies):
        def investigations(self, state, task):
            yield "ordinary", Investigation("explore", Context(state.revision))

        def select_investigation(self, state, task, opportunities):
            return next((item for item in opportunities if item.key == "ordinary"),
                        opportunities[0] if opportunities else None)

    class Publisher(RCA):
        def investigate(self, investigation):
            for value, origin in offers:
                context = Context(self.state.revision)
                scope = task.fit.scope if origin is None or origin is False else origin
                term = Value(REAL, value)
                behavior = self.observe(term, scope)
                requirement = unranked if origin is False else self.derive_requirement(context, scope)
                evidence = RequirementEvidence(requirement, (context, task.fit), behavior)
                yield Discovery(evidence=(behavior,), hypotheses=(Hypothesis(term, context),),
                    modifications=(ProgramModification(context, term),), priority_evidence=evidence)

    # False denotes a plugin with no fitting rank. Its behavior still uses the full fitting scope.
    unranked = SimpleNamespace(scope=task.fit.scope, output_type=REAL)

    engine = Publisher(task, policies=OneSource(), telemetry=Telemetry())
    state = engine.run()
    assessments = [item for item in state.evidence if isinstance(item, Assessment)]
    return engine, assessments


class VerificationPriorityTests(TestCase):
    def test_later_fit_ranks_overtake_earlier_candidates_with_stable_ties(self):
        engine, assessments = run_candidates([(1., None), (5., None), (3., None), (4., None)])
        self.assertEqual([item.root.value for item in assessments], [4., 5., 3., 1.])
        self.assertEqual(engine.state.revision, 0)
        self.assertEqual(engine.agenda.services, engine.budget.services)

    def test_stronger_fit_can_lose_and_noisy_weaker_fit_can_commit(self):
        engine, assessments = run_candidates([(1., None), (4., None), (8., None)], verification=1.)
        self.assertEqual([item.root.value for item in assessments], [4., 1., 8.])
        self.assertGreater(assessments[0].rank, assessments[0].incumbent_rank)
        self.assertIs(engine.state.program, assessments[1].root)
        self.assertEqual(engine.state.revision, 1)
        self.assertEqual(assessments[-1].modification.context.revision, 1)
        self.assertIsNotNone(engine.telemetry.report()['progress']['first_verified_improvement'])
        self.assertIn(engine.computation.structural_key(Value(REAL, 8.)), engine.state.frontier.terms)
        self.assertGreater(engine.agenda.entries['ordinary'].benefit, 0.)
        self.assertEqual(engine.agenda.entries['verify'].benefit, 0.)

    def test_only_applicable_root_targets_can_keep_priority_after_reattachment(self):
        engine = RCA(replace(squaring_task(), budget=Budget(work=0)))
        engine.run()
        fit = engine.task.fit
        origin = Context(0)
        requirement = engine.derive_requirement(origin, fit.scope)
        behavior = engine.observe(Value(REAL, 1.), fit.scope)
        evidence = RequirementEvidence(requirement, (origin, fit), behavior)
        engine.state.revision += 1
        self.assertTrue(engine.applicable_priority(evidence, Context(1)))
        self.assertFalse(engine.applicable_priority(
            replace(evidence, context_key=(Context(0, (0,)), fit)), Context(1, (0,))))
        engine.task = replace(engine.task, fit=replace(fit, targets=fit.targets.copy()))
        self.assertFalse(engine.applicable_priority(evidence, Context(1)))

    def test_incomparable_scopes_take_turns(self):
        subset = ObservationScope('fit', (0, 2, 4))
        _, assessments = run_candidates([(8., None), (4., subset), (5., None), (1., subset)])
        self.assertEqual([item.root.value for item in assessments], [5., 4., 8., 1.])

    def test_fifo_turn_keeps_old_and_unranked_candidates_in_service(self):
        scope = ObservationScope('fit')
        engine, assessments = run_candidates([(12., False), (11., scope), (10., scope), (9., scope), (8., scope)])
        self.assertEqual([item.root.value for item in assessments], [12., 8., 9., 10., 11.])
        self.assertEqual(engine.telemetry.report()['verification_priority']['unranked'], 1)
        _, ranked_only = run_candidates([(12., None), (11., None), (10., None), (9., None), (8., None)])
        self.assertEqual([item.root.value for item in ranked_only], [8., 9., 10., 12., 11.])

    def test_refilling_a_drained_group_preserves_its_fifo_turn(self):
        task = squaring_task()
        task = replace(task, budget=Budget(work=0),
                       fit=replace(task.fit, targets=np.full_like(task.fit.targets, 4.)))
        engine = RCA(task)
        engine.run()
        engine.budget.limits = Budget(work=20)
        context = Context(0)
        requirement = engine.derive_requirement(context, task.fit.scope)
        engine.agenda.refresh(tuple(engine.investigation_offers()))
        source = engine.agenda.entries["ordinary"]

        def enqueue(value):
            term = Value(REAL, value)
            change = ProgramModification(context, term)
            behavior = engine.observe(term, task.fit.scope)
            evidence = RequirementEvidence(requirement, (context, task.fit), behavior)
            engine.enqueue_verification(change, evidence, Discovery(), source)

        engine.agenda.refresh(engine.verification_offers())
        for value in (12., 11., 10.):
            enqueue(value)
            engine.agenda.refresh(engine.verification_offers())
            self.assertEqual(next(engine.verification_candidates()).modifications[0].replacement.value, value)
        enqueue(9.)
        enqueue(8.)
        self.assertEqual(next(engine.verification_candidates()).modifications[0].replacement.value, 9.)

    def test_priority_preserves_overflow_and_deduplicates_the_same_edit(self):
        offers = [(value, None) for value in (12., 11., 10., 9., 8., 7., 6., 5., 4., 4.)]
        engine, assessments = run_candidates(offers)
        self.assertEqual(len(assessments), 9)
        self.assertEqual([item.root.value for item in assessments].count(4.), 1)
        self.assertIn(11., [item.root.value for item in assessments])
        key = engine.computation.structural_key(Value(REAL, 11.))
        self.assertIn(key, engine.state.frontier.terms)
        self.assertIn((key, engine.task.fit.scope, engine.task.fit), engine._behaviors)
        self.assertIn((key, engine.task.verification.scope, engine.task.verification), engine._behaviors)
        telemetry = engine.telemetry.report()['verification_priority']
        self.assertEqual((telemetry['evicted'], telemetry['duplicates']), (0, 1))
