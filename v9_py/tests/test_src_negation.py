from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.language import Language
from v9_py.src.plugins import Argument, Definition
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.boolean import BOOLEAN, boolean
from v9_py.src.representation import Application, Assessment, Discovery, Input, Slot, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task
from v9_py.task.squaring import squaring_task


class SeedConstructionTests(TestCase):
    def test_fit_match_must_improve_the_complete_program(self):
        task = negation_task()
        targets = task.verification.inputs.copy()
        targets[0] = ~targets[0]
        verification = replace(task.verification, targets=targets)
        task = replace(task, verification=verification)
        engine = RCA(task)
        state = engine.run()

        candidate, = (item for item in state.evidence
                      if isinstance(item, Assessment) and item.root.definition == "not")
        self.assertEqual(candidate.scope, verification.scope)
        self.assertTrue(np.array_equal(candidate.evidence[0].values, task.fit.targets))
        self.assertGreater(candidate.rank, candidate.incumbent_rank)
        self.assertIs(state.program, task.initial_program)
        self.assertEqual(state.revision, 0)
        self.assertEqual(engine.budget.services, 1)

    def test_fit_mismatch_can_commit_a_partial_verified_improvement(self):
        task = negation_task()
        fit = replace(task.fit, targets=task.fit.inputs)
        targets = task.verification.targets.copy()
        targets[0] = task.verification.inputs[0]
        verification = replace(task.verification, targets=targets)
        task = replace(task, fit=fit, verification=verification)
        state = RCA(task).run()

        candidate, = (item for item in state.evidence
                      if isinstance(item, Assessment) and item.root.definition == "not")
        self.assertFalse(np.array_equal(candidate.evidence[0].values, fit.targets))
        self.assertLess(candidate.rank, candidate.incumbent_rank)
        self.assertIs(state.program, candidate.root)
        self.assertFalse(task.objective.satisfied(state.rank))
        self.assertEqual(state.revision, 1)

    def test_expiry_before_verification_finishes_keeps_incumbent(self):
        clock = 0.0
        task = negation_task(Budget(cpu=1))
        original_loss = task.objective.loss

        def expire_on_candidate(outputs, targets):
            nonlocal clock
            loss = original_loss(outputs, targets)
            if not loss.any():
                clock = 1.0
            return loss

        engine = RCA(task)
        with (patch("v9_py.src.scheduler.process_time", side_effect=lambda: clock),
              patch.object(task.objective, "loss", side_effect=expire_on_candidate)):
            state = engine.run()

        self.assertTrue(any(isinstance(item, Discovery) and item.modifications
                            for item in state.evidence))
        self.assertFalse(any(isinstance(item, Assessment) for item in state.evidence))
        self.assertIs(state.program, task.initial_program)
        self.assertEqual(state.revision, 0)
        self.assertEqual(engine.budget.services, 1)

    def test_policy_can_continue_and_a_new_revision_reactivates_the_offer(self):
        class ContinueThroughSatisfaction(LearningPolicies):
            def continue_investigation(self, investigation, state, task, assessments):
                return True

            def should_stop(self, state, task):
                return False

        engine = RCA(negation_task(Budget(work=3)), policies=ContinueThroughSatisfaction())
        state = engine.run()

        attempted = [(hypothesis.context.revision, hypothesis.structure.definition)
                     for item in state.evidence if isinstance(item, Discovery)
                     for hypothesis in item.hypotheses]
        # One service now pays for reusable indexing rather than another candidate.
        self.assertEqual([revision for revision, _ in attempted], [0, 1])
        self.assertEqual([item.modification.context.revision for item in state.evidence
                          if isinstance(item, Assessment)], [0, 1])
        self.assertEqual(state.revision, 1)
        self.assertEqual(engine.budget.services, 3)
        self.assertTrue(engine.agenda.eligible())

    def test_signature_checks_parameter_bindings_and_slot_roles(self):
        definition = Definition("configured", (Argument(BOOLEAN, "parameter"),), BOOLEAN)
        language = Language.assemble((replace(boolean, definitions=(definition,)),))
        computation = Computation(language, BOOLEAN)
        bound = Application("configured", (Value(BOOLEAN, True),), BOOLEAN)
        slot = Application("configured", (Slot(0, BOOLEAN, "parameter"),), BOOLEAN)

        self.assertEqual(computation.validate(bound), BOOLEAN)
        self.assertEqual(computation.validate(slot, allow_slots=True), BOOLEAN)
        with self.assertRaisesRegex(ValueError, "slot role"):
            computation.validate(Application("configured", (Slot(0, BOOLEAN, "operand"),), BOOLEAN),
                                 allow_slots=True)
        with self.assertRaisesRegex(ValueError, "bound parameter"):
            computation.validate(Application("configured", (Input(BOOLEAN),), BOOLEAN))

    def test_nonzero_residual_uses_fit_evidence_and_commits(self):
        task = squaring_task()
        engine = RCA(task)
        state = engine.run()

        candidate, = (item for item in state.evidence if isinstance(item, Assessment))
        self.assertEqual(tuple(item.scope for item in candidate.evidence),
                         (task.fit.scope, task.verification.scope))
        self.assertIs(state.program, candidate.root)
        self.assertEqual(state.program.definition, "mul")
        self.assertEqual(state.revision, 1)
        self.assertGreater(state.rank[0], 0)
        self.assertTrue(task.objective.satisfied(state.rank))
