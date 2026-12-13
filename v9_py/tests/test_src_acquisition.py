from dataclasses import replace
from unittest import TestCase

import numpy as np

from v9_py.src.objectives.squared_error import SquaredError
from v9_py.src.objectives.exact_boolean import ExactBoolean
from v9_py.src.policies import LearningPolicies
from v9_py.src.representation import Application, Context, Discovery, Hypothesis, ProgramModification, Input, Value
from v9_py.src.primitives.real import REAL
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task


class AcquisitionTests(TestCase):
    def test_incremental_losses_equal_full_and_do_not_count_rows_twice(self):
        for objective in (SquaredError(0), ExactBoolean()):
            comparison = objective.comparison(4, (2, 100), 1, 0)
            comparison.add((0, 1), np.array([0., 1.]))
            comparison.add((0, 1), np.array([0., 1.]))
            self.assertEqual(comparison.seen.sum(), 2)
            self.assertFalse(comparison.seen.all())
            comparison.add((2, 3), np.array([1., 0.]))
            np.testing.assert_array_equal(comparison.losses, [0, 1, 1, 0])
            with self.assertRaises(ValueError):
                comparison.add((0,), np.array([2.]))

    def test_easy_rejection_uses_less_evidence_and_expiry_keeps_incumbent(self):
        task = squaring_task()
        class OneCandidate(RCA):
            def investigate(self, investigation):
                yield Discovery(modifications=(ProgramModification(Context(self.state.revision),
                    self.candidate),))
        for candidate, expected in [(Value(REAL, 100.), 8),
                                    (Application('mul', (Input(REAL), Input(REAL)), REAL), 64)]:
            engine = OneCandidate(replace(task, budget=Budget(work=40)),
                                  policies=LearningPolicies(observation_rows=8))
            engine.candidate = candidate
            state = engine.run()
            scopes = {scope for key, scope, obs in engine._behaviors
                      if key == engine.computation.structural_key(candidate) and scope.rows is not None}
            observed = set(row for scope in scopes for row in scope.rows)
            self.assertEqual(len(observed), expected)
            if expected == 64:
                self.assertTrue(task.objective.satisfied(state.rank))
        engine = OneCandidate(replace(task, budget=Budget(work=1)),
                              policies=LearningPolicies(observation_rows=8))
        engine.candidate = Application('mul', (Input(REAL), Input(REAL)), REAL)
        self.assertIs(engine.run().program, task.initial_program)

    def test_a_staged_rejection_retains_the_original_discovery(self):
        ingredient = Value(REAL, 17.)
        replacement = Value(REAL, 100.)

        class OneCandidate(RCA):
            def investigate(self, investigation):
                yield Discovery(hypotheses=(Hypothesis(ingredient),),
                                modifications=(ProgramModification(Context(0), replacement),))

        task = replace(squaring_task(), budget=Budget(work=3))
        engine = OneCandidate(task, policies=LearningPolicies(observation_rows=8))
        state = engine.run()
        self.assertIs(state.program, task.initial_program)
        self.assertIn(engine.computation.structural_key(ingredient), state.frontier.terms)

    def test_staged_survivor_reuses_one_substituted_root_with_fresh_costs(self):
        from unittest.mock import patch

        task = squaring_task()
        x = Input(REAL)
        initial = Application("mul", (x, Value(REAL, 1.)), REAL)
        engine = RCA(replace(task, initial_program=initial, budget=Budget(work=0)),
                     policies=LearningPolicies(observation_rows=8))
        engine.run()
        engine.budget.limits = Budget(work=10)
        engine.state.rank = engine._rank(engine.observe(initial, task.verification.scope))
        edit = ProgramModification(Context(0, (1,)), x)
        computation = engine.computation
        with (patch.object(computation, "substitute", wraps=computation.substitute) as substitute,
              patch.object(task.costs, "description", wraps=task.costs.description) as description):
            staged, root = engine.stage_verification(Discovery(modifications=(edit,)))
            description.reset_mock()
            count = substitute.call_count
            assessment, = engine.verify(staged, root=root)
            self.assertEqual(substitute.call_count, count)
            description.assert_called_once_with(root, computation)
        self.assertIs(assessment.root, root)
        self.assertTrue(engine._improves(assessment))

    def test_scoped_behavior_reuses_acquired_rows_in_requested_order(self):
        from unittest.mock import patch
        from v9_py.src.representation import ObservationScope
        task = replace(squaring_task(), budget=Budget(work=0))
        engine = RCA(task)
        engine.run()
        term = Application('mul', (Input(REAL), Input(REAL)), REAL)
        first = ObservationScope(task.fit.scope.partition, (4, 1))
        second = ObservationScope(task.fit.scope.partition, (1, 3, 4))
        with patch.object(engine.computation, 'evaluate', wraps=engine.computation.evaluate) as evaluate:
            engine.observe(term, first)
            result = engine.observe(term, second)
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual(evaluate.call_args.args[2].rows, (3,))
        np.testing.assert_allclose(result.values, task.fit.inputs[[1, 3, 4]]**2)
