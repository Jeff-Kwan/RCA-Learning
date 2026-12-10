from unittest import TestCase

import numpy as np

from v9_py.src.objectives.exact_match import ExactMatch, integer_loss
from v9_py.src.primitives.integer import INTEGER, integer, integer_type
from v9_py.src.primitives.sequence import sequence
from v9_py.src.representation import Application, Behavior, Input, Observations, ObservationScope, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA, Task
from v9_py.task.costs import StructuralCosts
from v9_py.tests.test_src_reconstruction import ReconstructionOnly


class ExactReconstructionTests(TestCase):
    def test_local_rank_preserves_costs_without_verification_weights(self):
        objective = ExactMatch(integer_type, integer_loss, description_weight=.25,
                               verification_weights=(.1, .2, .7))
        values = np.array([1, 2], dtype=np.int32)
        observations = Observations(ObservationScope("fit"), values, values)
        behavior = Behavior(Input(INTEGER), observations.scope, values)
        for requirement in (objective.requirement(observations, INTEGER), objective.discrepancy(behavior)):
            self.assertEqual(requirement.rank(np.array([0., 2.]), 4., .5), (1, 2.5))
            self.assertEqual(requirement.rank(np.zeros(2), 4., .5), (0, 1.5))
        self.assertEqual(objective.rank(np.array([0., 0., 10.]), 4., .5), (1, 8.5))

    def test_reconstruction_reaches_shared_verification_and_commitment(self):
        sequences = sequence(2)
        source = Input(sequences.types[0].identity)
        read = Application("seq2.read", (source, Value(INTEGER, 0)), INTEGER)
        root = Application("int.add", (read, Value(INTEGER, 0)), INTEGER)
        fit = np.array([[1, 9], [2, 8]], dtype=np.int32)
        verification = np.array([[3, 7], [4, 6], [5, 5]], dtype=np.int32)
        task = Task(source.type, INTEGER, INTEGER,
            Observations(ObservationScope("fit"), fit, fit[:, 0]),
            Observations(ObservationScope("verification"), verification, verification[:, 0]),
            (integer, sequences), ExactMatch(integer_type, integer_loss, verification_weights=(.1, .2, .7)),
            Budget(work=2), StructuralCosts(), root)
        engine = RCA(task, policies=ReconstructionOnly())
        state = engine.run()
        self.assertTrue(engine.computation.structural_equal(state.program, read))
        self.assertEqual(state.revision, 1)
        np.testing.assert_array_equal(engine.observe(state.program, task.verification.scope).values,
                                      task.verification.targets)
