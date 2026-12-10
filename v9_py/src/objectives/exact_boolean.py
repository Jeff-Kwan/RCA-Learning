"""Boolean mismatch loss and whole-program ranking."""

from dataclasses import dataclass, replace

import numpy as np

from .comparison import LossComparison

from ..primitives.boolean import BOOLEAN, row_count
from ..representation import ObservationScope, Observations, Rank, TypeRef


def _mismatches(outputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if row_count(outputs) != row_count(targets):
        raise ValueError("Boolean outputs and targets must align")
    return np.not_equal(outputs, targets)


@dataclass(frozen=True, slots=True)
class ExactBooleanRequirement:
    row_local = True  # Declared independent per-observation loss.
    scope: ObservationScope
    target: np.ndarray
    output_type: TypeRef = BOOLEAN

    def rank(self, loss, description_cost, execution_cost):
        return ExactBoolean().rank(loss, description_cost, execution_cost)

    def restricted(self, scope, positions):
        return replace(self, scope=scope, target=self.target[np.asarray(positions, dtype=int)])

    def loss(self, outputs: np.ndarray) -> np.ndarray:
        return _mismatches(outputs, self.target)

    def satisfied(self, behavior):
        return not np.any(self.loss(behavior.values))

    def priority_rank(self, behavior):
        return self.rank(self.loss(behavior.values), 0., 0.)


class ExactBoolean:
    def comparison(self, size, incumbent, description, execution):
        return LossComparison(self, size, incumbent, description, execution)

    def discrepancy(self, behavior):
        if behavior.structure.type != BOOLEAN:
            return None
        return ExactBooleanRequirement(behavior.scope, behavior.values)

    def requirement(self, observations: Observations, output_type: TypeRef) -> ExactBooleanRequirement:
        if output_type != BOOLEAN:
            raise ValueError("The exact Boolean objective requires Boolean outputs")
        return ExactBooleanRequirement(observations.scope, observations.targets)

    def loss(self, outputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return _mismatches(outputs, targets)

    def rank(self, loss: np.ndarray, description_cost: float, execution_cost: float) -> Rank:
        error = np.count_nonzero(loss) / loss.size
        # Reference2 prioritizes verified exactness and uses its structural units
        # penalty for the objective score. The example declares zero execution charge.
        return (int(error != 0), error + 0.0001 * description_cost + execution_cost)

    def satisfied(self, rank: Rank) -> bool:
        return rank[0] == 0

    def gain(self, before: Rank, after: Rank) -> float:
        return before[1] - after[1]
