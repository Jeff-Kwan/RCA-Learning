"""Squared residuals with a task-declared MSE target for stopping."""

from dataclasses import dataclass

import numpy as np

from ..primitives.real import REAL, row_count
from ..representation import ObservationScope, Observations, Rank, TypeRef


def _squared_errors(outputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if row_count(outputs) != row_count(targets):
        raise ValueError("Real outputs and targets must align")
    return np.square(np.subtract(outputs, targets, dtype=np.float64))


@dataclass(frozen=True, slots=True)
class SquaredErrorRequirement:
    scope: ObservationScope
    target: np.ndarray
    output_type: TypeRef = REAL

    def loss(self, outputs: np.ndarray) -> np.ndarray:
        return _squared_errors(outputs, self.target)


@dataclass(frozen=True, slots=True)
class SquaredError:
    target_mse: float

    def requirement(self, observations: Observations, output_type: TypeRef) -> SquaredErrorRequirement:
        if output_type != REAL:
            raise ValueError("The squared-error objective requires real outputs")
        return SquaredErrorRequirement(observations.scope, observations.targets)

    def loss(self, outputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return _squared_errors(outputs, targets)

    def rank(self, loss: np.ndarray, description_cost: float, execution_cost: float) -> Rank:
        return (float(loss.mean()), description_cost + execution_cost)

    def satisfied(self, rank: Rank) -> bool:
        return rank[0] <= self.target_mse

    def gain(self, before: Rank, after: Rank) -> float:
        return before[0] - after[0]
