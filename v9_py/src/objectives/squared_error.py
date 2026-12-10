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

    def rank(self, loss, description_cost, execution_cost):
        return SquaredError(0.).rank(loss, description_cost, execution_cost)

    def loss(self, outputs: np.ndarray) -> np.ndarray:
        return _squared_errors(outputs, self.target)

    def fit_affine(self, values):
        """Centered scalar least squares, shared by prediction and reconstruction."""
        if row_count(values) != row_count(self.target):
            raise ValueError("Fitting observations must align")
        centered = values - values.mean()
        variance = float(centered @ centered)
        slope = float(centered @ (self.target - self.target.mean())) / variance if variance else 0.
        return slope, float(self.target.mean() - slope * values.mean())


@dataclass(frozen=True, slots=True)
class SquaredError:
    target_mse: float

    def discrepancy(self, behavior):
        if behavior.structure.type != REAL:
            return None
        return SquaredErrorRequirement(behavior.scope, behavior.values)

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
