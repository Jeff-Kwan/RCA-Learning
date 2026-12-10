"""Squared residuals with a task-declared MSE target for stopping."""

from dataclasses import dataclass, replace

import numpy as np

from .comparison import LossComparison

from ..primitives.real import REAL, row_count
from ..representation import ObservationScope, Observations, Rank, TypeRef


def _squared_errors(outputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if row_count(outputs) != row_count(targets):
        raise ValueError("Real outputs and targets must align")
    residual = np.subtract(outputs, targets, dtype=np.float64)
    return np.square(residual, out=residual)


@dataclass(frozen=True, slots=True)
class SquaredErrorRequirement:
    row_local = True  # Declared independent per-observation loss.
    scope: ObservationScope
    target: np.ndarray
    output_type: TypeRef = REAL

    def rank(self, loss, description_cost, execution_cost):
        return SquaredError(0.).rank(loss, description_cost, execution_cost)

    def restricted(self, scope, positions):
        return replace(self, scope=scope, target=self.target[np.asarray(positions, dtype=int)])

    def loss(self, outputs: np.ndarray) -> np.ndarray:
        return _squared_errors(outputs, self.target)

    def priority_rank(self, behavior):
        return self.rank(self.loss(behavior.values), 0., 0.)

    def shifted(self, offset):
        """Loss-preserving additive inversion, with observation alignment unchanged."""
        if row_count(offset) != row_count(self.target):
            raise ValueError("Additive inverse observations must align")
        return SquaredErrorRequirement(self.scope, self.target - offset)

    def fit_linear(self, columns, offset):
        if row_count(offset) != row_count(self.target) or any(
                row_count(column) != row_count(self.target) for column in columns):
            raise ValueError("Joint fitting observations must align")
        return np.linalg.lstsq(np.column_stack(columns), self.target - offset, rcond=None)[0]

    def fit_affine(self, values):
        """Centered scalar least squares, shared by prediction and reconstruction."""
        if row_count(values) != row_count(self.target):
            raise ValueError("Fitting observations must align")
        value_mean, target_mean = values.mean(), self.target.mean()
        centered = values - value_mean
        variance = float(centered @ centered)
        slope = float(centered @ (self.target - target_mean)) / variance if variance else 0.
        return slope, float(target_mean - slope * value_mean)


@dataclass(frozen=True, slots=True)
class SquaredError:
    def comparison(self, size, incumbent, description, execution):
        return LossComparison(self, size, incumbent, description, execution)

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
