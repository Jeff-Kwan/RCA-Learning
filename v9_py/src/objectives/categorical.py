"""Cross-entropy and fitting-side grouped Newton corrections for class scores."""

from dataclasses import dataclass, replace

import numpy as np

from ..primitives.scores import CLASSES, SCORES, pilot_sample
from ..representation import ObservationScope
from .comparison import LossComparison


def _center_scores(outputs, targets):
    if outputs.shape != targets.shape or outputs.shape[1:] != (CLASSES,):
        raise ValueError("Expected aligned ten-class scores and target distributions")
    return np.subtract(outputs, outputs.max(axis=1, keepdims=True), dtype=np.float64)


def cross_entropy(outputs, targets):
    shifted = _center_scores(outputs, targets)
    return np.log(np.exp(shifted).sum(axis=1)) - np.einsum("ij,ij->i", shifted, targets)


def class_prior(targets):
    mass = targets.sum(axis=0, dtype=np.float64) + 0.5
    return tuple(np.log(mass / mass.sum()).tolist())


@dataclass(frozen=True, slots=True)
class CategoricalRequirement:
    scope: ObservationScope
    targets: np.ndarray
    output_type = SCORES
    row_local = True

    def restricted(self, scope, positions):
        return replace(self, scope=scope, targets=self.targets[np.asarray(positions, dtype=np.intp)])

    def loss(self, outputs):
        return cross_entropy(outputs, self.targets)

    def rank(self, loss, description_cost, execution_cost):
        return Categorical.rank(loss, description_cost, execution_cost)

    def priority_rank(self, behavior):
        return self.rank(self.loss(behavior.values), 0., 0.)

    def correction_fitter(self, offsets):
        """Reuse the incumbent's row statistics across candidate groupings."""
        probabilities = np.exp(_center_scores(offsets, self.targets))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        residual = self.targets - probabilities
        curvature = probabilities * (1 - probabilities)

        def group(values, keys, size):
            return np.stack([np.bincount(keys, weights=column, minlength=size)
                             for column in values.T], axis=1)

        def fit(keys, size, min_support):
            if keys.shape != (len(self.targets),) or np.any(keys < 0) or np.any(keys >= size):
                raise ValueError("Expected aligned, in-range fitting keys")
            gradient = group(residual, keys, size)
            hessian = group(curvature, keys, size)
            update = np.clip(gradient / (hessian + 1.0), -2.0, 2.0) * 0.5
            update -= update.mean(axis=1, keepdims=True)
            update[np.bincount(keys, minlength=size) < min_support] = 0.
            return update

        return fit


class Categorical:
    loss = staticmethod(cross_entropy)

    def priority_scope(self, scope, size):
        return pilot_sample(scope, size)[1]

    def requirement(self, observations, output_type):
        if output_type != SCORES:
            raise ValueError("Categorical cross-entropy requires ten-class scores")
        return CategoricalRequirement(observations.scope, observations.targets)

    @staticmethod
    def rank(loss, description_cost, execution_cost):
        return float(loss.mean()), description_cost + execution_cost

    def satisfied(self, rank):
        return None  # This objective declares no accuracy or cross-entropy stopping target.

    def gain(self, before, after):
        return before[0] - after[0]

    def comparison(self, size, incumbent, description, execution):
        return LossComparison(self, size, incumbent, description, execution)
