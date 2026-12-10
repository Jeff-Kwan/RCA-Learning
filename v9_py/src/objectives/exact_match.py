"""Exact-match objectives with declared value-specific, row-aligned losses."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from .comparison import LossComparison

from ..plugins import TypeDefinition
from ..representation import ObservationScope
from .exact_boolean import _mismatches as boolean_loss


def integer_loss(outputs, targets):
    """Int32 predictive error is measured in int64 before averaging sequence elements."""
    error = np.subtract(outputs, targets, dtype=np.int64)
    np.abs(error, out=error)
    return error if error.ndim == 1 else error.mean(axis=1)


def product_loss(*component_losses):
    if not component_losses:
        raise ValueError("A product loss needs component objectives")

    def loss(outputs, targets):
        return np.stack([measure(output, target) for measure, output, target in
                         zip(component_losses, outputs, targets, strict=True)]).mean(axis=0)

    loss.components = component_losses
    return loss


def _loss(kind, row_loss, outputs, targets):
    size = kind.row_count(targets)
    if kind.row_count(outputs) != size:
        raise ValueError("Outputs and targets must align")
    raw = np.asarray(row_loss(outputs, targets))
    loss = raw.astype(float, copy=False)
    # Boolean mismatch values are finite and nonnegative by representation.
    if loss.shape != (size,) or (raw.dtype != np.bool_ and
                                (not np.isfinite(loss).all() or np.any(loss < 0))):
        raise ValueError("Expected one finite nonnegative loss per observation")
    return loss


@dataclass(frozen=True, slots=True)
class ExactRequirement:
    row_local = True  # Declared independent per-observation loss.
    scope: ObservationScope
    target: object
    kind: TypeDefinition
    row_loss: Callable
    description_weight: float = 0.0001

    @property
    def output_type(self):
        return self.kind.identity

    def restricted(self, scope, positions):
        return replace(self, scope=scope, target=self.kind.select_rows(self.target, positions))

    def component(self, index, kind):
        losses = getattr(self.row_loss, "components", None)
        if losses is not None:
            return ExactRequirement(self.scope, self.target[index], kind, losses[index], self.description_weight)

    def evidence_key(self):
        return self.scope, self.kind.identity, id(self.target), id(self.row_loss), self.description_weight

    def loss(self, outputs):
        return _loss(self.kind, self.row_loss, outputs, self.target)

    def satisfied(self, behavior):
        return not np.any(self.loss(behavior.values))

    def priority_rank(self, behavior):
        return self.rank(self.loss(behavior.values), 0., 0.)

    def rank(self, loss, description_cost, execution_cost):
        """Local fitting preserves declared costs without verification-only weights."""
        return ExactMatch(self.kind, self.row_loss, self.description_weight).rank(
            loss, description_cost, execution_cost)


@dataclass(frozen=True, slots=True)
class ExactMatch:
    def comparison(self, size, incumbent, description, execution):
        return LossComparison(self, size, incumbent, description, execution)

    kind: TypeDefinition
    row_loss: Callable
    description_weight: float = 0.0001
    verification_weights: tuple[float, ...] | None = None
    _weights: object = field(default=None, init=False, repr=False, compare=False)
    _weight_sum: float = field(default=0., init=False, repr=False, compare=False)

    def __post_init__(self):
        if not np.isfinite(self.description_weight) or self.description_weight < 0:
            raise ValueError("Description weight must be finite and nonnegative")
        if self.verification_weights is not None:
            weights = np.array(self.verification_weights, dtype=float, copy=True)
            if (weights.ndim != 1 or not np.isfinite(weights).all()
                    or np.any(weights < 0) or not weights.sum() > 0):
                raise ValueError("Verification weights must have positive finite mass")
            weights.setflags(write=False)
            object.__setattr__(self, '_weights', weights)
            object.__setattr__(self, '_weight_sum', weights.sum())

    def requirement(self, observations, output_type):
        if output_type != self.kind.identity:
            raise ValueError("The objective's output type differs from the task")
        self.kind.row_count(observations.targets)
        return ExactRequirement(observations.scope, observations.targets, self.kind,
                                self.row_loss, self.description_weight)

    def discrepancy(self, behavior):
        if behavior.structure.type != self.kind.identity:
            return None
        return ExactRequirement(behavior.scope, behavior.values, self.kind,
                                self.row_loss, self.description_weight)

    def loss(self, outputs, targets):
        return _loss(self.kind, self.row_loss, outputs, targets)

    def rank(self, loss, description_cost, execution_cost):
        if self.verification_weights is None:
            error = float(np.mean(loss))
        else:
            if len(self.verification_weights) != len(loss):
                raise ValueError("Verification weights must align with observations")
            error = float(np.multiply(loss, self._weights).sum() / self._weight_sum)
        return (int(np.any(loss != 0)),
                error + self.description_weight * description_cost + execution_cost)

    def satisfied(self, rank):
        return rank[0] == 0

    def gain(self, before, after):
        return before[1] - after[1]
