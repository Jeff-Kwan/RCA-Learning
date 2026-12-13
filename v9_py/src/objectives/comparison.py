"""Ordered nonnegative-loss evidence for the declared monotone objective ranks."""

import numpy as np


class LossComparison:
    """Zero unobserved losses give a lower bound, never evidence of satisfaction."""
    def __init__(self, objective, size, incumbent, description, execution):
        self.objective, self.incumbent = objective, incumbent
        self.description, self.execution = description, execution
        self.losses = np.zeros(size)
        self.seen = np.zeros(size, dtype=bool)

    def add(self, positions, losses):
        positions = np.asarray(positions, dtype=int)
        losses = np.asarray(losses, dtype=float)
        if (positions.shape != losses.shape or len(set(positions)) != len(positions)
                or np.any(positions < 0) or np.any(positions >= len(self.losses))
                or not np.isfinite(losses).all() or np.any(losses < 0)):
            raise ValueError("Comparison requires aligned, nonnegative finite losses")
        repeated = self.seen[positions]
        if np.any(self.losses[positions][repeated] != losses[repeated]):
            raise ValueError("Repeated evidence changed its mathematical value")
        self.losses[positions] = losses
        self.seen[positions] = True

    def reject(self):
        lower = self.objective.rank(self.losses, self.description, self.execution)
        return self.incumbent is not None and lower >= self.incumbent


def compare_losses(objective, size, incumbent, description, execution):
    """Start comparative verification under the nonnegative-loss lower bound."""
    return LossComparison(objective, size, incumbent, description, execution)


def fitting_rank(requirement, behavior):
    """Rank predictive evidence before adding program costs."""
    return requirement.rank(requirement.loss(behavior.values), 0., 0.)
