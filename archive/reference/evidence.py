"""Bounded observation schedules, sufficient statistics and paired comparisons."""

from dataclasses import asdict, dataclass
from math import isfinite, sqrt

import numpy as np


COMPARATIVE_LOOKS = (256, 512, 2048)


def _looks(size, looks, full=False):
    if size <= 0 or any(n <= 0 for n in looks):
        raise ValueError("Observation sizes must be positive")
    return (size,) if full else tuple(sorted({min(n, size) for n in (*looks, size)}))


class WorkingSample:
    """Representative prefixes with a stable cache identity between rotations."""

    def __init__(self, size, rng, capacity=2048, rotation=8):
        if min(size, capacity, rotation) <= 0:
            raise ValueError("Size, capacity and rotation must be positive")
        self.capacity = min(size, capacity)
        self.rotation = rotation
        self.rng = rng
        self._order = rng.permutation(size)
        self._order.flags.writeable = False
        self.generation = 0
        self._investigations = 0

    @property
    def rows(self):
        return self.prefix(self.capacity)

    def prefix(self, n):
        if not 0 < n <= len(self._order):
            raise ValueError("Requested prefix is outside the fitting partition")
        return self._order[:n]

    def advance(self):
        """Return whether an investigation invalidated cached row subsets."""
        self._investigations += 1
        if self._investigations < self.rotation or self.capacity == len(self._order):
            return False
        self._investigations = 0
        count = min(max(1, self.capacity // 4), len(self._order) - self.capacity)
        old = self.rng.choice(self.capacity, count, replace=False)
        new = self.capacity + self.rng.choice(len(self._order) - self.capacity, count, replace=False)
        order = self._order.copy()
        order[old], order[new] = order[new], order[old]
        order.flags.writeable = False
        self._order = order
        self.generation += 1
        return True


@dataclass(slots=True)
class AffineMoments:
    """Merge centered weighted moments for one immutable routed requirement."""

    mass: float = 0.
    mean_x: float = 0.
    mean_y: float = 0.
    xx: float = 0.
    xy: float = 0.
    observations: int = 0

    def add(self, values, target, weights=None):
        x, y = np.asarray(values, float), np.asarray(target, float)
        weights = np.ones_like(x) if weights is None else np.asarray(weights, float)
        if x.ndim != 1 or x.shape != y.shape or x.shape != weights.shape:
            raise ValueError("Expected aligned scalar observations")
        if np.any(weights < 0.) or not np.isfinite(weights).all():
            raise ValueError("Weights must be finite and nonnegative")
        active = weights > 0.
        if not active.all():
            x, y, weights = x[active], y[active], weights[active]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Active observations must be finite")
        mass = float(weights.sum())
        if not mass:
            return
        mean_x = float(x[0] + np.dot(weights, x - x[0]) / mass)
        mean_y = float(y[0] + np.dot(weights, y - y[0]) / mass)
        dx, dy = x - mean_x, y - mean_y
        xx, xy = float(np.dot(weights * dx, dx)), float(np.dot(weights * dx, dy))
        if not self.mass:
            self.mass, self.mean_x, self.mean_y = mass, mean_x, mean_y
            self.xx, self.xy, self.observations = xx, xy, len(x)
            return
        total = self.mass + mass
        fraction = mass / total
        bridge = self.mass * fraction
        move_x, move_y = mean_x - self.mean_x, mean_y - self.mean_y
        self.xx += xx + bridge * move_x * move_x
        self.xy += xy + bridge * move_x * move_y
        self.mean_x += fraction * move_x
        self.mean_y += fraction * move_y
        self.mass = total
        self.observations += len(x)

    def fit(self):
        slope = self.xy / self.xx if self.xx > 0. else 0.
        return slope, self.mean_y - slope * self.mean_x


@dataclass(frozen=True, slots=True)
class Comparison:
    decision: str
    mean: float | None
    margin: float | None
    observations: int
    stages: int
    changed: int
    complete: bool

    def as_dict(self):
        return asdict(self)


def paired_compare(evaluate_block, size, *, offset=0., full=False, policy="two_sided", looks=COMPARATIVE_LOOKS,
                   tolerance=1e-8, min_changes=12, threshold=0., reject_threshold=None, stop=None):
    """Screen frozen hypotheses empirically on a fixed representative ordering.

    The callback receives each *new* slice. It returns predictive loss differences
    or a tuple with an additional average dynamic cost difference for that slice.
    The screening margin describes predictive variation only. Sparse predictive
    changes force broader scoring, and the complete pool gives its empirical mean.

    ``reject`` reads the complete pool for surviving candidates. An opportunity
    eligible for non-monotonic development can supply a higher early-rejection
    threshold. Complete comparisons still report immediate predictive and cost
    improvement relative to the original threshold.
    """
    if policy not in ("full", "reject", "two_sided"):
        raise ValueError("Unknown paired comparison policy")
    checks = _looks(size, looks, full or policy == "full")
    reject_only = policy == "reject"
    reject_threshold = threshold if reject_threshold is None else reject_threshold
    if min_changes < 0 or tolerance < 0. or not isfinite(offset) or not isfinite(threshold):
        raise ValueError("Invalid paired comparison policy")
    if not isfinite(reject_threshold) or reject_threshold < threshold:
        raise ValueError("Early rejection threshold must allow at least the acceptance threshold")
    mean = margin = None
    observations = stages = changed = 0
    sum_delta = sum_squared = sum_cost = 0.
    decision = "ambiguous"
    for end in checks:
        if stop is not None and stop():
            break
        block = evaluate_block(slice(observations, end))
        differences, cost = block if isinstance(block, tuple) else (block, 0.)
        values = np.asarray(differences, dtype=float)
        new = end - observations
        if values.shape != (new,) or not np.isfinite(values).all() or not isfinite(cost):
            raise ValueError("Expected finite paired losses for all observations in the block")
        changed += int(np.count_nonzero(np.abs(values) > tolerance))
        sum_delta += float(values.sum())
        sum_squared += float(np.dot(values, values))
        sum_cost += cost * new
        observations = end
        stages += 1
        loss_mean = sum_delta / end
        mean = loss_mean + sum_cost / end + offset
        terminal = end == size
        if terminal:
            margin = 0.
        else:
            variance = max(0., (sum_squared - sum_delta * loss_mean) / max(1, end - 1))
            margin = 2 * sqrt(variance / end)
        if terminal or changed >= min_changes:
            if (terminal or not reject_only) and mean + margin < threshold - tolerance:
                decision = "favorable"
                break
            if mean - margin > (threshold if terminal else reject_threshold) + tolerance:
                decision = "unfavorable"
                break
    return Comparison(decision, mean, margin, observations, stages, changed, observations == size)
