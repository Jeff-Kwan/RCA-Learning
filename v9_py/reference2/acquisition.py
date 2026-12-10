"""Fitting observations, pilot screening and progressive refinement."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from time import process_time

import numpy as np

from .completion import affine_expression, complete
from .context import LocalRequirement
from .incremental import Partition
from .proposal import AFFINE_REFINEMENT, mathematical_arguments
from .representation import term


PILOT_ROWS = 512
SHORTLIST = 3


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
            self.xx, self.xy = xx, xy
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

    def fit(self):
        slope = self.xy / self.xx if self.xx > 0. else 0.
        return slope, self.mean_y - slope * self.mean_x


class EvidenceAcquisition:
    """Own the rotating fitting partition and evidence tied to each local edit."""

    def __init__(self, x_fit, y_fit, task, working_rng, budget, counts, *,
                 plan, compiled=True, fit_full=False):
        self.x_fit, self.y_fit, self.task = x_fit, y_fit, task
        self.budget, self.counts = budget, counts
        self.compiled, self.fit_full = compiled, fit_full
        self.plan = plan
        self.sample = WorkingSample(len(y_fit), working_rng)
        self.fit_partitions, self.contexts = {}, {}
        self.cache_reports = Counter()
        self.seen = OrderedDict()
        self.semantic_generation = -1
        self.semantic_behaviors = set()
        self.pilot, self.pilot_targets = self._fit_partition(PILOT_ROWS)

    def _fit_partition(self, size):
        size = min(size, len(self.y_fit))
        if size not in self.fit_partitions:
            if size == len(self.y_fit):
                x, y = self.x_fit, self.y_fit
            else:
                rows = self.sample.prefix(size)
                x, y = self.x_fit[rows], self.y_fit[rows]
            self.fit_partitions[size] = Partition(x, capacity=6 * 1024**2, plan=self.plan), y
        return self.fit_partitions[size]

    def rotate(self):
        if not self.fit_full and self.sample.advance():
            for partition, _ in self.fit_partitions.values():
                self.cache_reports.update(partition.stats)
            self.counts["observation_rotations"] += 1
            self.contexts.clear()
            self.fit_partitions.clear()
            self.pilot, self.pilot_targets = self._fit_partition(PILOT_ROWS)

    def context(self, site, root, size=PILOT_ROWS):
        partition, y = self._fit_partition(size)
        current = self.contexts.get(partition)
        if current is not None and current.site == site and current.root == root:
            self.counts["context_hits"] += 1
            return current
        with self.budget.phase("local_context"):
            if partition.current_root != root:
                partition.reset(root)
            current = LocalRequirement(site, root, partition.x, y, partition.current, self.task,
                                       partition, exhaustive=size > PILOT_ROWS, compiled=self.compiled,
                                       updates=2 if size <= 2048 else 3)
            self.contexts[partition] = current
            self.counts["context_builds"] += 1
        return current

    def screen(self, context, revision, opportunity_kind, moves, accounting, feedback):
        """Complete and rank a pilot batch, retaining the best fit for each behavior."""
        site = context.site
        results = {}
        seen = self.seen
        with self.budget.phase("pilot_fitting"):
            for move in moves:
                signature = self.sample.generation, revision, site.path, move
                if signature in seen:
                    self.counts["repeated_contextual_investigations"] += 1
                    continue
                if len(seen) >= 2048:
                    seen.popitem(last=False)
                if not self.budget.available(.11):
                    break
                seen[signature] = None
                self.counts["generated_" + move.method] += 1
                self.counts[opportunity_kind + "_screened"] += 1
                started = process_time()
                self.counts["fit_observations"] += len(context.y)
                try:
                    candidate = complete(context, move)
                except (ValueError, FloatingPointError, OverflowError):
                    self.counts["invalid_fitted_bindings"] += 1
                    continue
                cpu = process_time() - started
                accounting.record(context, move, "attempts")
                accounting.record(context, move, "fitting_cpu", cpu)
                feedback(context, move, "evaluated", cpu=cpu)
                if (candidate is None or candidate == site.node
                        or (candidate.kind, candidate.width) != (site.node.kind, site.node.width)):
                    continue
                self.counts["mathematical_arguments"] += mathematical_arguments(move, candidate)
                self.counts["fitted_" + move.method] += 1
                accounting.record(context, move, "constructed")
                loss = context.quality(candidate)
                rank = loss + 1e-6 * candidate.units
                if not np.isfinite(rank):
                    self.counts["invalid_numeric_outputs"] += 1
                    continue
                key = context.signature(candidate).fingerprint()
                if not site.path:
                    if self.semantic_generation != self.sample.generation:
                        self.semantic_generation = self.sample.generation
                        self.semantic_behaviors.clear()
                    if len(self.semantic_behaviors) < 8192:
                        self.semantic_behaviors.add(key)
                current = results.get(key)
                if current is None or current[0] > rank:
                    results[key] = rank, loss, move, candidate
                else:
                    self.counts["duplicate_pilot_behaviors"] += 1
        shortlist = sorted(results.values(), key=lambda item: item[0])[:SHORTLIST]
        for _, _, move, _ in shortlist:
            self.counts["shortlisted_" + move.method] += 1
            feedback(context, move, "shortlisted")
        return shortlist

    def refine(self, context, move, expression, *, pilot_loss, promising):
        """Refit on larger aligned prefixes when the pilot evidence warrants it."""
        total = len(self.y_fit)
        if total <= PILOT_ROWS or move.method == "substitute" or move.expression is not None:
            return expression
        residual = AFFINE_REFINEMENT.get(move.method)
        analytical = residual is not None
        if self.fit_full:
            stages = (total,)
        else:
            gain = context.baseline - pilot_loss
            threshold = .08 if analytical else .03
            if (analytical or not promising) and gain > threshold * max(context.baseline, 1e-8):
                return expression
            stages = (min(total, 2048), min(total, 8192))
        moments = None
        if analytical and not self.fit_full:
            moments = AffineMoments()
            moments.add(context.value(move.source), context.scalar_target(residual=residual))
        for size in dict.fromkeys(stages):
            if not self.budget.available(.14):
                break
            with self.budget.phase("progressive_fitting"):
                newer = self.context(context.site, context.root, size)
                if moments is not None and size < total:
                    start = len(context.y)
                    values = newer.value(move.source)[start:]
                    target = newer.scalar_target(residual=residual)[start:]
                    moments.add(values, target)
                    a, b = moments.fit()
                    new = affine_expression(move.source, a, b)
                    if residual:
                        new = term("combine", context.site.node, new)
                    self.counts["fit_observations"] += len(target)
                    self.counts["affine_prefix_reused_rows"] += start
                else:
                    new = complete(newer, move)
                    self.counts["fit_observations"] += len(newer.y)
                self.counts["fit_looks_" + str(size)] += 1
            if new is None:
                break
            self.counts["mathematical_arguments"] += mathematical_arguments(move, new)
            new_values = np.asarray(context.value(new), dtype=float)
            change = np.mean(np.abs(new_values - context.value(expression)))
            scale = max(.01, float(np.mean(np.abs(new_values))))
            expression = new
            if change < .18 * scale or size == total:
                break
            context = newer
        return expression

    def coverage(self):
        return {"distinct_root_behaviors_on_current_sample": len(self.semantic_behaviors),
                "semantic_sample_generation": self.semantic_generation,
                "repeated_contextual_investigations": self.counts["repeated_contextual_investigations"]}

    def report(self):
        return {"working_previous_generations": dict(self.cache_reports),
                "working": {size: part.report() for size, (part, _) in self.fit_partitions.items()}}
