"""Observation routing, local requirements and semantic evidence for program edits."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import fitting, requirements
from .fitting import MIN_ROWS
from .incremental import Partition
from .proposal import Move as Move
from .representation import NUMERIC_KINDS, Expr, child_at, evaluate, lookup_values, replace

NUMERIC = set(NUMERIC_KINDS)


@dataclass(frozen=True, slots=True)
class Site:
    path: tuple
    node: Expr
    additive: bool = False
    predicate: bool = False
    key: bool = False
    fallback: bool = False
    consolidation: object = None


def loss_values(task, targets, outputs):
    if task == "categorical":
        return fitting.categorical_loss(targets, outputs)
    prediction = np.asarray(outputs).reshape(-1)
    if task == "boolean":
        return prediction != targets
    residual = prediction - targets
    return residual * residual if task == "mse" else np.abs(residual)


class LocalRequirement:
    def __init__(self, site, root, x, y, current, task, partition=None, *, exhaustive=False,
                 compiled=True, updates=3):
        self.site, self.root, self.task = site, root, task
        self.compiled = compiled
        self.updates = updates if exhaustive else 1
        parent = partition if partition is not None else Partition(x, capacity=2**20)
        rows = None if site.fallback else parent.path_rows(root, site.path)
        self.behavior = parent.scope(rows)
        self.x = self.behavior.x
        self.y, self.current = (y, current) if rows is None else (y[rows], current[rows])
        self.statistics = {}  # Grouped fits tied to this scope and incumbent.
        self.background = None
        self.boolean_requirement = None
        self.ll_lookup = child_at(root, site.path[:-1]) if (site.predicate or site.key) else site.node
        if len(self.y) and site.additive:
            self.background = self.current - self.value(self.ll_lookup)
        if site.predicate and len(self.y):
            yes, no = (self.value(branch) for branch in self.ll_lookup.args[1:])
            self.boolean_requirement = requirements.conditional_requirement(self.loss, yes, no)
        elif task == "boolean":
            self.boolean_requirement = requirements.BooleanRequirement(self.y, ~self.y)

    @cached_property
    def baseline(self):
        return float(np.mean(loss_values(self.task, self.y, self.current)))

    @property
    def role(self):
        return ("consolidation" if self.site.consolidation else "predicate" if self.site.predicate else
                "lookup_key" if self.site.key else "operand" if self.site.fallback else
                "addend" if self.site.additive else "prediction")

    @cached_property
    def replacement_requirement(self):
        target = self.y if self.background is None else self.y - self.background
        return requirements.ScalarRequirement(target)

    @cached_property
    def residual_requirement(self):
        return requirements.ScalarRequirement(self.y - self.current)

    def scalar_target(self, *, residual=False):
        return (self.residual_requirement if residual else self.replacement_requirement).target

    @cached_property
    def probabilities(self):
        return fitting.softmax(self.current)

    @cached_property
    def key_requirement(self):
        _, table, default = self.ll_lookup.args
        return requirements.lookup_requirement(self.loss, table, default, len(self.y))

    def value(self, node):
        return self.behavior.value(node)

    def signature(self, node):
        return self.behavior.signature(node)

    def loss(self, outputs):
        if self.background is not None:
            outputs = outputs + self.background
        return loss_values(self.task, self.y, outputs)

    def quality(self, node):
        if self.site.fallback:
            outputs = evaluate(replace(self.root, self.site.path, node), self.x)
            return float(np.mean(loss_values(self.task, self.y, outputs)))
        result = self.value(node)
        if self.site.predicate:
            return float(np.mean(self.boolean_requirement.loss(result)))
        if self.site.key:
            _, table, default = self.ll_lookup.args
            if len(self.y) <= 2048 and len(table) <= 16:
                return float(np.mean(self.key_requirement.loss(result)))
            return float(np.mean(self.loss(lookup_values(result, table, default))))
        return float(np.mean(self.loss(result)))

    def relevance(self, node, outputs):
        """Cheap pilot evidence for retaining a retrieved executable resource."""
        values = np.asarray(outputs)
        if values.shape == self.current.shape and node.kind in ("scores",):
            return self.baseline - float(np.mean(self.loss(values)))
        if values.ndim != 1 or len(values) < MIN_ROWS:
            return 0.
        requirement = self.boolean_requirement
        if requirement is not None:
            desired = np.asarray(requirement.false_loss, dtype=float) - requirement.true_loss
        elif self.task == "categorical":
            desired = self.y - self.probabilities
        else:
            desired = self.y - self.current
        centered = values.astype(np.float64) - float(values.mean())
        deviation = np.linalg.norm(centered)
        if deviation < 1e-10:
            return 0.
        if desired.ndim == 2:
            return float(np.max(np.abs(centered @ desired)) / deviation) / np.sqrt(len(values))
        if node.kind == "bool" and requirement is not None:
            return self.baseline - float(np.mean(requirement.loss(values)))
        return abs(float(centered @ desired)) / deviation / np.sqrt(len(values))


class InvestigationSites:
    """Own route-weighted site selection and the consolidation cursors."""

    def __init__(self, task, rng, budget, counts, *, consolidation_enabled, consolidation_scope):
        self.task, self.rng, self.budget, self.counts = task, rng, budget, counts
        self.consolidation_enabled, self.consolidation_scope = consolidation_enabled, consolidation_scope
        self.tried = Counter()
        self.structure = ()
        self.structure_root = None
        self.consolidation_cursor = 0

    def refresh_consolidation(self, root, opportunities):
        if self.consolidation_enabled and self.structure_root != root:
            with self.budget.phase("consolidation_discovery"):
                self.structure_root = root
                groups = tuple(opportunities(
                    root, limit=None, scope=self.consolidation_scope, stats=self.counts))
                direct = tuple(g for g in groups if g.exact or g.kind == "normalization")
                general = tuple(g for g in groups if not (g.exact or g.kind == "normalization"))
                self.direct_groups = len(direct)
                self.structure = direct + general
                self.direct_cursor = 0
        return bool(self.structure)

    def next_consolidation(self):
        serving_direct = self.direct_cursor < self.direct_groups
        if serving_direct:
            group = self.structure[self.direct_cursor]
            self.direct_cursor += 1
        else:
            group = self.structure[self.consolidation_cursor % len(self.structure)]
            self.consolidation_cursor += 1
        site = Site(group.path, group.node, group.additive, consolidation=group)
        self.counts["consolidation_attempts"] += 1
        return site, serving_direct

    def choose(self, root, pilot, targets, *, root_service):
        if pilot.current_root != root:
            pilot.reset(root)
        top = Site((), root)
        # Keep the root cursor advancing when local sites are available.
        site = top if root_service else self._sample(root, pilot, targets) or top
        self.tried[site.path] += 1
        return site

    def _sample(self, root, pilot, targets):
        errors = loss_values(self.task, targets, pilot.current)
        pending = [((), root, None, False)]
        choices, weights = [], []
        while pending:
            path, node, rows, additive = pending.pop()
            n = len(errors) if rows is None else len(rows)
            if n < 2 * MIN_ROWS:
                continue
            weight = (float(np.sum(errors if rows is None else errors[rows])) + .5)
            options = [(Site(path, node, additive), 1.)]
            if node.op == "choose":
                options.append((Site(path + (0,), node.args[0], additive, predicate=True), .7))
                mask = pilot.value(node.args[0], rows)
                for i, gate in ((1, mask), (2, ~mask)):
                    pending.append((path + (i,), node.args[i], np.flatnonzero(gate) if rows is None else rows[gate],
                                    additive))
            elif node.op == "combine":
                pending.extend((path + (i,), arg, rows, True) for i, arg in enumerate(node.args))
            elif node.op == "lookup":
                options.append((Site(path + (0,), node.args[0], additive, key=True), .25))
                if node.args[0].op == "key" and node.args[0].args[0].kind in NUMERIC:
                    nested = node.args[0].args[0]
                    options.append((Site(path + (0, 0), nested, fallback=True), .10))
            for candidate, proportion in options:
                choices.append(candidate)
                weights.append(proportion * weight * (4 if not candidate.path else 1)
                               / (1 + self.tried[candidate.path]) ** .55)
        if not choices:
            return None
        array = np.asarray(weights)
        return choices[int(self.rng.choice(len(choices), p=array / array.sum()))]
