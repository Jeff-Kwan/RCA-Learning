"""Local requirements shared by all approximate expression substitutions."""

from dataclasses import dataclass

import numpy as np

from . import fitting, requirements
from .incremental import Partition
from .representation import Expr, evaluate, replace, term

NUMERIC = {"int", "real"}
MIN_ROWS = 8
COMPOSE = {"extend", "specialize", "conditional", "split", "affine_gate", "affine_branches", "affine_extend", "affine_product"}


@dataclass(frozen=True, slots=True)
class Site:
    path: tuple
    node: Expr
    additive: bool = False
    predicate: bool = False
    key: bool = False
    fallback: bool = False
    consolidation: object = None


@dataclass(frozen=True, slots=True)
class Move:
    method: str
    source: Expr | tuple | None = None
    bins: int = 8
    guard: Expr | None = None
    invert: bool = False
    origin: str | None = None
    plan: object = None

    @property
    def transformation(self):
        return "compose" if self.method in COMPOSE else "replace"

    @property
    def structural(self):
        return self.method not in ("extend", "table", "refit")


def child_at(node, path):
    for slot in path:
        node = node.args[slot]
    return node


def loss_values(task, targets, outputs):
    if task == "categorical":
        return fitting.categorical_loss(targets, outputs)
    prediction = np.asarray(outputs).reshape(-1)
    if task == "boolean":
        return prediction != targets
    residual = prediction - targets
    return residual * residual if task == "mse" else np.abs(residual)


def expression_table(key, rows, fallback):
    if rows.ndim == 1:
        return term("lookup", key, tuple(map(float, rows)), float(fallback))
    return term("lookup", key, tuple(map(tuple, rows.tolist())), tuple(map(float, fallback)))


def zero(task, y):
    return term("scores", (0.,) * y.shape[1]) if task == "categorical" else term("scalar", 0.)


def fit_constant(task, y):
    if task == "categorical":
        return term("scores", tuple(map(float, fitting.frequency(y)[1])))
    if task == "boolean":
        return term("flag", int(np.mean(y) >= .5))
    return term("scalar", fitting.numeric(y, loss=task)[1])


class LocalRequirement:
    def __init__(self, site, root, x, y, current, task, partition=None, *, exhaustive=False,
                 compiled=True, updates=3):
        self.site, self.root, self.task = site, root, task
        self.compiled = compiled
        self.updates = updates if exhaustive else 1
        self.exhaustive = exhaustive
        parent = partition if partition is not None else Partition(x, capacity=2**20)
        rows = None if site.fallback else parent.path_rows(root, site.path)
        self.x, self.y, self.current = (x, y, current) if rows is None else (x[rows], y[rows], current[rows])
        self.behavior = parent.scope(rows)
        self.statistics = {}
        self.surrogates = {}
        self._probabilities = None
        self._baseline = None
        self.background = None
        self.counterfactual = None
        self.backward = None
        self.key_losses = None
        self.ll_lookup = child_at(root, site.path[:-1]) if (site.predicate or site.key) else site.node
        if len(self.y) and site.additive:
            self.background = self.current - self.value(self.ll_lookup)
        if site.predicate and len(self.y):
            yes, no = (self.value(branch) for branch in self.ll_lookup.args[1:])
            self.backward = requirements.conditional_requirement(self.loss, yes, no)
            self.counterfactual = self.backward.false_loss, self.backward.true_loss
        elif task == "boolean":
            self.counterfactual = self.y, ~self.y
        elif task == "mse" and not site.key and not site.fallback:
            target = requirements.ScalarRequirement(self.y)
            self.backward = (target if self.background is None else
                             requirements.pullback("add", target, self.background, operand=0))

    @property
    def baseline(self):
        if self._baseline is None:
            self._baseline = float(np.mean(loss_values(self.task, self.y, self.current)))
        return self._baseline

    @property
    def role(self):
        return ("consolidation" if self.site.consolidation else "predicate" if self.site.predicate else
                "lookup_key" if self.site.key else "operand" if self.site.fallback else
                "addend" if self.site.additive else "prediction")

    def scalar_target(self, *, residual=False):
        if residual:
            return self.y - self.current
        if self.task == "mse" and self.backward is not None and not self.site.predicate:
            return self.backward.target
        return self.y if self.background is None else self.y - self.background

    @property
    def probabilities(self):
        if self._probabilities is None:
            self._probabilities = fitting.softmax(self.current)
        return self._probabilities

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
            return fitting.weighted_boolean(result, *self.counterfactual)
        if self.site.key:
            _, table, default = self.ll_lookup.args
            if self.key_losses is None and len(self.y) <= 2048 and len(table) <= 16:
                self.key_losses = requirements.lookup_requirement(self.loss, table, default, len(self.y))
            if self.key_losses is not None:
                return float(np.mean(self.key_losses.loss(result)))
            values = self.table_values(result, table, default)
            return float(np.mean(self.loss(values)))
        return float(np.mean(self.loss(result)))

    def relevance(self, node, outputs):
        """Cheap pilot evidence for retaining a retrieved executable resource."""
        values = np.asarray(outputs)
        if values.shape == self.current.shape and node.kind in ("scores",):
            return self.baseline - float(np.mean(self.loss(values)))
        if values.ndim != 1 or len(values) < MIN_ROWS:
            return 0.
        if self.counterfactual is not None:
            left, right = self.counterfactual
            desired = np.asarray(left, dtype=float) - right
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
        if node.kind == "bool" and self.counterfactual is not None:
            return self.baseline - float(np.mean(np.where(values, right, left)))
        return abs(float(centered @ desired)) / deviation / np.sqrt(len(values))

    def predicate(self, source, codes=None, invert=False):
        if source.kind == "bool":
            return term("not", source) if invert else source
        values = self.value(source)
        if self.counterfactual is not None:
            cut = fitting.thresholds(values, *self.counterfactual[:: -1 if invert else 1])
        elif codes is not None and self.task in ("mse", "mae"):
            centered = codes - codes.mean()
            target = (self.y - self.current) * centered
            cut = fitting.split_threshold(values, target, "mse", min_support=MIN_ROWS)
        else:
            target = self.y
            cut = fitting.split_threshold(values, target, self.task, loss=self.task, min_support=MIN_ROWS)
        if cut is None and self.counterfactual is None:
            cut = float(np.median(values))
        if cut is None or not np.isfinite(cut):
            return None
        flag = term("threshold", source, float(cut))
        return term("not", flag) if invert else flag

    def key(self, source, bins):
        signature = "quantile", source, bins

        def compute():
            if isinstance(source, tuple):
                parts = [self.key(part, bins) for part in source]
                if any(part is None for part in parts):
                    return None, 0
                (a, ai, n), (b, bi, m) = parts
                result = term("pair_key", a, b, m), ai * m + bi, n * m
            elif source is None:
                expr = term("key", term("const", 0), ())
                result = expr, np.zeros(len(self.x), dtype=np.int32), 1
            else:
                edges, codes = fitting.fit_bins(self.value(source).reshape(-1), bins)
                result = term("key", source, edges), codes.astype(np.int32), len(edges) + 1
            _, codes, size = result
            useful = size > 1 and np.count_nonzero(np.bincount(codes, minlength=size) >= MIN_ROWS) >= 2
            return (result, codes.nbytes) if source is None or useful else (None, 0)

        return self.behavior.memo(signature, compute)

    @staticmethod
    def table_values(codes, table, fallback):
        values = np.asarray(table)
        result = np.broadcast_to(fallback, (len(codes), *values.shape[1:])).copy()
        valid = (codes >= 0) & (codes < len(table))
        result[valid] = values[codes[valid]]
        return result

    def add_grouped(self, codes, size, guard=None):
        """Statistics tied to this context and incumbent; cache only small groups."""
        signature = id(codes), size, id(guard)
        if signature not in self.statistics:
            gate = fitting.EMPTY_GATE if guard is None else guard
            if self.compiled:
                sums, curvature, counts = fitting.grouped_newton(self.y, self.probabilities, codes, size, gate)
                result = fitting.newton_step(sums, curvature)
                gain = fitting.quadratic_gain(sums, curvature, result)
            else:
                branches = (np.ones(len(codes), bool),) if guard is None else (~guard, guard)
                result = np.asarray([fitting.correction(self.y[ix], self.probabilities[ix], codes[ix], size)
                                     for ix in branches])
                counts = np.asarray([np.bincount(codes[ix & (codes >= 0) & (codes < size)], minlength=size)
                                     for ix in branches])
                gain = None
            # Hold the arrays referenced by the cache identity until this context is released.
            if len(self.statistics) >= 32:
                self.statistics.pop(next(iter(self.statistics)))
            self.statistics[signature] = (codes, guard, result, counts, gain)
        return self.statistics[signature][2:]

    def group_mean(self, values, codes, size, gate):
        array = np.ascontiguousarray(values, dtype=float).reshape(len(codes), -1)
        if not array.flags.writeable:
            array = array.copy()
        sums, _, counts = fitting.grouped_sums(array, codes, size, gate)
        return sums, counts

    def correction(self, table, guard=None):
        key, codes, size = table
        gate = fitting.EMPTY_GATE if guard is None else guard
        empty = np.asarray(zero(self.task, self.y).args[0])
        if self.task == "categorical":
            rows, counts, gain = self.add_grouped(codes, size, guard)
        elif self.task == "mse":
            sums, counts = self.group_mean(self.y - self.current, codes, size, gate)
            rows = np.divide(sums[:, :, 0], counts, out=np.zeros_like(sums[:, :, 0]), where=counts >= MIN_ROWS)
            gain = None
        else:
            masks = (np.ones(len(codes), bool),) if guard is None else (~guard, guard)
            rows = np.zeros((len(masks), size))
            counts = np.zeros((len(masks), size), dtype=np.int32)
            for i, mask in enumerate(masks):
                if mask.any():
                    values = self.y[mask] - self.current[mask]
                    rows[i], _ = fitting.numeric(values, codes[mask], size, "mae")
                    counts[i] = np.bincount(codes[mask], minlength=size)
            gain = None
        rows[counts < MIN_ROWS] = 0.
        return [expression_table(key, r, empty) for r in rows], gain

    def initial_rows(self, key, codes, size, guard=None, origin=None):
        """Initialize a replacement at the incumbent's fitted behavior."""
        old = self.site.node if origin is None else origin
        if old.op == "lookup" and old.args[0] == key and len(old.args[1]) == size:
            _, old_rows, fallback = old.args
            return np.asarray(old_rows, dtype=float).copy(), np.asarray(fallback, dtype=float)
        values = self.value(old)
        fallback = np.mean(values, axis=0)
        gate = fitting.EMPTY_GATE if guard is None else guard
        sums, counts = self.group_mean(values, codes, size, gate)
        totals, support = sums.sum(axis=0), counts.sum(axis=0)
        averages = np.broadcast_to(fallback, (size, *np.shape(fallback))).copy()
        if averages.ndim > 1:
            np.divide(totals, support[:, None], out=averages, where=support[:, None] > 0)
        else:
            np.divide(totals[:, 0], support, out=averages, where=support > 0)
        return averages, fallback

    def fit_rows(self, key, codes, size, initial, fallback, mask=None):
        """Refine a table against the complete routed prediction."""
        mask = slice(None) if mask is None else mask
        y = self.y[mask]
        if not len(y):
            return expression_table(key, initial, fallback)
        bg = 0. if self.background is None else self.background[mask]
        codes = codes[mask]
        count = np.bincount(codes[(codes >= 0) & (codes < size)], minlength=size)
        eligible = count >= MIN_ROWS
        if self.task in ("mse", "mae"):
            rows, _ = fitting.numeric(y - bg, codes, size, self.task)
            return expression_table(key, np.where(eligible, rows, initial), fallback)
        best = initial
        scores = self.table_values(codes, best, fallback) + bg
        prior = float(np.mean(fitting.categorical_loss(y, scores)))
        for _ in range(self.updates):
            probabilities = fitting.softmax(scores)
            fit = fitting.compiled_correction if self.compiled else fitting.correction
            step = fit(y, probabilities, codes, size)
            step[~eligible] = 0
            proposal = best + step
            output = self.table_values(codes, proposal, fallback) + bg
            loss = float(np.mean(fitting.categorical_loss(y, output)))
            if loss >= prior - 1e-10:
                break
            prior, best, scores = loss, proposal, output
        return expression_table(key, best, fallback)

    def specialize(self, move):
        old = self.site.node
        if old.op != "lookup":
            return None
        key, rows, fallback = old.args
        codes = self.value(key).astype(np.int32, copy=False)
        gate = self.predicate(move.source, codes)
        if gate is None:
            return None
        yes = self.value(gate)
        if min(np.count_nonzero(yes), np.count_nonzero(~yes)) < MIN_ROWS:
            return None
        initial = np.asarray(rows, dtype=float)
        a = self.fit_rows(key, codes, len(rows), initial, fallback, yes)
        b = self.fit_rows(key, codes, len(rows), initial, fallback, ~yes)
        return term("choose", gate, a, b)

    def affine(self, source, *, residual=False, mask=slice(None)):
        target = self.scalar_target(residual=residual)[mask]
        slope, intercept = requirements.affine_fit(self.value(source)[mask], target)
        return term("affine", source, slope, intercept) if slope else term("scalar", intercept)

    def joint_affine(self, sources, target=None):
        features = np.column_stack([self.value(n) for n in sources]).astype(np.float64)
        target = self.scalar_target() if target is None else target
        center = features.mean(axis=0)
        scale = np.maximum(features.std(axis=0), 1e-12)
        coefficients = np.linalg.lstsq((features - center) / scale, target - target.mean(), rcond=1e-9)[0] / scale
        intercept = float(target.mean() - center @ coefficients)
        parts = [term("affine", node, float(weight), intercept if i == 0 else 0.)
                 for i, (node, weight) in enumerate(zip(sources, coefficients, strict=True))]
        return term("combine", *parts)

    def affine_gate(self, source, guard):
        target = self.scalar_target()
        sources = source if isinstance(source, tuple) else (source, source)
        values = tuple(self.value(node).astype(np.float64) for node in sources)
        if guard.kind == "bool":
            predicate = guard
        else:
            gate = self.value(guard)
            choices = []
            for cut in np.unique(np.quantile(gate, (.25, .5, .75))):
                mask = gate <= cut
                if min(np.count_nonzero(mask), np.count_nonzero(~mask)) >= MIN_ROWS:
                    predicted = []
                    for column, rows in zip(values, (mask, ~mask), strict=True):
                        slope, intercept = requirements.affine_fit(column[rows], target[rows])
                        predicted.append(slope * column + intercept)
                    prediction = np.where(mask, *predicted)
                    choices.append((float(np.mean((target - prediction)**2)), float(cut), predicted))
            if not choices:
                return None
            _, cut, predicted = min(choices, key=lambda choice: choice[0])
            backward = requirements.conditional_requirement(lambda z: (target - z)**2, *predicted)
            refined = backward.fit_threshold(gate)
            mask = gate <= refined
            if min(np.count_nonzero(mask), np.count_nonzero(~mask)) >= MIN_ROWS:
                cut = refined
            predicate = term("threshold", guard, cut)
        mask = self.value(predicate)
        if min(np.count_nonzero(mask), np.count_nonzero(~mask)) < MIN_ROWS:
            return None
        return term("choose", predicate, self.affine(sources[0], mask=mask), self.affine(sources[1], mask=~mask))

    def fit(self, move):
        method, source = move.method, move.source
        old = self.site.node
        if not len(self.y):
            return None
        if method == "consolidate":
            from . import consolidation

            return consolidation.fit(self.site.consolidation, move.plan, self)
        if method == "affine":
            return self.affine(source)
        if method == "affine_extend":
            return term("combine", old, self.affine(source, residual=True))
        if method == "affine_joint":
            return self.joint_affine(source)
        if method == "affine_product":
            known, unknown = source
            multiplier, values = self.value(known), self.value(unknown)
            requirement = requirements.ScalarRequirement(self.scalar_target(residual=True))
            backwards = None
            if move.origin == "backward":
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    backwards = requirements.pullback("mul", requirement, multiplier, kind="real")
            coefficients = requirements.affine_product_fit(requirement, multiplier, values, backwards=backwards)
            if coefficients is None:
                return None
            return term("combine", old, term("mul", known, term("affine", unknown, *coefficients)))
        if method in ("affine_gate", "affine_branches"):
            return self.affine_gate(source, move.guard)
        if method == "substitute":
            return term("real", source) if old.kind == "real" and source.kind == "int" else source
        if method == "predicate":
            return self.predicate(source, invert=move.invert)
        if method == "constant":
            if old.kind == "bool" or self.background is None:
                return fit_constant(self.task, self.y)
            if self.task == "categorical":
                update = fitting.compiled_correction(self.y, fitting.softmax(self.background),
                                                     np.zeros(len(self.y), np.int32), 1)[0]
                return term("scores", tuple(map(float, update)))
            return fit_constant(self.task, self.y - self.background)
        if method == "specialize":
            return self.specialize(move)
        if method == "split":
            predicate = self.predicate(source)
            if predicate is None:
                return None
            mask = self.value(predicate)
            if min(np.count_nonzero(mask), np.count_nonzero(~mask)) < MIN_ROWS:
                return None
            return term("choose", predicate, fit_constant(self.task, self.y[mask]),
                        fit_constant(self.task, self.y[~mask]))
        if method == "refit":
            key, rows, fallback = old.args
            codes = self.value(key).astype(np.int32, copy=False)
            return self.fit_rows(key, codes, len(rows), np.asarray(rows, dtype=float), fallback)
        if method == "conditional" and isinstance(source, tuple):
            gate = self.predicate(move.guard)
            if gate is None:
                return None
            yes = self.value(gate)
            if min(np.count_nonzero(yes), np.count_nonzero(~yes)) < MIN_ROWS:
                return None
            keys = tuple(self.key(node, move.bins) for node in source)
            if any(key is None for key in keys):
                return None
            a = self.correction(keys[0], yes)[0][1]
            b = self.correction(keys[1], yes)[0][0]
            return term("combine", old, term("choose", gate, a, b))
        grouped = self.key(source, move.bins)
        if grouped is None:
            return None
        key, codes, size = grouped
        if self.site.key:
            if size > len(self.ll_lookup.args[1]):
                return None
            return key
        if method == "extend":
            (delta,), gain = self.correction(grouped)
            result = term("combine", old, delta)
            if gain is not None:
                self.surrogates[result] = self.baseline - gain / len(self.x)
            return result
        if method == "conditional":
            guard = self.predicate(move.guard, codes)
            if guard is None:
                return None
            mask = self.value(guard)
            if min(np.count_nonzero(mask), np.count_nonzero(~mask)) < MIN_ROWS:
                return None
            (b, a), _ = self.correction(grouped, mask)
            return term("combine", old, term("choose", guard, a, b))
        if self.task == "categorical" and self.background is None and old.op == "scores":
            rows, fallback = fitting.frequency(self.y, codes, size)
            return expression_table(key, rows, fallback)
        initial, fallback = self.initial_rows(key, codes, size)
        return self.fit_rows(key, codes, size, initial, fallback)
