"""Complete local computational hypotheses with their fitted parameters."""

from math import isfinite

import numpy as np

from . import fitting, requirements
from .fitting import MIN_ROWS
from .representation import lookup_values, term


def complete(context, move):
    """Fit a move against the current routed requirement."""
    method, source = move.method, move.source
    old = context.site.node
    if not len(context.y):
        return None
    if method == "consolidate":
        from . import consolidation

        return consolidation.fit(context.site.consolidation, move, context)
    if method == "affine":
        return affine(context, source)
    if method == "affine_extend":
        return term("combine", old, affine(context, source, residual=True))
    if method == "affine_joint":
        return joint_affine(context, source)
    if method == "affine_product":
        known, unknown = source
        multiplier, values = context.value(known), context.value(unknown)
        requirement = context.residual_requirement
        backwards = None
        if move.origin == "backward":
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                backwards = requirements.pullback("mul", requirement, multiplier, kind="real")
        coefficients = requirements.affine_product_fit(requirement, multiplier, values, backwards=backwards)
        if coefficients is None:
            return None
        return term("combine", old, term("mul", known, term("affine", unknown, *coefficients)))
    if method in ("affine_gate", "affine_branches"):
        return _affine_gate(context, source, move.guard)
    if method == "substitute":
        return term("real", source) if old.kind == "real" and source.kind == "int" else source
    if method == "predicate":
        return _fit_predicate(context, source, invert=move.invert)
    if method == "constant":
        if old.kind == "bool" or context.background is None:
            return fit_constant(context.task, context.y)
        if context.task == "categorical":
            update = fitting.compiled_correction(context.y, fitting.softmax(context.background),
                                                 np.zeros(len(context.y), np.int32), 1)[0]
            return term("scores", tuple(map(float, update)))
        return fit_constant(context.task, context.y - context.background)
    if method == "specialize":
        return _specialize(context, move)
    if method == "split":
        split = _supported_gate(context, source)
        if split is None:
            return None
        predicate, mask = split
        return term("choose", predicate, fit_constant(context.task, context.y[mask]),
                    fit_constant(context.task, context.y[~mask]))
    if method == "refit":
        key, rows, fallback = old.args
        codes = context.value(key).astype(np.int32, copy=False)
        return _fit_rows(context, key, codes, len(rows), np.asarray(rows, dtype=float), fallback)
    if method == "conditional":
        return _conditional_correction(context, move)
    grouped = fit_key(context, source, move.bins)
    if grouped is None:
        return None
    key, codes, size = grouped
    if context.site.key:
        if size > len(context.ll_lookup.args[1]):
            return None
        return key
    if method == "extend":
        delta, = _fit_correction(context, grouped)
        return term("combine", old, delta)
    if context.task == "categorical" and context.background is None and old.op == "scores":
        rows, fallback = fitting.frequency(context.y, codes, size)
        return lookup_expression(key, rows, fallback)
    initial, fallback = _initial_rows(context, key, codes, size)
    return _fit_rows(context, key, codes, size, initial, fallback)


def fit_constant(task, y):
    if task == "categorical":
        return term("scores", tuple(map(float, fitting.frequency(y)[1])))
    if task == "boolean":
        return term("flag", int(np.mean(y) >= .5))
    return term("scalar", fitting.numeric(y, loss=task)[1])


def affine_expression(source, slope, intercept):
    """Build an affine predictor, representing a zero slope as a constant."""
    return term("affine", source, slope, intercept) if slope else term("scalar", intercept)


def affine(context, source, *, residual=False, mask=slice(None), target=None):
    """Fit a prediction, residual, or explicit reconstruction target."""
    reconstructing = target is not None
    if not reconstructing:
        target = context.scalar_target(residual=residual)[mask]
    try:
        values = context.value(source)[mask]
        desired = target[mask] if reconstructing else target
        slope, intercept = requirements.affine_fit(values, desired)
    except ValueError:
        if reconstructing:
            return None
        raise
    if reconstructing and not (isfinite(slope) and isfinite(intercept)):
        return None
    return affine_expression(source, slope, intercept)


def joint_affine(context, sources, target=None):
    features = np.column_stack([context.value(n) for n in sources]).astype(np.float64)
    target = context.scalar_target() if target is None else target
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-12)
    coefficients = np.linalg.lstsq((features - center) / scale, target - target.mean(), rcond=1e-9)[0] / scale
    intercept = float(target.mean() - center @ coefficients)
    parts = [term("affine", node, float(weight), intercept if i == 0 else 0.)
             for i, (node, weight) in enumerate(zip(sources, coefficients, strict=True))]
    return term("combine", *parts)


def _affine_gate(context, source, guard):
    target = context.scalar_target()
    sources = source if isinstance(source, tuple) else (source, source)
    values = tuple(context.value(node).astype(np.float64) for node in sources)
    if guard.kind == "bool":
        predicate = guard
    else:
        gate = context.value(guard)
        choices = []
        for cut, mask in fitting.quartile_splits(gate):
            predicted = []
            for column, rows in zip(values, (mask, ~mask), strict=True):
                slope, intercept = requirements.affine_fit(column[rows], target[rows])
                predicted.append(slope * column + intercept)
            prediction = np.where(mask, *predicted)
            choices.append((float(np.mean((target - prediction)**2)), cut, predicted))
        if not choices:
            return None
        _, cut, predicted = min(choices, key=lambda choice: choice[0])
        backward = requirements.conditional_requirement(lambda z: (target - z)**2, *predicted)
        refined = backward.fit_threshold(gate)
        mask = gate <= refined
        if fitting.supported_split(mask):
            cut = refined
        predicate = term("threshold", guard, cut)
    mask = context.value(predicate)
    if not fitting.supported_split(mask):
        return None
    return term("choose", predicate, affine(context, sources[0], mask=mask), affine(context, sources[1], mask=~mask))


def _fit_predicate(context, source, codes=None, invert=False):
    if source.kind == "bool":
        return term("not", source) if invert else source
    values = context.value(source)
    requirement = context.boolean_requirement
    if requirement is not None:
        cut = requirement.fit_threshold(values, invert=invert)
    elif codes is not None and context.task in ("mse", "mae"):
        centered = codes - codes.mean()
        target = (context.y - context.current) * centered
        cut = fitting.split_threshold(values, target, "mse", min_support=MIN_ROWS)
    else:
        target = context.y
        cut = fitting.split_threshold(values, target, context.task, loss=context.task, min_support=MIN_ROWS)
    if cut is None and requirement is None:
        cut = float(np.median(values))
    if cut is None or not np.isfinite(cut):
        return None
    flag = term("threshold", source, float(cut))
    return term("not", flag) if invert else flag


def _specialize(context, move):
    old = context.site.node
    if old.op != "lookup":
        return None
    key, rows, fallback = old.args
    codes = context.value(key).astype(np.int32, copy=False)
    split = _supported_gate(context, move.source, codes)
    if split is None:
        return None
    gate, yes = split
    initial = np.asarray(rows, dtype=float)
    a = _fit_rows(context, key, codes, len(rows), initial, fallback, yes)
    b = _fit_rows(context, key, codes, len(rows), initial, fallback, ~yes)
    return term("choose", gate, a, b)


def _supported_gate(context, source, codes=None):
    gate = _fit_predicate(context, source, codes)
    if gate is not None:
        mask = context.value(gate)
        if fitting.supported_split(mask):
            return gate, mask


def _conditional_correction(context, move):
    paired = isinstance(move.source, tuple)
    grouped = None if paired else fit_key(context, move.source, move.bins)
    if not paired and grouped is None:
        return None
    split = _supported_gate(context, move.guard, None if paired else grouped[1])
    if split is None:
        return None
    gate, yes = split
    if paired:
        left, right = (fit_key(context, node, move.bins) for node in move.source)
        if left is None or right is None:
            return None
        a, b = _fit_correction(context, left, yes)[1], _fit_correction(context, right, yes)[0]
    else:
        b, a = _fit_correction(context, grouped, yes)
    return term("combine", context.site.node, term("choose", gate, a, b))


def fit_key(context, source, bins):
    """Fit and memoize a key on the context's observation scope."""
    def compute():
        if isinstance(source, tuple):
            parts = [fit_key(context, part, bins) for part in source]
            if any(part is None for part in parts):
                return None, 0
            (a, ai, n), (b, bi, m) = parts
            result = term("pair_key", a, b, m), ai * m + bi, n * m
        elif source is None:
            expr = term("key", term("const", 0), ())
            result = expr, np.zeros(len(context.x), dtype=np.int32), 1
        else:
            edges, codes = fitting.fit_bins(context.value(source).reshape(-1), bins)
            result = term("key", source, edges), codes.astype(np.int32), len(edges) + 1
        _, codes, size = result
        useful = size > 1 and np.count_nonzero(np.bincount(codes, minlength=size) >= MIN_ROWS) >= 2
        return (result, codes.nbytes) if source is None or useful else (None, 0)

    return context.behavior.memo(("quantile", source, bins), compute)


def lookup_expression(key, rows, fallback):
    """Encode scalar or vector fit rows and their fallback as a lookup."""
    if rows.ndim == 1:
        return term("lookup", key, tuple(map(float, rows)), float(fallback))
    return term("lookup", key, tuple(map(tuple, rows.tolist())), tuple(map(float, fallback)))


def _group_sums(values, codes, size, gate):
    array = np.ascontiguousarray(values, dtype=float).reshape(len(codes), -1)
    if not array.flags.writeable:
        array = array.copy()
    sums, _, counts = fitting.grouped_statistics(array, codes, size, gate)
    return sums, counts


def _grouped_correction(context, codes, size, guard=None):
    """Statistics tied to this context and incumbent; cache only small groups."""
    signature = id(codes), size, id(guard)
    if signature not in context.statistics:
        gate = fitting.EMPTY_GATE if guard is None else guard
        if context.compiled:
            sums, curvature, counts = fitting.grouped_statistics(context.y, codes, size, gate, context.probabilities)
            result = fitting.newton_step(sums, curvature)
        else:
            branches = (np.ones(len(codes), bool),) if guard is None else (~guard, guard)
            result = np.asarray([fitting.correction(context.y[ix], context.probabilities[ix], codes[ix], size)
                                 for ix in branches])
            counts = np.asarray([np.bincount(codes[ix & (codes >= 0) & (codes < size)], minlength=size)
                                 for ix in branches])
        # Hold the arrays referenced by the cache identity until this context is released.
        if len(context.statistics) >= 32:
            context.statistics.pop(next(iter(context.statistics)))
        context.statistics[signature] = (codes, guard, result, counts)
    return context.statistics[signature][2:]


def _fit_correction(context, table, guard=None):
    key, codes, size = table
    gate = fitting.EMPTY_GATE if guard is None else guard
    empty = np.zeros(context.y.shape[1]) if context.task == "categorical" else 0.
    if context.task == "categorical":
        rows, counts = _grouped_correction(context, codes, size, guard)
    elif context.task == "mse":
        sums, counts = _group_sums(context.y - context.current, codes, size, gate)
        rows = np.divide(sums[:, :, 0], counts, out=np.zeros_like(sums[:, :, 0]), where=counts >= MIN_ROWS)
    else:
        masks = (np.ones(len(codes), bool),) if guard is None else (~guard, guard)
        rows = np.zeros((len(masks), size))
        counts = np.zeros((len(masks), size), dtype=np.int32)
        for i, mask in enumerate(masks):
            if mask.any():
                values = context.y[mask] - context.current[mask]
                rows[i], _ = fitting.numeric(values, codes[mask], size, "mae")
                counts[i] = np.bincount(codes[mask], minlength=size)
    rows[counts < MIN_ROWS] = 0.
    return [lookup_expression(key, r, empty) for r in rows]


def _initial_rows(context, key, codes, size):
    """Initialize a replacement at the incumbent's fitted behavior."""
    old = context.site.node
    if old.op == "lookup" and old.args[0] == key and len(old.args[1]) == size:
        _, old_rows, fallback = old.args
        return np.asarray(old_rows, dtype=float).copy(), np.asarray(fallback, dtype=float)
    return mean_rows(context.value(old), codes, size)


def mean_rows(values, codes, size):
    """Fit mean behavior per key, using the global mean for empty rows."""
    fallback = np.mean(values, axis=0)
    sums, counts = _group_sums(values, codes, size, fitting.EMPTY_GATE)
    totals, support = sums[0], counts[0]
    if values.ndim == 1:
        totals = totals[:, 0]
    else:
        support = support[:, None]
    averages = np.broadcast_to(fallback, totals.shape).copy()
    np.divide(totals, support, out=averages, where=support > 0)
    return averages, fallback


def _fit_rows(context, key, codes, size, initial, fallback, mask=None):
    """Refine a table against the complete routed prediction."""
    mask = slice(None) if mask is None else mask
    y = context.y[mask]
    if not len(y):
        return lookup_expression(key, initial, fallback)
    bg = 0. if context.background is None else context.background[mask]
    codes = codes[mask]
    count = np.bincount(codes[(codes >= 0) & (codes < size)], minlength=size)
    eligible = count >= MIN_ROWS
    if context.task in ("mse", "mae"):
        rows, _ = fitting.numeric(y - bg, codes, size, context.task)
        return lookup_expression(key, np.where(eligible, rows, initial), fallback)
    best = initial
    scores = lookup_values(codes, best, fallback) + bg
    prior = float(np.mean(fitting.categorical_loss(y, scores)))
    for _ in range(context.updates):
        probabilities = fitting.softmax(scores)
        fit = fitting.compiled_correction if context.compiled else fitting.correction
        step = fit(y, probabilities, codes, size)
        step[~eligible] = 0
        proposal = best + step
        output = lookup_values(codes, proposal, fallback) + bg
        loss = float(np.mean(fitting.categorical_loss(y, output)))
        if loss >= prior - 1e-10:
            break
        prior, best, scores = loss, proposal, output
    return lookup_expression(key, best, fallback)
