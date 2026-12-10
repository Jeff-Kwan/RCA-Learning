"""Native approximate fitting rules for RCA expressions and statistical tables."""

from operator import index

import numpy as np
from numba import njit


SMOOTHING = 0.5
NEWTON_REGULARIZATION = 1.0
NEWTON_CLIP = 2.0
NEWTON_DAMPING = 0.5


def softmax(scores):
    scores = np.asarray(scores)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def categorical_loss(q, scores):
    """Per-observation cross-entropy, including for fractional target mass."""
    q, scores = np.asarray(q), np.asarray(scores)
    if q.shape != scores.shape or q.ndim != 2:
        raise ValueError("Expected matching observation-by-class tables")
    shifted = scores - scores.max(axis=1, keepdims=True)
    return np.log(np.exp(shifted).sum(axis=1)) - np.einsum("ij,ij->i", q, shifted)


def boolean_target(loss0, loss1):
    """The Boolean counterfactual preference and its nonnegative importance."""
    a, b = np.asarray(loss0, dtype=np.float64), np.asarray(loss1, dtype=np.float64)
    return b < a, np.abs(a - b)


def weighted_boolean(prediction, loss0, loss1):
    """Mean counterfactual loss of a fixed Boolean expression."""
    return float(np.mean(np.where(prediction, loss1, loss0)))


def _cut(left, right):
    midpoint = left * 0.5 + right * 0.5
    return float(midpoint if midpoint < right else left)


def thresholds(values, loss0, loss1):
    """Optimal cut for value <= cut under two per-row losses."""
    x = np.asarray(values, dtype=np.float64)
    a, b = np.asarray(loss0, dtype=np.float64), np.asarray(loss1, dtype=np.float64)
    if x.ndim != 1 or a.shape != x.shape or b.shape != x.shape or len(x) == 0:
        raise ValueError("Expected nonempty scalar values with an aligned loss for each Boolean outcome")
    order = np.argsort(x, kind="stable")
    sorted_x = x[order]
    ends = np.r_[np.flatnonzero(sorted_x[:-1] < sorted_x[1:]), len(x) - 1]
    # For a cut with no true rows, the change in objective from all-false is zero.
    delta = np.cumsum((b - a)[order])[ends]
    best = int(np.argmin(delta))
    if delta[best] >= 0:
        return float(np.nextafter(sorted_x[0], -np.inf))
    leaf = ends[best]
    if leaf + 1 == len(x):
        return float(sorted_x[leaf])
    return _cut(sorted_x[leaf], sorted_x[leaf + 1])


def fit_bins(values, bins):
    """Fitting-only quantile edges and their right-inclusive key codes."""
    x = np.asarray(values, dtype=np.float64)
    bins = index(bins)
    if x.ndim != 1 or len(x) == 0 or bins < 1 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite scalar values and a positive bin count")
    low, high = x.min(), x.max()
    if bins == 1 or low == high:
        return (), np.zeros(len(x), dtype=np.intp)
    edges = np.quantile(x, np.arange(1, bins) / bins)
    # Concentrated observations at the minimum still form their own useful bin.
    if np.any(edges <= low):
        first_nonminimum = x[x > low].min()
        boundary = _cut(low, first_nonminimum)
        edges[edges <= low] = boundary if boundary > low else first_nonminimum
    edges = np.unique(edges)
    return tuple(map(float, edges)), np.searchsorted(edges, x, side="right")


def _groups(codes, size, n):
    if codes is None:
        k = np.zeros(n, dtype=np.intp)
    else:
        k = np.asarray(codes)
        if k.shape != (n,) or k.dtype.kind not in "iu":
            raise ValueError("Expected one integer key code per observation")
        k = k.astype(np.intp, copy=False)
    bins = max(1, int(k.max(initial=-1)) + 1) if size is None else index(size)
    if bins < 1:
        raise ValueError("Expected a positive table size")
    observed = (k >= 0) & (k < bins)
    if observed.all():
        return k, bins, slice(None)
    return k[observed], bins, observed


def _class_sums(values, keys, size):
    return np.column_stack([np.bincount(keys, weights=column, minlength=size)
                            for column in values.T])


def frequency(q, codes=None, size=None):
    """Fit smoothed categorical log-probabilities and the global fallback."""
    q = np.asarray(q)
    if q.ndim != 2 or q.shape[1] == 0:
        raise ValueError("Expected an observation-by-class target distribution")
    prior = q.sum(axis=0, dtype=np.float64) + SMOOTHING
    fallback = np.log(prior / prior.sum())
    if codes is None and size is None:
        return fallback[None, :].copy(), fallback
    keys, size, observed = _groups(codes, size, len(q))
    masses = _class_sums(q[observed], keys, size)
    present = masses.sum(axis=1) > 0
    masses += SMOOTHING
    rows = np.log(masses / masses.sum(axis=1, keepdims=True))
    rows[~present] = fallback
    return rows, fallback


def numeric(y, codes=None, size=None, loss="mse"):
    """Fit lookup rows by means for squared error and medians for absolute error."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or len(y) == 0 or loss not in ("mse", "mae"):
        raise ValueError("Expected nonempty scalar targets and mse or mae")
    fallback = float(np.mean(y) if loss == "mse" else np.median(y))
    if codes is None and size is None:
        return np.array([fallback]), fallback
    keys, size, observed = _groups(codes, size, len(y))
    rows = np.full(size, fallback, dtype=np.float64)
    assigned = y[observed]
    counts = np.bincount(keys, minlength=size)
    if loss == "mse":
        totals = np.bincount(keys, weights=assigned, minlength=size)
        np.divide(totals, counts, out=rows, where=counts > 0)
    else:
        for group in np.flatnonzero(counts):
            rows[group] = np.median(assigned[keys == group])
    return rows, fallback


def correction(q, p, codes, size):
    """Fit centered, damped diagonal Newton score corrections per lookup key."""
    q, p = np.asarray(q), np.asarray(p)
    if q.shape != p.shape or q.ndim != 2 or q.shape[1] == 0:
        raise ValueError("Expected matching observation-by-class distributions")
    keys, size, observed = _groups(codes, size, len(q))
    probabilities = p[observed]
    residual = _class_sums(q[observed] - probabilities, keys, size)
    curvature = _class_sums(probabilities * (1 - probabilities), keys, size)
    residual /= curvature + NEWTON_REGULARIZATION
    np.clip(residual, -NEWTON_CLIP, NEWTON_CLIP, out=residual)
    residual *= NEWTON_DAMPING
    return residual - residual.mean(axis=1, keepdims=True)


def split_threshold(values, targets, task, loss="mse", *, min_support=2):
    """Propose a cut whose independently fitted constant branches improve the fit."""
    x, y = np.asarray(values, dtype=np.float64), np.asarray(targets)
    if x.ndim != 1 or y.ndim not in (1, 2) or len(x) != len(y) or min_support < 1:
        raise ValueError("Expected aligned scalar split values and target observations")
    if len(x) < 2 * min_support:
        return None
    order = np.argsort(x, kind="stable")
    ordered = x[order]
    ends = np.flatnonzero(ordered[:-1] < ordered[1:]) + 1
    ends = ends[(ends >= min_support) & (len(x) - ends >= min_support)]
    if not len(ends):
        return None
    left_n, right_n = ends, len(x) - ends
    y = y[order]
    if y.ndim == 2:
        sums = np.cumsum(y, axis=0, dtype=np.float64)
        left = sums[ends - 1]
        right = sums[-1] - left
        left_scores = np.log((left + SMOOTHING) / (left_n[:, None] + y.shape[1] * SMOOTHING))
        right_scores = np.log((right + SMOOTHING) / (right_n[:, None] + y.shape[1] * SMOOTHING))
        costs = -np.einsum("ij,ij->i", left, left_scores) - np.einsum("ij,ij->i", right, right_scores)
        total = sums[-1]
        incumbent = -float(total @ np.log((total + SMOOTHING) / (len(y) + y.shape[1] * SMOOTHING)))
    elif task in ("bool", "boolean"):
        prefix = np.cumsum(y, dtype=np.float64)
        left = prefix[ends - 1]
        right = prefix[-1] - left
        costs = np.minimum(left, left_n - left) + np.minimum(right, right_n - right)
        incumbent = min(prefix[-1], len(y) - prefix[-1])
    elif loss == "mse":
        scaled = y.astype(np.float64) - np.mean(y, dtype=np.float64)
        total = scaled @ scaled
        prefix = np.cumsum(scaled, dtype=np.float64)
        left = prefix[ends - 1]
        right = prefix[-1] - left
        costs = total - left**2 / left_n - right**2 / right_n
        incumbent = total
    elif loss == "mae":
        # A bounded sample of legal cuts avoids repeatedly sorting every prefix.
        draw = np.unique(np.linspace(0, len(ends) - 1, min(len(ends), 15), dtype=int))
        ends = ends[draw]
        costs = [np.abs(y[:end] - np.median(y[:end])).sum()
                 + np.abs(y[end:] - np.median(y[end:])).sum() for end in ends]
        incumbent = np.abs(y - np.median(y)).sum()
    else:
        raise ValueError("Expected mse or mae for scalar targets")
    best = int(np.argmin(costs))
    if costs[best] >= incumbent - 1e-12:
        return None
    cut = ends[best]
    return _cut(ordered[cut - 1], ordered[cut])


# These kernels accumulate into small table-sized arrays. The reference
# implementations above remain available for checking unchanged optimizers.


@njit(nogil=True)
def grouped_newton(q, p, codes, size, gate):
    classes = q.shape[1]
    parts = 1 if len(gate) == 0 else 2
    g = np.zeros((parts, size, classes))
    h = np.zeros_like(g)
    counts = np.zeros((parts, size), np.int64)
    for i, key in enumerate(codes):
        if 0 <= key < size:
            counts[0, key] += 1
            for c in range(classes):
                probability = p[i, c]
                grad = q[i, c] - probability
                curve = probability * (1. - probability)
                g[0, key, c] += grad
                h[0, key, c] += curve
            if parts == 2 and gate[i]:
                counts[1, key] += 1
                for c in range(classes):
                    probability = p[i, c]
                    g[1, key, c] += q[i, c] - probability
                    h[1, key, c] += probability * (1. - probability)
    if parts == 2:
        g[0] -= g[1]
        h[0] -= h[1]
        counts[0] -= counts[1]
    return g, h, counts


@njit(nogil=True)
def grouped_sums(values, codes, size, gate):
    width = values.shape[1]
    parts = 1 if len(gate) == 0 else 2
    sums = np.zeros((parts, size, width))
    squared = np.zeros_like(sums)
    counts = np.zeros((parts, size), np.int64)
    for i, key in enumerate(codes):
        if 0 <= key < size:
            counts[0, key] += 1
            for j in range(width):
                value = values[i, j]
                sums[0, key, j] += value
                squared[0, key, j] += value * value
            if parts == 2 and gate[i]:
                counts[1, key] += 1
                for j in range(width):
                    value = values[i, j]
                    sums[1, key, j] += value
                    squared[1, key, j] += value * value
    if parts == 2:
        counts[0] -= counts[1]
        sums[0] -= sums[1]
        squared[0] -= squared[1]
    return sums, squared, counts


EMPTY_GATE = np.empty(0, dtype=bool)


def newton_step(g, h):
    update = np.clip(g / (h + NEWTON_REGULARIZATION), -NEWTON_CLIP, NEWTON_CLIP) * NEWTON_DAMPING
    return update - update.mean(axis=-1, keepdims=True)


def quadratic_gain(g, h, update):
    return float(np.sum(g * update - .5 * (h + NEWTON_REGULARIZATION) * update**2))


def compiled_correction(q, p, codes, size):
    g, h, _ = grouped_newton(q, p, codes, size, EMPTY_GATE)
    return newton_step(g, h)[0]


def warmup():
    q = np.full((4, 2), .5)
    k = np.arange(4, dtype=np.int32)
    grouped_newton(q, q, k, 4, EMPTY_GATE)
    grouped_sums(q, k, 4, EMPTY_GATE)
