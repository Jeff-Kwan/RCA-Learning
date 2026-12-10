"""Operator-local loss requirements shared by indexed and statistical search."""

from dataclasses import dataclass

import numpy as np

from .representation import EXTENDED, SIGNATURES


@dataclass(frozen=True, slots=True)
class ExactRequirement:
    target: np.ndarray

    def loss(self, values):
        return np.not_equal(values, self.target)

    def matches(self, values):
        return np.array_equal(values, self.target)


@dataclass(frozen=True, slots=True)
class ScalarRequirement:
    target: np.ndarray
    weights: np.ndarray | None = None

    def loss(self, values):
        error = np.subtract(values, self.target, dtype=float)
        if self.weights is None:
            return error**2
        # A zero-weight row imposes no demand, even if its trial output is invalid.
        error = np.where(self.weights > 0., error, 0.)
        return self.weights * error**2

    def fit_affine(self, values):
        return affine_fit(values, self.target, self.weights)


@dataclass(frozen=True, slots=True)
class BooleanRequirement:
    false_loss: np.ndarray
    true_loss: np.ndarray

    def loss(self, values):
        return np.where(values, self.true_loss, self.false_loss)

    @property
    def preference(self):
        return self.true_loss < self.false_loss

    @property
    def weights(self):
        return np.abs(np.subtract(self.true_loss, self.false_loss, dtype=float))

    def fit_threshold(self, values):
        from .fitting import thresholds

        return thresholds(values, self.false_loss, self.true_loss)


@dataclass(frozen=True, slots=True)
class KeyRequirement:
    """The final column is the loss of the lookup's fallback value."""

    costs: np.ndarray

    def loss(self, keys):
        keys = np.asarray(keys)
        n = self.costs.shape[1] - 1
        indices = np.where((keys >= 0) & (keys < n), keys, n)
        return self.costs[np.arange(len(self.costs)), indices]

    @property
    def best_keys(self):
        n = self.costs.shape[1] - 1
        answer = self.costs.argmin(axis=1)
        return np.where(answer == n, -1, answer)


@dataclass(frozen=True, slots=True)
class DeferredRequirement:
    evaluator: object

    def loss(self, values):
        return self.evaluator(values)


@dataclass(frozen=True, slots=True)
class ComparisonRequirement:
    """Weighted inequalities on an operand with a known comparison boundary."""

    boundary: np.ndarray
    boolean: BooleanRequirement
    relation: object

    def loss(self, values):
        return self.boolean.loss(self.relation(values, self.boundary))


@dataclass(frozen=True, slots=True)
class ThresholdRequirement:
    values: np.ndarray
    boolean: BooleanRequirement

    def loss(self, cut):
        return self.boolean.loss(self.values <= cut)

    def solve(self):
        return self.boolean.fit_threshold(self.values)


@dataclass(frozen=True, slots=True)
class RoutedRequirement:
    parent: object
    active: np.ndarray
    other: np.ndarray

    def loss(self, values):
        mask = self.active.reshape((-1,) + (1,) * (np.ndim(self.other) - 1))
        return self.parent.loss(np.where(mask, values, self.other))

    def restricted(self):
        """Return an explicit fitting requirement for supported rowwise losses."""
        if isinstance(self.parent, ScalarRequirement):
            weights = self.parent.weights
            return ScalarRequirement(self.parent.target[self.active], None if weights is None else weights[self.active])
        if isinstance(self.parent, BooleanRequirement):
            return BooleanRequirement(self.parent.false_loss[self.active], self.parent.true_loss[self.active])
        if isinstance(self.parent, ExactRequirement):
            return ExactRequirement(self.parent.target[self.active])
        return None


def affine_fit(values, target, weights=None):
    """Weighted scalar least squares with intercept and centered, scaled moments."""
    x, y = np.asarray(values, dtype=float), np.asarray(target, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("Expected aligned nonempty scalar observations")
    if weights is None:
        w = np.ones_like(x)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != x.shape or not np.isfinite(w).all() or np.any(w < 0.):
            raise ValueError("Weights must be aligned, finite and nonnegative")
        active = w > 0.
        if not active.any():
            return 0., 0.
        if not active.all():
            x, y, w = x[active], y[active], w[active]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Active observations must be finite")
    w = w / w.max()
    w /= w.sum()
    def scaled_offsets(array):
        anchor = array[0]
        with np.errstate(over="ignore"):
            offsets = array - anchor
        if not np.isfinite(offsets).all():
            anchor, offsets = 0., array
        scale = np.max(np.abs(offsets)) or 1.
        return offsets / scale, anchor, scale

    u, x_anchor, x_scale = scaled_offsets(x)
    v, y_anchor, y_scale = scaled_offsets(y)
    x_mean, y_mean = np.sum(w * u), np.sum(w * v)
    mean_y = y_anchor + y_mean * y_scale
    centered = u - x_mean
    variance = np.sum(w * centered**2)
    if variance <= np.finfo(float).eps**2:
        return 0., float(mean_y)
    slope = np.sum(w * centered * (v - y_mean)) / variance
    a = float((slope / x_scale) * y_scale)
    b = float((y_anchor - a * x_anchor) + y_scale * (y_mean - slope * x_mean))
    if not np.isfinite(a) or not np.isfinite(b):
        return 0., float(mean_y)
    return a, b



def affine_product_fit(requirement, multiplier, values, *, backwards=None):
    """Fit A*(slope*B+intercept) with a forward linear solve or valid pullback."""
    multiplier, values = np.asarray(multiplier, dtype=float), np.asarray(values, dtype=float)
    active = (np.ones_like(multiplier, dtype=bool) if requirement.weights is None else requirement.weights > 0.)
    if not np.any(active & (multiplier != 0.)):
        return 0., 0.
    if isinstance(backwards, ScalarRequirement):
        positive = backwards.weights > 0.
        if (np.isfinite(backwards.weights).all() and np.isfinite(backwards.target[positive]).all()
                and np.isfinite(values[positive]).all()):
            return backwards.fit_affine(values)
    a, b, target = multiplier[active], values[active], requirement.target[active]
    with np.errstate(over="ignore", invalid="ignore"):
        design = np.column_stack((a * b, a))
        if requirement.weights is not None:
            weights = np.sqrt(requirement.weights[active])
            design *= weights[:, None]
            target = target * weights
    if np.isfinite(design).all() and np.isfinite(target).all():
        return tuple(np.linalg.lstsq(design, target, rcond=None)[0])
    return None


def conditional_requirement(loss, yes, no):
    """Pull a downstream loss through fixed branches to the unknown gate."""
    return BooleanRequirement(loss(no), loss(yes))


def lookup_values(codes, table, default):
    codes = np.asarray(codes)
    rows = np.asarray((*table, default), dtype=float)
    n = len(rows) - 1
    return rows[np.where((codes >= 0) & (codes < n), codes, n)]


def lookup_requirement(loss, table, default, n, max_cells=2**18):
    """Use a small finite lookup loss or evaluate its pullback on demand."""
    if (len(table) + 1) * n > max_cells:
        return DeferredRequirement(lambda keys: loss(lookup_values(keys, table, default)))
    columns = (loss(np.broadcast_to(value, (n, *np.shape(default)))) for value in (*table, default))
    return KeyRequirement(np.column_stack(tuple(columns)))


def exact_numeric_probes(target, known):
    """Modulo-int32 fingerprints for the shared additive and absolute join."""
    left = np.subtract(known, target, dtype=np.int32)
    right = np.add(known, target, dtype=np.int32)
    return np.subtract(target, known, dtype=np.int32), left, right


def xor_partner(target, known):
    """XOR is self-inverse for both Boolean arrays and packed fingerprints."""
    return target ^ known


def _numeric(op, requirement, known, operand, kind):
    add = op in ("add", "add_seq", "combine")
    mul = op == "mul"
    subtract_right = not add and not mul and operand == 1
    reverse = (lambda a: known - a) if subtract_right else (lambda a: a - known)
    forward = (lambda a: a + known) if add else (lambda a: a * known) if mul else reverse
    exact = isinstance(requirement, ExactRequirement)
    integer = kind in ("int", "seq") or (kind is None and exact and requirement.target.dtype.kind in "iu")
    if integer:
        # Native integer arithmetic wraps. A least-squares linear pullback
        # would be unsound here without a proved range for the unknown input.
        if not exact or mul:
            lhs, rhs = (known, None) if subtract_right else (None, known)
            algebra = np.add if add else np.multiply if mul else np.subtract
            return DeferredRequirement(lambda a: requirement.loss(
                algebra(a if lhs is None else lhs, a if rhs is None else rhs, dtype=np.int32)))
        goal, left, right = exact_numeric_probes(requirement.target, known)
        return ExactRequirement(goal if add else left if subtract_right else right)
    if isinstance(requirement, ScalarRequirement):
        y = requirement.target
        if mul:
            b = np.asarray(known, dtype=float)
            targets = np.divide(y, b, out=np.zeros_like(y, dtype=float), where=b != 0.)
            scale = b**2
            weights = scale if requirement.weights is None else requirement.weights * scale
            return ScalarRequirement(targets, np.broadcast_to(weights, y.shape))
        target = y - known if add else known - y if subtract_right else y + known
        return ScalarRequirement(target, requirement.weights)
    return DeferredRequirement(lambda a: requirement.loss(forward(a)))


def _affine(op, requirement, known, operand, kind):
    if operand != 0:
        return None
    slope, intercept = known
    if isinstance(requirement, ScalarRequirement):
        shifted = ScalarRequirement(requirement.target - intercept, requirement.weights)
        return _numeric("mul", shifted, slope, operand, "real")
    return DeferredRequirement(lambda x: requirement.loss(slope * x + intercept))


def _logical(op, requirement, known, operand, kind):
    if op == "not":
        if isinstance(requirement, ExactRequirement):
            return ExactRequirement(~np.asarray(requirement.target, dtype=bool))
        return BooleanRequirement(requirement.loss(True), requirement.loss(False))
    b = np.asarray(known, dtype=bool)
    if op == "xor" and isinstance(requirement, ExactRequirement):
        return ExactRequirement(xor_partner(requirement.target, b))
    if op == "xor":
        return BooleanRequirement(requirement.loss(b), requirement.loss(~b))
    if op == "both":
        return BooleanRequirement(requirement.loss(False), requirement.loss(b))
    return BooleanRequirement(requirement.loss(b), requirement.loss(True))


def _comparison(op, requirement, known, operand, kind):
    boolean = (requirement if isinstance(requirement, BooleanRequirement)
               else BooleanRequirement(requirement.loss(False), requirement.loss(True)))
    if op == "threshold" and operand == 1:
        return ThresholdRequirement(np.asarray(known), boolean)
    relation = np.less if operand == 0 else np.greater
    if op == "threshold":
        relation = np.less_equal
    elif op == "equal":
        relation = np.equal
    return ComparisonRequirement(np.asarray(known), boolean, relation)


def _choice(op, requirement, known, operand, kind):
    if operand == 0:
        return conditional_requirement(requirement.loss, *known)
    gate, other = known
    mask = np.asarray(gate, dtype=bool)
    return RoutedRequirement(requirement, mask if operand == 1 else ~mask, other)


def _lookup(op, requirement, known, operand, kind):
    if operand != 0:
        return None
    table, default, *rows = known
    if not rows:
        if isinstance(requirement, BooleanRequirement):
            rows = [len(requirement.false_loss)]
        elif isinstance(requirement, (ExactRequirement, ScalarRequirement)):
            rows = [len(requirement.target)]
        else:
            return DeferredRequirement(lambda keys: requirement.loss(lookup_values(keys, table, default)))
    return lookup_requirement(requirement.loss, table, default, rows[0])


@dataclass(frozen=True, slots=True)
class Operator:
    signature: tuple
    family: str
    backward: object = None


_RULES = {
    **dict.fromkeys(("add", "sub", "add_seq", "sub_seq", "combine", "mul"), _numeric),
    "affine": _affine,
    **dict.fromkeys(("not", "xor", "both", "either"), _logical),
    **dict.fromkeys(("lt", "equal", "threshold"), _comparison),
    **dict.fromkeys(("choose", "select"), _choice),
    "lookup": _lookup,
}
_FAMILIES = {
    "arithmetic": ("add", "sub", "add_seq", "sub_seq", "combine", "mul", "affine", "real", "scalar",
                   "abs", "absdiff", "absdiff_seq", "minimum", "maximum", "floordiv"),
    "logical": ("not", "xor", "both", "either", "lt", "equal", "threshold", "flag"),
    "conditional": ("choose", "select"),
    "associative": ("lookup", "key", "pair_key", "scores"),
}
_FAMILY = {operator: name for name, members in _FAMILIES.items() for operator in members}
OPERATORS = {name: Operator(signature, _FAMILY.get(name, "aggregation"), _RULES.get(name))
             for name, signature in (SIGNATURES | EXTENDED).items()}


def pullback(op, requirement, known=None, operand=0, *, kind=None):
    """Pull an observation-wise loss through one known-argument operator.

    A lookup's known arguments are (table, default, count). For a choice,
    pass (yes, no) when fitting the gate, or (gate, other) when fitting a branch.
    A scalar multiplicative pullback omits the unavoidable constant loss on
    zero-multiplier rows. Those rows carry zero fitting weight.
    """
    spec = OPERATORS.get(op)
    if spec is None or spec.backward is None or not 0 <= operand < len(spec.signature[1]):
        return None
    return spec.backward(op, requirement, known, operand, kind)
