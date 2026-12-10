"""Operator-local loss requirements shared by indexed and statistical search."""

from dataclasses import dataclass

import numpy as np

from .representation import OPERATIONS, PRIMITIVE_SIGNATURES, lookup_values as _lookup_values


_KNOWN_OPERATIONS = OPERATIONS | {"combine": np.add, "mul": np.multiply}


def known_output(op, known, values, operand, kind=None):
    """Evaluate a partial composition on the aligned rows of its requirement."""
    if op in ("choose", "select"):
        if operand == 0:
            mask, yes, no = values, *known
            rank = np.ndim(yes)
        else:
            mask, other = known
            rank = np.ndim(other)
            yes, no = (values, other) if operand == 1 else (other, values)
        return np.where(mask.reshape((-1,) + (1,) * (rank - 1)), yes, no)
    if op == "lookup":
        return lookup_values(values, *known[:2])
    if op == "affine":
        slope, intercept = known
        return slope * values + intercept
    lhs, rhs = (values, known) if operand == 0 else (known, values)
    if op == "threshold":
        return lhs <= rhs
    operation = _KNOWN_OPERATIONS[op]
    if op in ("add", "sub", "add_seq", "sub_seq", "combine", "mul"):
        if kind in ("int", "seq"):
            return operation(lhs, rhs, dtype=np.int32)
        if kind == "real":
            return operation(lhs, rhs, dtype=float)
    return operation(lhs, rhs)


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

    def fit_threshold(self, values, *, invert=False):
        from .fitting import thresholds

        if invert:
            return thresholds(values, self.true_loss, self.false_loss)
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
class BoundRequirement:
    """Retain a local comparison or branch with one operand left to resolve."""

    parent: object
    op: str
    known: object
    operand: int

    def loss(self, values):
        return self.parent.loss(known_output(self.op, self.known, values, self.operand))

    def solve(self):
        if self.op == "threshold" and self.operand == 1:
            return self.parent.fit_threshold(self.known)
        raise ValueError("Only a requirement for a threshold cut has an analytical solve")

    def restricted(self):
        if self.op == "choose":
            active, _ = self.known
            req = self.parent
            if isinstance(req, ScalarRequirement):
                return ScalarRequirement(req.target[active], None if req.weights is None else req.weights[active])
            if isinstance(req, BooleanRequirement):
                return BooleanRequirement(req.false_loss[active], req.true_loss[active])
            if isinstance(req, ExactRequirement):
                return ExactRequirement(req.target[active])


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
    return _lookup_values(np.asarray(codes), table, default)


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


def pack(values):
    return int.from_bytes(np.packbits(values, bitorder="little"), "little")


def signature(values, kind):
    return pack(values) if kind == "bool" else values.tobytes()


def xor_matches(index, target, anchor):
    """Return operands with the exact Boolean complement needed by an XOR."""
    return index.get(xor_partner(target, anchor), ())


def _numeric(op, requirement, known, operand, kind):
    add = op in ("add", "add_seq", "combine")
    mul = op == "mul"
    subtract_right = not add and not mul and operand == 1
    exact = isinstance(requirement, ExactRequirement)
    integer = kind in ("int", "seq") or (kind is None and exact and requirement.target.dtype.kind in "iu")
    if integer:
        # Native integer arithmetic wraps. A least-squares linear pullback
        # would be unsound here without a proved range for the unknown input.
        if not exact or mul:
            return DeferredRequirement(lambda a: requirement.loss(known_output(op, known, a, operand, "int")))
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
    return DeferredRequirement(lambda a: requirement.loss(known_output(op, known, a, operand)))


def _affine(op, requirement, known, operand, kind):
    if operand != 0:
        return None
    slope, intercept = known
    if isinstance(requirement, ScalarRequirement):
        shifted = ScalarRequirement(requirement.target - intercept, requirement.weights)
        return _numeric("mul", shifted, slope, operand, "real")
    return DeferredRequirement(lambda x: requirement.loss(known_output("affine", known, x, 0)))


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
    return BoundRequirement(boolean, op, np.asarray(known), operand)


def _choice(op, requirement, known, operand, kind):
    if operand == 0:
        return conditional_requirement(requirement.loss, *known)
    gate, other = known
    mask = np.asarray(gate, dtype=bool)
    return BoundRequirement(requirement, "choose", (mask if operand == 1 else ~mask, other), 1)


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


_RULES = {
    **dict.fromkeys(("add", "sub", "add_seq", "sub_seq", "combine", "mul"), _numeric),
    "affine": _affine,
    **dict.fromkeys(("not", "xor", "both", "either"), _logical),
    **dict.fromkeys(("lt", "equal", "threshold"), _comparison),
    **dict.fromkeys(("choose", "select"), _choice),
    "lookup": _lookup,
}


def pullback(op, requirement, known=None, operand=0, *, kind=None):
    """Pull an observation-wise loss through one known-argument operator.

    A lookup's known arguments are (table, default, count). For a choice,
    pass (yes, no) when fitting the gate, or (gate, other) when fitting a branch.
    A scalar multiplicative pullback omits the unavoidable constant loss on
    zero-multiplier rows. Those rows carry zero fitting weight.
    """
    rule = _RULES.get(op)
    if rule is not None and 0 <= operand < len(PRIMITIVE_SIGNATURES[op][1]):
        return rule(op, requirement, known, operand, kind)
