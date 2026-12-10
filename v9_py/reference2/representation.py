"""Immutable typed expressions and batch execution for the consolidated learner."""

from dataclasses import dataclass, field
from operator import index
from math import isfinite, prod

import numpy as np


# The legacy group also defines the grammar used by exact synthesis.
WIDTH = 16
SIGNATURES = {
    "input": ("seq", ()), "read": ("int", ("position",)),
    "const": ("int", ("literal",)), "sum_window": ("int", ("position", "width")),
    "add": ("int", ("int", "int")), "sub": ("int", ("int", "int")),
    "absdiff": ("int", ("int", "int")), "minimum": ("int", ("int", "int")),
    "lt": ("bool", ("int", "int")), "equal": ("bool", ("int", "int")),
    "not": ("bool", ("bool",)), "xor": ("bool", ("bool", "bool")),
    "both": ("bool", ("bool", "bool")), "either": ("bool", ("bool", "bool")),
    "select": ("int", ("bool", "int", "int")),
    "shift": ("seq", ("seq", "offset")), "add_seq": ("seq", ("seq", "seq")),
    "sub_seq": ("seq", ("seq", "seq")), "absdiff_seq": ("seq", ("seq", "seq")),
}

EXTENDED = {
    "at": ("int", ("nonnegative",)),
    "rect": ("int", ("nonnegative",) * 4),
    "scalar": ("real", ("finite",)),
    "real": ("real", ("int",)),
    "affine": ("real", ("numeric", "finite", "finite")),
    "flag": ("bool", ("bit",)),
    "scores": ("scores", ("vector",)),
    "threshold": ("bool", ("numeric", "finite")),
    "key": ("key", ("key_source", "edges")),
    "pair_key": ("key", ("key", "key", "positive")),
    "lookup": ("predictor", ("key", "table", "value")),
    "choose": ("branch", ("bool", "any", "any")),
    "combine": ("combination", ("additive", "additive")),
    "mul": ("product", ("numeric", "numeric")),
    "abs": ("int", ("int",)),
    "maximum": ("int", ("int", "int")),
    "floordiv": ("int", ("int", "int")),
    "slice": ("seq", ("seq", "nonnegative", "nonnegative")),
    **dict.fromkeys(("length", "count", "sum", "min", "max"), ("int", ("seq",))),
    "mean": ("real", ("seq",)),
}

PRIMITIVE_SIGNATURES = SIGNATURES | EXTENDED

# The bounded legacy atom domains guide exact synthesis. General primitives
# validate their literals independently of those candidate-generation bounds.
DOMAINS = {"position": range(WIDTH), "literal": range(-3, 4),
           "width": range(2, 7), "offset": range(-5, 6)}

TYPES = {"int", "bool", "seq", "real", "scores", "key"}
NUMERIC_KINDS = ("int", "real")
KEY_SOURCE_KINDS = (*NUMERIC_KINDS, "bool")
EXPRESSION_ROLES = {
    "numeric": set(NUMERIC_KINDS),
    "key_source": set(KEY_SOURCE_KINDS),
    "any": TYPES,
    "additive": {*NUMERIC_KINDS, "scores"},
}

# This is the frontier's commutativity policy. Abstraction also canonicalizes
# maximum and integer multiplication.
COMMUTATIVE = {"add", "absdiff", "minimum", "equal", "xor", "both", "either",
               "add_seq", "absdiff_seq"}

_FAMILY_GROUPS = {
    "arithmetic": ("add", "sub", "add_seq", "sub_seq", "combine", "mul", "affine", "real", "scalar",
                   "abs", "absdiff", "absdiff_seq", "minimum", "maximum", "floordiv"),
    "logical": ("not", "xor", "both", "either", "lt", "equal", "threshold", "flag"),
    "conditional": ("choose", "select"),
    "associative": ("lookup", "key", "pair_key", "scores"),
    "aggregation": ("read", "at", "rect", "sum_window", "mean", "sum", "min", "max", "count",
                    "input", "slice", "length", "const", "shift"),
}
REQUIREMENT_FAMILIES = {op: family for family, ops in _FAMILY_GROUPS.items() for op in ops}

_ARGUMENT_TYPES = {kind: {kind} for kind in TYPES} | EXPRESSION_ROLES
BRANCH_OPS = {"choose", "select", "both", "either"}


def finite(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError("Expected a finite number")
    return number


def literal(value, role):
    if role == "finite":
        return finite(value)
    if role in ("vector", "edges"):
        numbers = tuple(map(finite, value))
        if role == "vector" and not numbers:
            raise ValueError("A score vector must include at least one class")
        if role == "edges" and any(a >= b for a, b in zip(numbers, numbers[1:])):
            raise ValueError("Key edges must be strictly increasing")
        return numbers
    if role == "value":
        return literal(value, "vector") if isinstance(value, (tuple, list, np.ndarray)) else finite(value)
    if role == "table":
        return tuple(literal(row, "value") for row in value)
    integer = index(value)
    supported = (role == "positive" and integer > 0 or
                 role == "nonnegative" and integer >= 0 or
                 role == "bit" and integer in (0, 1) or
                 role in DOMAINS and integer in DOMAINS[role])
    if not supported or not -(2**31) <= integer < 2**31:
        raise ValueError(f"Invalid {role} literal")
    return integer

OPERATIONS = {
    "add": np.add, "sub": np.subtract, "minimum": np.minimum, "maximum": np.maximum, "lt": np.less,
    "equal": np.equal, "xor": np.logical_xor, "not": np.logical_not,
    "both": np.logical_and, "either": np.logical_or, "select": np.where,
    "add_seq": np.add, "sub_seq": np.subtract, "combine": np.add,
}


@dataclass(frozen=True, slots=True)
class Expr:
    op: str
    args: tuple = ()
    kind: str = field(init=False, compare=False, repr=False)
    units: int = field(init=False, compare=False)
    width: int = field(init=False, compare=False, repr=False)
    _hash: int = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        kind, roles = PRIMITIVE_SIGNATURES[self.op]
        if len(roles) != len(self.args):
            raise ValueError(f"Incorrect operand count for {self.op}")
        args = []
        units = 1
        for value, role in zip(self.args, roles, strict=True):
            kinds = _ARGUMENT_TYPES.get(role)
            if kinds is not None:
                if not isinstance(value, Expr) or value.kind not in kinds:
                    raise ValueError(f"{self.op} expects a {role} expression")
                units += value.units
            elif isinstance(value, Expr):
                raise ValueError(f"{self.op} expects a {role} literal")
            else:
                value = literal(value, role)
                units += description_units(value)
            args.append(value)
        args = tuple(args)
        width = 0 if kind == "seq" else 1
        if self.op == "sum_window" and sum(args) > WIDTH:
            raise ValueError("Window outside the input")
        if self.op == "rect" and not (args[0] < args[2] and args[1] < args[3]):
            raise ValueError("Invalid rectangle")
        if self.op == "slice":
            if args[1] > args[2]:
                raise ValueError("Invalid slice")
            # A dynamic input width is represented by zero. Empty slices are
            # disallowed so a zero width always has one meaning.
            if args[1] == args[2] or args[0].width and args[2] > args[0].width:
                raise ValueError("Slice must be nonempty and within its collection")
            width = args[2] - args[1]
        elif self.op == "shift":
            width = args[0].width
        elif self.op in ("add_seq", "sub_seq", "absdiff_seq"):
            if args[0].width != args[1].width:
                raise ValueError("Sequence operands must share a width")
            width = args[0].width
        elif self.op in ("choose", "combine"):
            a, b = args[-2:]
            if (a.kind, a.width) != (b.kind, b.width):
                raise ValueError(f"{self.op} needs matching operand types and widths")
            kind, width = a.kind, a.width
        elif self.op == "mul":
            kind = "real" if any(a.kind == "real" for a in args) else "int"
        elif self.op == "lookup":
            default = args[2]
            width = len(default) if isinstance(default, tuple) else 1
            kind = "scores" if isinstance(default, tuple) else "real"
            if any(isinstance(row, tuple) != isinstance(default, tuple)
                   or isinstance(row, tuple) and len(row) != width for row in args[1]):
                raise ValueError("Lookup rows and default must share type and width")
        elif self.op == "scores":
            width = len(args[0])
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "_hash", hash((self.op, args)))

    def __hash__(self):
        return self._hash

    def __reduce__(self):
        return Expr, (self.op, self.args)


def description_units(arg):
    if isinstance(arg, Expr):
        return arg.units
    if isinstance(arg, tuple):
        return 1 + sum(map(description_units, arg))
    return 1


def term(op, *args):
    return Expr(op, args)


_FALSE, _TRUE = term("flag", 0), term("flag", 1)


def branches(node):
    """Return the condition and its lazy alternatives."""
    if node.op == "both":
        return (*node.args, _FALSE)
    if node.op == "either":
        guard, otherwise = node.args
        return guard, _TRUE, otherwise
    return node.args


def to_data(node):
    return [node.op, *(to_data(arg) if isinstance(arg, Expr) else arg for arg in node.args)]


def from_data(data):
    def argument(value):
        if isinstance(value, (list, tuple)):
            if value and isinstance(value[0], str):
                return from_data(value)
            return tuple(map(argument, value))
        return value

    return term(data[0], *(argument(arg) for arg in data[1:]))


def child_at(node, path):
    """Follow expression argument indices in their original order."""
    for position in path:
        node = node.args[position]
    return node


def subterms(node):
    """Return unique subexpressions in dependency order."""
    ordered = {}

    def visit(expr):
        if expr not in ordered:
            for child in expr.args:
                if isinstance(child, Expr):
                    visit(child)
            ordered[expr] = None

    visit(node)
    return tuple(ordered)


def replace(node, path, operand):
    if not path:
        if node.kind != operand.kind:
            raise ValueError("Replacement must preserve the operand type")
        return operand
    child, *remaining = path
    args = list(node.args)
    args[child] = replace(args[child], remaining, operand)
    return term(node.op, *args)


def node_compatible(node, input_shape):
    """Check the input bounds of every explicit projection in an expression."""
    total = prod(input_shape)
    for part in subterms(node):
        if part.op in ("at", "read") and part.args[0] >= total:
            return False
        if part.op == "sum_window" and sum(part.args) > total:
            return False
        if part.op == "rect" and (len(input_shape) != 2 or part.args[2] > input_shape[0]
                                  or part.args[3] > input_shape[1]):
            return False
    return True


def argument_roles(node):
    return PRIMITIVE_SIGNATURES[node.op][1]


def literal_role(node, position):
    if node.op == "rect":
        return ("row", "column", "row", "column")[position]
    return argument_roles(node)[position]


def literal_domain(node, position, input_shape):
    """Return the template binding bounds for an input-relative literal."""
    role = literal_role(node, position)
    if role == "row":
        return 0, input_shape[0] + 1
    if role == "column":
        return 0, input_shape[1] + 1
    if role == "position":
        return 0, min(len(DOMAINS[role]), prod(input_shape))
    if role == "nonnegative" and node.op in ("at", "slice"):
        return 0, prod(input_shape) + (node.op == "slice")
    if role in DOMAINS:
        domain = DOMAINS[role]
        return domain.start, domain.stop
    if role == "bit":
        return 0, 2
    return None


def bind(template, arguments):
    """Instantiate a typed expression template whose slots are {'argument': name}."""
    if isinstance(template, dict):
        return arguments[template["argument"]]
    if isinstance(template, list):
        return term(template[0], *(bind(arg, arguments) for arg in template[1:]))
    return template


def flattened_input(x):
    return x if x.ndim == 2 else x.reshape(len(x), prod(x.shape[1:]))


def lookup_values(codes, rows, default):
    """Evaluate a lookup in float64, mapping invalid indices to its fallback row."""
    table = np.asarray((*rows, default), dtype=np.float64)
    count = len(table) - 1
    return table[np.where((codes >= 0) & (codes < count), codes, count)]


def forward(op, args, x):
    if op == "input":
        return flattened_input(x).astype(np.int32, copy=False)
    if op in ("read", "at"):
        return flattened_input(x)[:, args[0]].astype(np.int32, copy=False)
    if op == "rect":
        top, left, bottom, right = args
        if x.ndim != 3 or bottom > x.shape[1] or right > x.shape[2]:
            raise ValueError("Rectangle outside the input image")
        area = (bottom - top) * (right - left)
        return (x[:, top:bottom, left:right].sum(axis=(1, 2), dtype=np.int64) // area).astype(np.int32)
    if op in ("scalar", "flag"):
        return np.full(len(x), args[0], dtype=bool if op == "flag" else np.float64)
    if op == "real":
        return args[0].astype(np.float64)
    if op == "affine":
        values, slope, intercept = args
        return slope * values + intercept
    if op == "scores":
        return np.broadcast_to(args[0], (len(x), len(args[0])))
    if op == "threshold":
        return args[0] <= args[1]
    if op == "key":
        return np.searchsorted(args[1], args[0], side="right").astype(np.int32)
    if op == "pair_key":
        a, b, stride = args
        key = a.astype(np.int64) * stride + b
        return np.where((a >= 0) & (b >= 0) & (b < stride) & (key <= 2**31 - 1), key, -1).astype(np.int32)
    if op == "lookup":
        return lookup_values(*args)
    if op == "mul":
        a, b = args
        dtype = np.float64 if a.dtype.kind == "f" or b.dtype.kind == "f" else np.int32
        return np.multiply(a, b, dtype=dtype)
    if op == "abs":
        return np.abs(args[0], dtype=np.int32)
    if op == "floordiv":
        a, b = args
        # Undefined denominators map to zero. Arithmetic is signed int32.
        with np.errstate(over="ignore"):
            return np.floor_divide(a, b, out=np.zeros_like(a, dtype=np.int32), where=b != 0)
    if op == "slice":
        if args[2] > args[0].shape[1]:
            raise ValueError("Slice outside its collection")
        return args[0][:, args[1]:args[2]]
    if op == "length":
        return np.full(len(x), args[0].shape[1], dtype=np.int32)
    if op == "count":
        return np.count_nonzero(args[0], axis=1).astype(np.int32)
    if op == "sum":
        return args[0].sum(axis=1, dtype=np.int32)
    if op in ("min", "max", "mean"):
        return getattr(args[0], op)(axis=1)
    if op == "const":
        return np.full(len(x), args[0], dtype=np.int32)
    if op == "sum_window":
        start, count = args
        return flattened_input(x)[:, start:start + count].sum(axis=1, dtype=np.int32)
    if op == "shift":
        source, offset = args
        if not offset:
            return source
        values = np.zeros_like(source)
        if offset > 0:
            values[:, offset:] = source[:, :-offset]
        else:
            values[:, :offset] = source[:, -offset:]
        return values
    if op in ("absdiff", "absdiff_seq"):
        return np.abs(np.subtract(*args))
    return OPERATIONS[op](*args)


def evaluate(node, x, cache=None):
    """Evaluate an expression only on the rows that reach its branch."""
    if cache is None:
        cache = {}
    values = cache.get(node)
    if values is not None:
        return values
    if node.op in BRANCH_OPS:
        guard, left, right = branches(node)
        predicate = evaluate(guard, x, cache).astype(bool, copy=False)
        if not predicate.size:
            tail = ((node.width or flattened_input(x).shape[1]),) if node.kind in ("seq", "scores") else ()
            dtype = {"seq": np.int32, "int": np.int32, "key": np.int32, "bool": bool}.get(node.kind, np.float64)
            values = np.empty((0, *tail), dtype=dtype)
        elif predicate.all():
            values = evaluate(left, x, cache)
        elif not predicate.any():
            values = evaluate(right, x, cache)
        else:
            scope = getattr(cache, "scope", None)
            yes, no = (evaluate(left, x[predicate], scope(predicate) if scope else None),
                       evaluate(right, x[~predicate], scope(~predicate) if scope else None))
            values = np.empty((len(x), *yes.shape[1:]), dtype=np.result_type(yes, no))
            values[predicate], values[~predicate] = yes, no
    else:
        args = tuple(evaluate(child, x, cache) if isinstance(child, Expr) else child for child in node.args)
        values = forward(node.op, args, x)
    cache[node] = values
    return values


def fits_int32(values):
    return not ((values < -(2**31)).any() or (values >= 2**31).any())


def inputs(values):
    x = np.asarray(values)
    if x.ndim != 2 or x.shape[1] != WIDTH or x.dtype.kind not in "iu":
        raise ValueError(f"Expected integer inputs shaped (N, {WIDTH})")
    if x.dtype != np.int32 and not fits_int32(x):
        raise ValueError("Inputs must fit signed 32-bit integers")
    return x.astype(np.int32, copy=False)


def compile_program(node):
    """Prepare a callable reference program for exact learners and audit checks."""
    def predict(values):
        x = np.asarray(values)
        if x.ndim not in (2, 3) or x.dtype.kind not in "iu":
            raise ValueError("Expected batched integer observations")
        if x.ndim == 2 and x.shape[1] == WIDTH:
            x = inputs(x)
        return evaluate(node, x)

    return predict
