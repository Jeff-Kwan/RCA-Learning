"""Finite real scalars, row-aligned real observations, and multiplication."""

import numpy as np

from ..plugins import Argument, Definition, Invocation, PrimitivePlugin, TypeDefinition
from ..representation import Application, Behavior, Discovery, Hypothesis, Pullback, Slot, Value
from .boolean import BOOLEAN, BooleanLossRequirement

REAL = "real"


def row_count(values: object) -> int:
    if (not isinstance(values, np.ndarray) or values.ndim != 1
            or values.dtype.kind != "f" or not np.isfinite(values).all()):
        raise ValueError("Expected a one-dimensional array of finite floats")
    return values.size


def _finite_float(value: object) -> bool:
    return isinstance(value, (float, np.floating)) and bool(np.isfinite(value))


def _broadcast(value: object, size: int) -> np.ndarray:
    return np.full(size, value, dtype=np.float64)


def _multiply(invocation: Invocation) -> np.ndarray:
    left, right = invocation.argument(0), invocation.argument(1)
    a = left.value if isinstance(left, Value) else left.values
    b = right.value if isinstance(right, Value) else right.values
    product = np.multiply(a, b)
    return _broadcast(product, invocation.size) if product.ndim == 0 else product


def _affine(invocation):
    source, slope, intercept = (invocation.argument(i) for i in range(3))
    values = _broadcast(source.value, invocation.size) if isinstance(source, Value) else source.values
    return values * slope.value + intercept.value


def _fit_affine(request):
    requirement = request.pullback.requirement if request.pullback else request.requirement
    fit = getattr(requirement, "fit_affine", None)
    term = request.hypothesis.structure
    if fit is None or not all(isinstance(arg, Slot) for arg in term.arguments[1:]):
        return
    if term.arguments[1].index == term.arguments[2].index:
        return  # Joint repeated-parameter fitting needs a different mathematical solve.
    values = request.computation.evaluate(term.arguments[0], request.observations).values
    coefficients = fit(values)
    bindings = {slot.index: Value(REAL, float(value))
                for slot, value in zip(term.arguments[1:], coefficients, strict=True)}
    bound = request.computation.bind(term, bindings)
    if request.available():
        yield Discovery(hypotheses=(Hypothesis(bound, request.hypothesis.context),))


def _propose_affine(request):
    seen = set()
    for record in request.evidence:
        for behavior in record.evidence:
            if not isinstance(behavior, Behavior) or behavior.structure.type != REAL:
                continue
            key = request.computation.structural_key(behavior.structure)
            if key in seen or not request.available():
                continue
            seen.add(key)
            term = Application("affine", (behavior.structure, Slot(1, REAL, "parameter"),
                                           Slot(2, REAL, "parameter")), REAL)
            yield Discovery(hypotheses=(Hypothesis(term, request.hypothesis.context),))


def _choose(invocation):
    def values(index):
        arg = invocation.argument(index)
        return arg.value if isinstance(arg, Value) else arg.values
    output = np.where(values(0), values(1), values(2))
    return _broadcast(output, invocation.size) if output.ndim == 0 else output


def _choice_pullback(requirement, operand, known):
    if operand != 0:
        return None
    false_loss = requirement.loss(known[2].values)
    true_loss = requirement.loss(known[1].values)
    return Pullback(BooleanLossRequirement(requirement.scope, false_loss, true_loss), "loss")


real = PrimitivePlugin(
    "real",
    types=(TypeDefinition(REAL, _finite_float, float, row_count, broadcast=_broadcast,
                          select_rows=lambda values, rows: values[np.asarray(rows, dtype=int)],
                          behavior_equal=np.array_equal,
                          behavior_key=lambda values: (len(values), (values.astype(float) + 0).tobytes())),),
    definitions=(
        Definition("mul", (Argument(REAL), Argument(REAL)), REAL, execute=_multiply),
        Definition("affine", (Argument(REAL), Argument(REAL, "parameter"),
                              Argument(REAL, "parameter")), REAL,
                   execute=_affine, complete=_fit_affine, propose=_propose_affine),
    ),
)


real_choice = PrimitivePlugin("real_choice", definitions=(
    Definition("choose_real", (Argument(BOOLEAN), Argument(REAL), Argument(REAL)), REAL,
               execute=_choose, pullback=_choice_pullback),
))
