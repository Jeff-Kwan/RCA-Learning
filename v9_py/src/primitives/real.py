"""Finite real scalars, row-aligned real observations, and multiplication."""

import numpy as np

from ..plugins import Argument, Definition, Invocation, ParameterRelation, PrimitivePlugin, TypeDefinition
from ..representation import Application, Behavior, Discovery, Hypothesis, LanguageModification, Pullback, Slot, Value, Witness
from .boolean import BOOLEAN, BooleanLossRequirement
from .matching import InverseRequirement, conditional, branch_pullback, pair_matches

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


def _add(invocation):
    arguments = [invocation.argument(i) for i in range(2)]
    values = [arg.value if isinstance(arg, Value) else arg.values for arg in arguments]
    result = np.add(*values)
    return _broadcast(result, invocation.size) if result.ndim == 0 else result


def _addition_pullback(requirement, operand, known):
    shift = getattr(requirement, "shifted", None)
    if shift is None:
        return None
    return Pullback(shift(known[1 - operand].values), "loss")


def _complete_add(request):
    yield from _fit_affine(request)
    requirement = request.pullback.requirement if request.pullback else request.requirement
    shift = getattr(requirement, "shifted", None)
    term = request.hypothesis.structure
    if shift is None:
        return
    for index, slot in enumerate(term.arguments):
        partner = term.arguments[1 - index]
        if (isinstance(slot, Slot) and slot.role == "operand"
                and not request.computation.unresolved(partner) and request.available()):
            values = request.computation.evaluate(partner, request.observations).values
            yield Discovery(hypotheses=(Hypothesis(term, request.hypothesis.context,
                                                  ((slot.index, shift(values)),)),))


def _linear_form(term, request):
    """Affine parameter algebra belongs to the real operations, not RCA."""
    zero, one = np.zeros(request.size), np.ones(request.size)
    if isinstance(term, Slot):
        if term.type != REAL or term.role != "parameter":
            raise ValueError("A missing computational operand is not a fitted coefficient")
        return zero, {term.index: one}
    if not request.computation.unresolved(term):
        return request.computation.evaluate(term, request.observations).values, {}
    def add(left, right):
        a, x = left
        b, y = right
        return a + b, {key: x.get(key, zero) + y.get(key, zero) for key in x.keys() | y.keys()}
    def multiply(left, right):
        a, x = left
        b, y = right
        if x and y:
            raise ValueError("Nonlinear parameter product has no declared linear solve")
        return a * b, {key: value * b for key, value in x.items()} | {
            key: value * a for key, value in y.items()}
    parts = [_linear_form(arg, request) for arg in term.arguments]
    if term.definition == "add":
        return add(*parts)
    if term.definition == "mul":
        return multiply(*parts)
    if term.definition == "affine":
        return add(multiply(parts[0], parts[1]), parts[2])
    raise ValueError("No declared linear relationship for this operation")


def _fit_affine(request):
    requirement = request.pullback.requirement if request.pullback else request.requirement
    fit = getattr(requirement, "fit_linear", None)
    if fit is None or not request.available():
        return
    term = request.hypothesis.structure
    scalar_fit = getattr(requirement, "fit_affine", None)
    if (scalar_fit is not None and isinstance(term, Application) and term.definition == "affine"
            and not request.computation.unresolved(term.arguments[0])
            and all(isinstance(arg, Slot) and arg.type == REAL and arg.role == "parameter"
                    for arg in term.arguments[1:])
            and term.arguments[1].index != term.arguments[2].index):
        values = request.computation.evaluate(term.arguments[0], request.observations).values
        if not request.available():
            return
        coefficients = scalar_fit(values)
        indices = tuple(slot.index for slot in term.arguments[1:])
    else:
        try:
            offset, columns = _linear_form(term, request)
        except ValueError:
            return
        if not columns or not request.available():
            return
        coefficients = fit(tuple(columns.values()), offset)
        indices = tuple(columns)
    bindings = {index: Value(REAL, float(value))
                for index, value in zip(indices, coefficients, strict=True)}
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
    return conditional(invocation, np.float64)


def _choice_pullback(requirement, operand, known):
    if operand != 0:
        return branch_pullback(requirement, operand, known)
    if not getattr(requirement, "row_local", False):
        branches = known[1].values, known[2].values
        replay = lambda gate, branches: np.where(gate, *branches)
        return Pullback(InverseRequirement(requirement, branches, replay, BOOLEAN, 0), "loss")
    false_loss = requirement.loss(known[2].values)
    true_loss = requirement.loss(known[1].values)
    return Pullback(BooleanLossRequirement(requirement.scope, false_loss, true_loss), "loss")


def _related_parameters(definition, witnesses, computation):
    """Compress affine coefficients with a shared offset, validated by reconstruction."""
    term = definition.schema
    slope, intercept = term.arguments[1:]
    if not isinstance(slope, Slot) or not isinstance(intercept, Slot) or slope.index == intercept.index:
        return
    offsets = [dict(witness.bindings)[intercept.index].value - dict(witness.bindings)[slope.index].value
               for witness in witnesses]
    if not offsets or any(offset != offsets[0] for offset in offsets):
        return
    # This small rule handles a trailing coefficient; other layouts use structural generalization.
    if intercept.index != len(definition.inputs) - 1:
        return
    offset = offsets[0]
    relation = ParameterRelation(intercept, (slope.index,),
        lambda values: Value(REAL, float(values[0].value + offset)), ("real.offset", float(offset)))
    related = Definition(definition.name + ":offset", definition.inputs[:-1], definition.output,
                         schema=term, relations=(relation,))
    support = tuple(Witness(witness.structure, tuple((i, value) for i, value in witness.bindings
                    if i != intercept.index)) for witness in witnesses)
    yield LanguageModification(related, support)


real = PrimitivePlugin(
    "real",
    types=(TypeDefinition(REAL, _finite_float, float, row_count, broadcast=_broadcast,
                          select_rows=lambda values, rows: values[np.asarray(rows, dtype=int)],
                          behavior_equal=np.array_equal, concatenate=np.concatenate,
                          behavior_key=lambda values: (len(values), (values.astype(float) + 0).tobytes())),),
    definitions=(
        Definition("mul", (Argument(REAL), Argument(REAL)), REAL, execute=_multiply, row_local=True),
        Definition("affine", (Argument(REAL), Argument(REAL, "parameter"),
                              Argument(REAL, "parameter")), REAL,
                   execute=_affine, row_local=True, complete=_fit_affine, propose=_propose_affine, generalize=_related_parameters),
    ),
)


real_choice = PrimitivePlugin("real_choice", definitions=(
    Definition("choose_real", (Argument(BOOLEAN), Argument(REAL), Argument(REAL)), REAL,
               execute=_choose, row_local=True, pullback=_choice_pullback),
))


real_addition = PrimitivePlugin("real_addition", definitions=(
    Definition("add", (Argument(REAL), Argument(REAL)), REAL, execute=_add, row_local=True,
               complete=_complete_add, pullback=_addition_pullback,
               join=lambda request: pair_matches(request,"add",REAL,np.add,np.subtract,affine=True)),
))
