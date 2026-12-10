"""Signed int32 scalars and their arithmetic, comparison and selection operations."""

from functools import partial

import numpy as np

from ..plugins import Argument, Definition, PrimitivePlugin, TypeDefinition
from ..representation import Application, Discovery, Hypothesis, Pullback, Value
from .matching import InverseRequirement, inverse_matches, conditional, branch_pullback, raw_index, signature, pair_matches
from .boolean import BOOLEAN, BooleanLossRequirement, boolean

INTEGER = "int32"


def valid_integer(value):
    return (isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
            and -(2**31) <= int(value) < 2**31)


def row_count(values):
    if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype != np.int32:
        raise ValueError("Expected a one-dimensional int32 array")
    return len(values)


def _broadcast(value, size):
    return np.full(size, value, dtype=np.int32)


integer_type = TypeDefinition(
    INTEGER, valid_integer, int, row_count,
    select_rows=lambda values, rows: values[np.asarray(rows, dtype=int)],
    broadcast=_broadcast, behavior_equal=np.array_equal, concatenate=np.concatenate,
    behavior_key=lambda values: (len(values), values.tobytes()),
)


def _argument(invocation, index):
    argument = invocation.argument(index)
    return _broadcast(argument.value, invocation.size) if isinstance(argument, Value) else argument.values


def _binary(operation, invocation):
    return operation(_argument(invocation, 0), _argument(invocation, 1))


def _select(invocation):
    return conditional(invocation, np.int32)


def _select_pullback(requirement, operand, known):
    if operand != 0:
        return branch_pullback(requirement, operand, known)
    if not getattr(requirement, "row_local", False):
        branches = known[1].values, known[2].values
        replay = lambda gate, branches: np.where(gate, *branches)
        return Pullback(InverseRequirement(requirement, branches, replay, BOOLEAN, 0), "loss")
    return Pullback(BooleanLossRequirement(requirement.scope,
        requirement.loss(known[2].values), requirement.loss(known[1].values)), "loss")


def _probes(operation, target, known):
    if operation == "add":
        return (np.subtract(target, known, dtype=np.int32),)
    if operation == "sub":
        return (np.subtract(known, target, dtype=np.int32),)
    return (np.subtract(known, target, dtype=np.int32), np.add(known, target, dtype=np.int32))


def _absolute(left, right):
    return np.abs(np.subtract(left, right, dtype=np.int32))


def _inverse_pullback(operation, inverse, requirement, operand, known):
    other = known[1 - operand].values
    target = getattr(requirement, "target", None)
    probes = () if target is None else inverse(target, other)
    return Pullback(InverseRequirement(requirement, other, operation, INTEGER, operand,
                                      probes[0] if len(probes) == 1 else None), "loss")


def _literals(request):
    for value in (-1, 0, 1):
        if not request.available():
            return
        yield Discovery(hypotheses=(Hypothesis(Value(INTEGER, value)),))


def minimum_matches(request):
    bank = yield from raw_index(request, INTEGER, signature)
    target = getattr(request.requirement, "target", None)
    context = None if request.hypothesis is None else request.hypothesis.context
    ranked = []
    for left in tuple(bank.entries.values()):
        for right in tuple(bank.entries.values()):
            if not request.available():
                return
            exact = (target is not None and np.all(left.values >= target) and np.all(right.values >= target)
                     and np.all((left.values == target) | (right.values == target)))
            term = Application("int.minimum", (left.structure,right.structure), INTEGER)
            if exact:
                yield Discovery(hypotheses=(Hypothesis(term,context),))
            else:
                ranked.append((float(np.sum(request.requirement.loss(np.minimum(left.values,right.values)))),term))
                yield Discovery()
    for _, term in sorted(ranked,key=lambda item:item[0]):
        yield Discovery(hypotheses=(Hypothesis(term,context),))


integer = PrimitivePlugin(
    "integer", types=(integer_type, *boolean.types),
    definitions=(
        Definition("int.add", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.add), row_local=True, prepare=_literals,
                   propose=partial(inverse_matches, name="int.add", kind=INTEGER, operation=np.add,
                                   inverse=partial(_probes, "add")),
                   join=lambda request: pair_matches(request,"int.add",INTEGER,np.add,
                                                      lambda t,a:np.subtract(t,a,dtype=np.int32)),
                   pullback=partial(_inverse_pullback, np.add, partial(_probes, "add"))),
        Definition("int.sub", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.subtract), row_local=True,
                   propose=partial(inverse_matches, name="int.sub", kind=INTEGER, operation=np.subtract,
                                   inverse=partial(_probes, "sub")),
                   pullback=lambda req, operand, known: _inverse_pullback(np.subtract,
                       partial(_probes, "sub") if operand == 1 else lambda t, a: (np.add(t, a, dtype=np.int32),),
                       req, operand, known)),
        Definition("int.absdiff", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, _absolute), row_local=True,
                   propose=partial(inverse_matches, name="int.absdiff", kind=INTEGER, operation=_absolute,
                                   inverse=partial(_probes, "abs"))),
        Definition("int.minimum", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.minimum), row_local=True, propose=minimum_matches),
        Definition("int.lt", (Argument(INTEGER), Argument(INTEGER)), BOOLEAN,
                   execute=partial(_binary, np.less), row_local=True),
        Definition("int.select", (Argument(BOOLEAN), Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=_select, row_local=True, pullback=_select_pullback),
    ),
)
