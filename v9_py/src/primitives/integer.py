"""Signed int32 scalars and their arithmetic, comparison and selection operations."""

from functools import partial

import numpy as np

from ..plugins import Argument, Definition, PrimitivePlugin, TypeDefinition
from ..representation import Pullback, Value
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
    broadcast=_broadcast, behavior_equal=np.array_equal,
    behavior_key=lambda values: (len(values), values.tobytes()),
)


def _argument(invocation, index):
    argument = invocation.argument(index)
    return _broadcast(argument.value, invocation.size) if isinstance(argument, Value) else argument.values


def _binary(operation, invocation):
    return operation(_argument(invocation, 0), _argument(invocation, 1))


def _select(invocation):
    gate = invocation.argument(0)
    mask = gate.value if isinstance(gate, Value) else gate.values
    return np.where(mask, _argument(invocation, 1), _argument(invocation, 2))


def _select_pullback(requirement, operand, known):
    if operand != 0:
        return None
    return Pullback(BooleanLossRequirement(requirement.scope,
        requirement.loss(known[2].values), requirement.loss(known[1].values)), "loss")


integer = PrimitivePlugin(
    "integer", types=(integer_type, *boolean.types),
    definitions=(
        Definition("int.add", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.add)),
        Definition("int.sub", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.subtract)),
        Definition("int.minimum", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.minimum)),
        Definition("int.lt", (Argument(INTEGER), Argument(INTEGER)), BOOLEAN,
                   execute=partial(_binary, np.less)),
        Definition("int.select", (Argument(BOOLEAN), Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=_select, pullback=_select_pullback),
    ),
)
