"""Boolean value semantics and the Reference2 negation and conjunction primitives."""

import numpy as np

from ..plugins import Argument, Definition, Invocation, PrimitivePlugin, TypeDefinition
from ..representation import Value

BOOLEAN = "bool"


def row_count(values: object) -> int:
    if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype != np.bool_:
        raise ValueError("Expected a one-dimensional Boolean array")
    return values.size


def _broadcast(value: object, size: int) -> np.ndarray:
    return np.full(size, value, dtype=np.bool_)


def _argument(invocation: Invocation, index: int) -> np.ndarray:
    argument = invocation.argument(index)
    if isinstance(argument, Value):
        return _broadcast(argument.value, invocation.size)
    return argument.values


def _not(invocation: Invocation) -> np.ndarray:
    return np.logical_not(_argument(invocation, 0))


def _both(invocation: Invocation) -> np.ndarray:
    return np.logical_and(_argument(invocation, 0), _argument(invocation, 1))


boolean = PrimitivePlugin(
    "boolean",
    types=(TypeDefinition(BOOLEAN, lambda value: isinstance(value, (bool, np.bool_)),
                          bool, row_count, broadcast=_broadcast),),
    definitions=(
        Definition("not", (Argument(BOOLEAN),), BOOLEAN, execute=_not),
        Definition("both", (Argument(BOOLEAN), Argument(BOOLEAN)), BOOLEAN, execute=_both),
    ),
)
