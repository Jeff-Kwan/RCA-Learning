"""Finite real scalars, row-aligned real observations, and multiplication."""

import numpy as np

from ..plugins import Argument, Definition, Invocation, PrimitivePlugin, TypeDefinition
from ..representation import Value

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


real = PrimitivePlugin(
    "real",
    types=(TypeDefinition(REAL, _finite_float, float, row_count, broadcast=_broadcast),),
    definitions=(Definition("mul", (Argument(REAL), Argument(REAL)), REAL, execute=_multiply),),
)
