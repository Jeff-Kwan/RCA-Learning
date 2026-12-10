"""Boolean value semantics and the Reference2 negation and conjunction primitives."""

from dataclasses import dataclass

import numpy as np

from ..plugins import Argument, Definition, Invocation, PrimitivePlugin, TypeDefinition
from ..representation import Application, Behavior, Discovery, Hypothesis, ObservationScope, Value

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


def _xor(invocation: Invocation) -> np.ndarray:
    return np.logical_xor(_argument(invocation, 0), _argument(invocation, 1))


@dataclass(frozen=True, slots=True)
class BooleanLossRequirement:
    scope: ObservationScope
    false_loss: np.ndarray
    true_loss: np.ndarray
    output_type: str = BOOLEAN

    def loss(self, outputs):
        if row_count(outputs) != len(self.false_loss):
            raise ValueError("Boolean losses and outputs must align")
        return np.where(outputs, self.true_loss, self.false_loss)


def complementary_matches(request):
    """Exact complementary matching against the local Boolean loss minimizer."""
    size = request.size
    false_loss = np.asarray(request.requirement.loss(_broadcast(False, size)), dtype=float)
    true_loss = np.asarray(request.requirement.loss(_broadcast(True, size)), dtype=float)
    preference = true_loss < false_loss
    active = true_loss != false_loss
    index = {}
    for record in request.evidence:
        for behavior in record.evidence:
            if isinstance(behavior, Behavior) and behavior.structure.type == BOOLEAN:
                key = np.packbits(behavior.values[active]).tobytes()
                index.setdefault(key, behavior.structure)
    partner = index.get(np.packbits(~preference[active]).tobytes())
    if partner is not None and request.available():
        yield Discovery(hypotheses=(Hypothesis(Application("not", (partner,), BOOLEAN),
                                                request.hypothesis.context),))


def xor_matches(request):
    """Find b = target XOR a on constrained rows, then propose ordinary applications."""
    if not request.available():
        return
    false_loss = np.asarray(request.requirement.loss(_broadcast(False, request.size)), dtype=float)
    true_loss = np.asarray(request.requirement.loss(_broadcast(True, request.size)), dtype=float)
    if (false_loss.shape != (request.size,) or true_loss.shape != (request.size,)
            or not np.isfinite(false_loss).all() or not np.isfinite(true_loss).all()):
        raise ValueError("Boolean matching requires finite, row-aligned local losses")
    preference, active = true_loss < false_loss, true_loss != false_loss
    operands, index, seen = [], {}, set()
    for record in request.evidence:
        for behavior in record.evidence:
            if not request.available():
                return
            if (not isinstance(behavior, Behavior) or behavior.structure.type != BOOLEAN
                    or behavior.scope != request.requirement.scope):
                continue
            if row_count(behavior.values) != request.size:
                raise ValueError("Indexed Boolean observations must align")
            key = request.computation.structural_key(behavior.structure)
            if key in seen:
                continue
            seen.add(key)
            operands.append(behavior)
            signature = np.packbits(behavior.values[active]).tobytes()
            index.setdefault(signature, []).append(behavior.structure)
    context = None if request.hypothesis is None else request.hypothesis.context
    for operand in operands:
        if not request.available():
            return
        wanted = np.packbits(np.logical_xor(preference, operand.values)[active]).tobytes()
        for partner in index.get(wanted, ()):
            if not request.available():
                return
            yield Discovery(hypotheses=(Hypothesis(
                Application("xor", (operand.structure, partner), BOOLEAN), context),))


boolean = PrimitivePlugin(
    "boolean",
    types=(TypeDefinition(BOOLEAN, lambda value: isinstance(value, (bool, np.bool_)),
                          bool, row_count, broadcast=_broadcast,
                          select_rows=lambda values, rows: values[np.asarray(rows, dtype=int)],
                          behavior_equal=np.array_equal,
                          behavior_key=lambda values: (len(values), np.packbits(values).tobytes())),),
    definitions=(
        Definition("not", (Argument(BOOLEAN),), BOOLEAN, execute=_not, propose=complementary_matches),
        Definition("both", (Argument(BOOLEAN), Argument(BOOLEAN)), BOOLEAN, execute=_both),
        Definition("xor", (Argument(BOOLEAN), Argument(BOOLEAN)), BOOLEAN,
                   execute=_xor, propose=xor_matches),
    ),
)
