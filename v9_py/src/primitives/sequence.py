"""Fixed-width int32 sequences; width and literal domains stay outside RCA."""

from functools import cache, partial
from operator import index

import numpy as np

from ..plugins import Argument, Definition, PrimitivePlugin, TypeDefinition
from ..representation import Application, Behavior, Discovery, Hypothesis, Input, Slot, Value
from .integer import INTEGER, integer_type, prepare_scalar_pairs, valid_integer, _probes
from .matching import additive_on_evidence, inverse_matches

# Saved protocol proposal domains. Legality accepts all in-bounds windows and
# all int32 shifts; these finite enumerations do not change operation semantics.
WINDOW_COUNTS = tuple(range(2, 7))
SHIFT_OFFSETS = tuple(range(-5, 6))


def sequence(width):
    if isinstance(width, (bool, np.bool_)):
        raise ValueError("Sequence width must be a positive integer")
    width = index(width)
    if width <= 0:
        raise ValueError("Sequence width must be a positive integer")
    return _sequence(width)


@cache
def _sequence(width):
    """Reuse immutable declarations across tasks and inherited-language assembly."""
    kind = ("sequence", INTEGER, width)
    prefix = f"seq{width}"

    def row_count(values):
        if (not isinstance(values, np.ndarray) or values.ndim != 2
                or values.shape[1] != width or values.dtype != np.int32):
            raise ValueError(f"Expected an int32 array shaped (N, {width})")
        return len(values)

    def valid_value(value):
        return isinstance(value, tuple) and len(value) == width and all(map(valid_integer, value))

    def broadcast(value, size):
        return np.broadcast_to(np.asarray(value, dtype=np.int32), (size, width))

    def values(invocation, position):
        argument = invocation.argument(position)
        return broadcast(argument.value, invocation.size) if isinstance(argument, Value) else argument.values

    def read(invocation):
        return values(invocation, 0)[:, int(invocation.argument(1).value)]

    def window(invocation):
        start, count = (int(invocation.argument(i).value) for i in (1, 2))
        return values(invocation, 0)[:, start:start + count].sum(axis=1, dtype=np.int32)

    def shift(invocation):
        source = values(invocation, 0)
        offset = int(invocation.argument(1).value)
        if offset == 0:
            return source
        output = np.zeros_like(source)
        if 0 < offset < width:
            output[:, offset:] = source[:, :-offset]
        elif -width < offset < 0:
            output[:, :offset] = source[:, -offset:]
        return output

    def read_admissible(arguments):
        position = arguments[1]
        return isinstance(position, Slot) or 0 <= position.value < width

    def window_admissible(arguments):
        start, count = arguments[1:]
        return ((isinstance(start, Slot) or 0 <= start.value < width)
                and (isinstance(count, Slot) or 1 <= count.value <= width)
                and (isinstance(start, Slot) or isinstance(count, Slot)
                     or start.value + count.value <= width))

    def positions(position, known, type_ref):
        if position == 1:
            yield from (Value(INTEGER, i) for i in range(width))

    def windows(position, known, type_ref):
        if position == 1:
            counts = (known[2].value,) if 2 in known else WINDOW_COUNTS
            for start in range(width):
                if any(1 <= count <= width - start for count in counts):
                    yield Value(INTEGER, start)
        elif position == 2:
            start = known[1].value if 1 in known else 0
            yield from (Value(INTEGER, count) for count in WINDOW_COUNTS if count <= width - start)

    def shifts(position, known, type_ref):
        if position == 1:
            yield from (Value(INTEGER, offset) for offset in SHIFT_OFFSETS)

    def prepare(request):
        if request.computation.input_type != kind:
            return
        source = Input(kind)
        terms = tuple(Application(f"{prefix}.read", (source, Value(INTEGER, position)), INTEGER)
                      for position in range(width))
        inputs = request.observations.inputs
        for start in range(0, width, request.work_limit):
            if not request.available():
                return
            stop = min(start + request.work_limit, width)
            yield Discovery(work=stop - start, evidence=tuple(
                Behavior(terms[i], request.requirement.scope, inputs[:, i]) for i in range(start, stop)))
        yield from prepare_scalar_pairs(request, terms, inputs)

    return PrimitivePlugin(
        prefix, types=(TypeDefinition(kind, valid_value, tuple, row_count,
            select_rows=lambda batch, rows: batch[np.asarray(rows, dtype=int)], broadcast=broadcast,
            behavior_equal=np.array_equal, concatenate=np.concatenate, behavior_key=lambda batch: (batch.shape, batch.tobytes())),
            integer_type),
        definitions=(
            Definition(f"{prefix}.read", (Argument(kind), Argument(INTEGER, "parameter")), INTEGER,
                       execute=read, row_local=True, admissible=read_admissible, enumerate_arguments=positions, prepare=prepare),
            Definition(f"{prefix}.sum_window", (Argument(kind), Argument(INTEGER, "parameter"),
                       Argument(INTEGER, "parameter")), INTEGER, execute=window, row_local=True,
                       admissible=window_admissible, enumerate_arguments=windows),
            Definition(f"{prefix}.shift", (Argument(kind), Argument(INTEGER, "parameter")), kind,
                       execute=shift, row_local=True, enumerate_arguments=shifts),
            Definition(f"{prefix}.sub", (Argument(kind), Argument(kind)), kind,
                       execute=lambda call: np.subtract(values(call, 0), values(call, 1)), row_local=True,
                       propose=partial(inverse_matches, name=f"{prefix}.sub", kind=kind,
                                       operation=np.subtract, inverse=partial(_probes, "sub")),
                       on_evidence=partial(additive_on_evidence, name=f"{prefix}.sub", kind=kind,
                                           operation=np.subtract, inverse=partial(_probes, "sub"))),
            Definition(f"{prefix}.add", (Argument(kind), Argument(kind)), kind,
                       execute=lambda call: np.add(values(call, 0), values(call, 1)), row_local=True,
                       propose=partial(inverse_matches, name=f"{prefix}.add", kind=kind,
                                       operation=np.add, inverse=partial(_probes, "add")),
                       on_evidence=partial(additive_on_evidence, name=f"{prefix}.add", kind=kind,
                                           operation=np.add, inverse=partial(_probes, "add"))),
        ),
    )
