"""Products of declared value types, represented as tuples of aligned batches."""

from functools import cache

from ..plugins import Argument, Definition, PrimitivePlugin, TypeDefinition
from ..representation import Pullback, Value


@cache
def product(*components: TypeDefinition):
    if not components:
        raise ValueError("A product needs at least one component")
    identity = ("product", tuple(kind.identity for kind in components))

    def fields(values):
        if not isinstance(values, tuple) or len(values) != len(components):
            raise ValueError("Product fields must match its declared components")
        return zip(components, values, strict=True)

    def row_count(values):
        counts = [kind.row_count(value) for kind, value in fields(values)]
        if any(count != counts[0] for count in counts):
            raise ValueError("Product component rows must align")
        return counts[0]

    def valid_value(value):
        return (isinstance(value, tuple) and len(value) == len(components)
                and all(kind.validate_value(part) for kind, part in fields(value)))

    def broadcast(value, size):
        return tuple(kind.broadcast(part, size) for kind, part in fields(value))

    def select_rows(values, rows):
        return tuple(kind.select_rows(value, rows) for kind, value in fields(values))

    def behavior_equal(left, right):
        if row_count(left) != row_count(right):
            return False
        return all(kind.behavior_equal(a, b) for kind, a, b in zip(components, left, right, strict=True))

    def execute(invocation):
        arguments = tuple(invocation.argument(i) for i in range(len(components)))
        return tuple(kind.broadcast(arg.value, invocation.size) if isinstance(arg, Value) else arg.values
                     for kind, arg in zip(components, arguments, strict=True))

    def pullback(requirement, operand, known):
        component = getattr(requirement, "component", None)
        local = None if component is None else component(operand, components[operand])
        # The other component losses contribute a fixed term.
        return None if local is None else Pullback(local, "minimizer")

    kind = TypeDefinition(identity, valid_value,
        lambda value: tuple(kind.value_key(part) for kind, part in fields(value)), row_count,
        select_rows=select_rows if all(kind.select_rows for kind in components) else None,
        broadcast=broadcast if all(kind.broadcast for kind in components) else None,
        behavior_equal=behavior_equal if all(kind.behavior_equal for kind in components) else None,
        concatenate=(lambda batches: tuple(kind.concatenate([batch[i] for batch in batches])
                      for i, kind in enumerate(components))) if all(kind.concatenate for kind in components) else None,
        behavior_key=(lambda values: tuple(kind.behavior_key(part) for kind, part in fields(values)))
                     if all(kind.behavior_key for kind in components) else None)
    name = f"pack:{identity[1]!r}"
    return PrimitivePlugin(name, types=(kind, *components), definitions=(
        Definition(name, tuple(Argument(component.identity) for component in components), identity,
                   execute=execute, row_local=True, pullback=pullback),
    ))


def independent_constraints(scope, components):
    """Explicit opt-in: these component equalities may be protected independently."""
    from ..representation import AcceptanceConstraint
    return tuple(AcceptanceConstraint(("component", index), scope,
        lambda outputs, targets, index=index, kind=kind: kind.behavior_equal(outputs[index], targets[index]),
        mandatory=False) for index, kind in enumerate(components))
