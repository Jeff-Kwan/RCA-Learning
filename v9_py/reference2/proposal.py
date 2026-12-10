"""Bound computational proposals and their shared method classifications."""

from dataclasses import dataclass

from .representation import Expr, subterms


_FAMILIES = {
    "arithmetic": ("affine", "affine_extend", "affine_joint", "affine_product"),
    "logical": ("predicate",),
    "conditional": ("affine_gate", "affine_branches", "conditional", "specialize", "split"),
    "associative": ("extend", "refit", "table", "key"),
    "replace": ("substitute", "constant"),
    "consolidation": ("consolidate",),
}

METHOD_FAMILY = {method: family for family, methods in _FAMILIES.items() for method in methods}
COMPOSE = {*_FAMILIES["conditional"], "extend", "affine_extend", "affine_product"}
FITTED_PARAMETERS = METHOD_FAMILY.keys() - {"substitute", "consolidate"}
AFFINE_REFINEMENT = {"affine": False, "affine_extend": True}
ROUTED_SPECIALIZATION = frozenset(_FAMILIES["conditional"])
COORDINATED_BRANCHES = {"affine_branches"}
_FITTED_ADDENDS = {"extend", "conditional", "affine_extend", "affine_product"}


@dataclass(frozen=True, slots=True)
class Move:
    method: str
    source: Expr | tuple | None = None
    bins: int = 8
    guard: Expr | None = None
    invert: bool = False
    origin: str | None = None
    reconstruction: str | None = None
    expression: Expr | None = None

    @classmethod
    def reconstruct(cls, method, source=None, *, guard=None, expression=None):
        return cls("consolidate", source, guard=guard, reconstruction=method, expression=expression)

    @property
    def transformation(self):
        return "compose" if self.method in COMPOSE else "replace"


def family(move):
    return METHOD_FAMILY[move.method]


def move_operands(move):
    """Return the ordered source slots and guard of a bound move."""
    sources = move.source if isinstance(move.source, tuple) else (move.source,)
    return (*sources, move.guard)


def mathematical_arguments(move, result):
    """Count fitted values in fresh output, excluding fixed reused operands."""
    if move.method not in FITTED_PARAMETERS:
        return 0
    if move.method in _FITTED_ADDENDS:
        result = result.args[1]
    fixed = {node for source in move_operands(move) if isinstance(source, Expr)
             for node in subterms(source)}
    count = 0
    for node in subterms(result):
        if node in fixed:
            continue
        if node.op == "affine":
            count += 2
        elif node.op in ("scalar", "flag", "threshold"):
            count += 1
        elif node.op == "scores":
            count += node.width
        elif node.op == "key":
            count += len(node.args[1])
        elif node.op == "lookup":
            count += len(node.args[1]) * node.width
    return count
