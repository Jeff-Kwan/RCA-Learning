"""Typed hypothesis binding and mathematical completion accounting."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from . import requirements
from .context import NUMERIC, Move
from .representation import Expr, subterms


METHOD_FAMILY = {
    "affine": "arithmetic", "affine_extend": "arithmetic", "affine_joint": "arithmetic",
    "affine_product": "arithmetic", "predicate": "logical", "affine_gate": "conditional",
    "affine_branches": "conditional",
    "conditional": "conditional", "specialize": "conditional", "split": "conditional",
    "extend": "associative", "refit": "associative", "table": "associative", "key": "associative",
    "substitute": "replace", "constant": "replace", "consolidate": "consolidation",
}
SOURCES = frozenset((*NUMERIC, "bool"))
SCALAR = frozenset(NUMERIC)
FITTED_PARAMETERS = {
    "affine": ("slope", "intercept"),
    "affine_extend": ("slope", "intercept"),
    "affine_joint": ("slopes", "intercept"),
    "affine_product": ("slope", "intercept"),
    "affine_gate": ("cut", "branch_slopes", "branch_intercepts"),
    "affine_branches": ("cut", "branch_slopes", "branch_intercepts"),
    "predicate": ("cut",), "constant": ("value",), "split": ("cut", "branch_values"),
    "specialize": ("cut", "branch_tables"), "conditional": ("cut", "edges", "branch_tables"),
    "key": ("edges",), "refit": ("table",), "table": ("edges", "table"),
    "extend": ("edges", "table"),
}
TYPED_OUTPUTS = {"predicate": "bool", "key": "key"}


@dataclass(frozen=True, slots=True)
class Argument:
    name: str
    kinds: frozenset
    count: int = 1

    def accepts(self, value):
        if self.count == 1:
            return isinstance(value, Expr) and value.kind in self.kinds
        operands = value if isinstance(value, tuple) else ()
        return len(operands) == self.count and all(
            isinstance(operand, Expr) and operand.kind in self.kinds for operand in operands
        )


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """One executable form with typed structural slots and a local fitting rule."""

    method: str
    output: str
    requirement: object
    arguments: tuple = ()
    bindings: tuple = ()

    @property
    def unresolved(self):
        return tuple(argument for argument, value in zip(self.arguments, self.bindings, strict=True)
                     if value is None)

    @property
    def mathematical(self):
        return FITTED_PARAMETERS.get(self.method, ())

    @classmethod
    def start(cls, method, requirement, *, arity=1):
        old = requirement.site.node
        expected = "real" if method.startswith("affine") else TYPED_OUTPUTS.get(method, old.kind)
        if method not in METHOD_FAMILY or old.kind != expected:
            raise ValueError("Hypothesis form is incompatible with the required output")
        valid_arity = {2} if method in ("affine_product", "affine_joint", "affine_branches") else {1, 2} if method in ("extend", "conditional") else {1}
        if arity not in valid_arity:
            raise ValueError("Incorrect structural arity")
        arguments = []
        if method not in ("constant", "refit"):
            arithmetic = method.startswith("affine")
            domain = SCALAR if arithmetic else SOURCES
            if method == "substitute":
                domain = SCALAR if old.kind == "real" else frozenset((old.kind,))
            arguments.append(Argument("source", domain, arity))
            if method in ("conditional", "affine_gate", "affine_branches"):
                arguments.append(Argument("guard", SOURCES))
        return cls(method, old.kind, requirement, tuple(arguments), (None,) * len(arguments))

    def bind(self, **values):
        names = {arg.name for arg in self.arguments}
        if not values.keys() <= names:
            raise ValueError("Unknown hypothesis argument")
        bound = []
        for arg, prior in zip(self.arguments, self.bindings, strict=True):
            value = values.get(arg.name, prior)
            if value is not None and not arg.accepts(value):
                raise ValueError(f"Invalid typed operand for {arg.name}")
            if prior is not None and value != prior:
                raise ValueError(f"Cannot rebind {arg.name}")
            bound.append(value)
        return replace(self, bindings=tuple(bound))

    def move(self, **settings):
        if self.unresolved:
            raise ValueError("Structural arguments remain unresolved")
        bound = {arg.name: value for arg, value in zip(self.arguments, self.bindings, strict=True)}
        if self.output != self.requirement.site.node.kind:
            raise ValueError("Hypothesis output must match the edited position")
        return Move(self.method, **bound, **settings)

    def complete(self, **settings):
        result = self.requirement.fit(self.move(**settings))
        if result is not None and (result.kind != self.output
                                   or result.width != self.requirement.site.node.width):
            raise ValueError("Mathematical completion produced an incompatible result")
        return result


def family(move):
    return METHOD_FAMILY[move.method]


def mathematical_arguments(move, result):
    """Count fitted values in fresh output; fixed reused operands are excluded."""
    if move.method not in FITTED_PARAMETERS:
        return 0
    if move.method in ("extend", "conditional", "affine_extend", "affine_product"):
        result = result.args[1]
    sources = move.source if isinstance(move.source, tuple) else (move.source,)
    fixed = {node for source in (*sources, move.guard) if isinstance(source, Expr)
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


def informative_pullback(op, requirement, known, counts, *, operand=0, kind=None):
    """Request a pullback only if it can turn a structural choice into a smaller fit."""
    spec = requirements.OPERATORS.get(op)
    if (spec is None or spec.backward is None or (known is None and op != "not")
            or kind in ("int", "seq") and isinstance(requirement, requirements.ScalarRequirement)
            or op == "mul" and not np.any(known)):
        counts["inversion_skipped"] += 1
        return None
    counts["inversion_invoked"] += 1
    result = requirements.pullback(op, requirement, known, operand=operand, kind=kind)
    if result is None or isinstance(result, requirements.DeferredRequirement):
        counts["inversion_unproductive"] += 1
        return None
    counts["inversion_compact"] += 1
    return result


class Construction:
    """Aggregate fitting and verification by typed completion family."""

    def __init__(self):
        self.stats = defaultdict(dict)

    def record(self, context, move, stage, amount=1):
        record = self.stats[(context.task, context.role, family(move))]
        record[stage] = record.get(stage, 0.) + amount
        if stage == "verified_gain" and amount > 0.:
            record["relative_gain"] = record.get("relative_gain", 0.) + amount / (1e-4 + context.baseline)

    def snapshot(self):
        return {"/".join(key): dict(values) for key, values in self.stats.items()}
