"""Common structural and execution operations coordinated by RCA."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

from .language import Language
from .representation import (
    Application, Behavior, Input, ObservationScope, Observations, Path, Requirement,
    Pullback, Slot, Term, TypeRef, Value,
)


class Computation:
    """The single structural/evaluation boundary used by the learning engine."""

    def __init__(self, language: Language, input_type: TypeRef):
        self.language = language
        self.input_type = input_type

    def structural_key(self, term: Term) -> Hashable:
        """Identity from term shape, definition IDs, types, slots and literal keys.

        Preserve argument order and repeated-slot identity; no implicit algebraic
        canonicalization or observational equivalence.
        """
        raise NotImplementedError

    def structural_equal(self, left: Term, right: Term) -> bool:
        """Compare structural identity, not merely agreement on observations."""
        raise NotImplementedError

    def validate(self, term: Term, *, allow_slots: bool = False) -> TypeRef:
        """Check signatures, bindings and domain constraints; return the result type."""
        kind = self.language.type_definition(term.type)
        if isinstance(term, Input) and term.type != self.input_type:
            raise ValueError("Input type differs from the task")
        if isinstance(term, Value) and not kind.validate_value(term.value):
            raise ValueError(f"Invalid literal for {term.type!r}")
        if isinstance(term, Slot) and not allow_slots:
            raise ValueError("Program contains an unresolved slot")
        if isinstance(term, Application):
            definition = self.language.definition(term.definition)
            if term.type != definition.output or len(term.arguments) != len(definition.inputs):
                raise ValueError(f"Invalid signature for {term.definition}")
            for argument, formal in zip(term.arguments, definition.inputs, strict=True):
                if self.validate(argument, allow_slots=allow_slots) != formal.type:
                    raise ValueError(f"Invalid argument type for {term.definition}")
                if isinstance(argument, Slot):
                    if argument.role != formal.role:
                        raise ValueError(f"Invalid slot role for {term.definition}")
                elif formal.role == "parameter" and not isinstance(argument, Value):
                    raise ValueError(f"Expected a bound parameter value for {term.definition}")
            if definition.admissible is not None and not definition.admissible(term.arguments):
                raise ValueError(f"Inadmissible arguments for {term.definition}")
        return term.type

    def unresolved(self, term: Term) -> tuple[Slot, ...]:
        """List distinct unresolved arguments in their local binding scope."""
        raise NotImplementedError

    def bind(self, term: Term, bindings: Mapping[int, Term]) -> Term:
        """Substitute typed slots consistently, allowing partial binding.

        Repeated slots share a binding; nested schemas retain their own scope.
        """
        raise NotImplementedError

    def instantiate(self, application: Application) -> Term:
        """Bind an acquired schema's formal arguments, preserving its meaning.

        Formal slots must not capture unresolved caller slots. Repeated formal
        arguments share a binding, including when deriving joint requirements.
        """
        raise NotImplementedError

    def child_at(self, term: Term, path: Path) -> Term:
        """Address a structural occurrence, independent of its data type."""
        for index in path:
            term = self._argument(term, index)
        return term

    @staticmethod
    def _argument(term: Term, index: int) -> Term:
        if not isinstance(term, Application) or not 0 <= index < len(term.arguments):
            raise ValueError("Invalid program path")
        return term.arguments[index]

    def substitute(self, root: Term, path: Path, replacement: Term) -> Term:
        """Perform the shared structural operation underlying Replace and Compose."""
        if not path:
            if root.type != replacement.type:
                raise ValueError("Replacement must preserve the result type")
            return replacement
        index, *tail = path
        child = self.substitute(self._argument(root, index), tuple(tail), replacement)
        arguments = root.arguments[:index] + (child,) + root.arguments[index + 1:]
        return Application(root.definition, arguments, root.type)

    def evaluate(self, term: Term, observations: Observations,
                 scope: ObservationScope | None = None) -> Behavior:
        """Coordinate input selection, literal handling, schema binding and execution.

        Resolve definition IDs through L. Supply on-demand argument access to
        primitive execution callbacks; respect the scope of every observation.
        """
        self.validate(term)
        if scope is None:
            scope = observations.scope
        if scope != observations.scope:
            raise NotImplementedError("This pass evaluates the supplied observation scope")
        size = self.language.type_definition(self.input_type).row_count(observations.inputs)
        return self._evaluate(term, observations, size)

    def _evaluate(self, term: Term, observations: Observations, size: int) -> Behavior:
        kind = self.language.type_definition(term.type)
        if isinstance(term, Input):
            values = observations.inputs
        elif isinstance(term, Value):
            if kind.broadcast is None:
                raise ValueError(f"No literal broadcast for {term.type!r}")
            values = kind.broadcast(term.value, size)
        elif isinstance(term, Application):
            execute = self.language.definition(term.definition).execute
            if execute is None:
                raise NotImplementedError("This pass executes primitive applications")
            values = execute(_Invocation(term, observations, self, size))
        else:
            raise ValueError("Cannot evaluate an unresolved slot")
        if kind.row_count(values) != size:
            raise ValueError("Output rows do not align with the observation scope")
        return Behavior(term, observations.scope, values)

    def behavior_equal(self, left: Behavior, right: Behavior) -> bool:
        """Check aligned scope and type, then invoke domain observation equality."""
        raise NotImplementedError

    def behavior_key(self, behavior: Behavior) -> Hashable | None:
        """Return an optional scoped semantic index key, not structural identity."""
        raise NotImplementedError

    def pullback(self, application: Application, requirement: Requirement,
                 operand: int, known: Mapping[int, Behavior | Value]) -> Pullback | None:
        """Expose applicable mathematical properties with their guarantees.

        Acquired definitions may inherit properties by schema composition.
        Do not assume independent occurrences for repeated formal arguments.
        This does not prescribe a rule selection algorithm.
        """
        raise NotImplementedError

    def derive_requirement(self, root: Term, path: Path, requirement: Requirement,
                           observations: Observations) -> Requirement:
        """Represent the contextual requirement on a structural occurrence.

        Use applicable mathematical properties or deferred context evaluation.
        Preserve observation alignment and inactive-route semantics. The exact
        contextual loss is the reference; shortcuts must state their guarantees.
        No propagation, evaluation or solver algorithm is implemented here.
        """
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class _Invocation:
    application: Application
    observations: Observations
    computation: Computation
    size: int

    @property
    def scope(self) -> ObservationScope:
        return self.observations.scope

    def argument(self, index: int, scope: ObservationScope | None = None) -> Behavior | Value:
        if scope is not None and scope != self.scope:
            raise NotImplementedError("This pass evaluates the supplied observation scope")
        term = self.application.arguments[index]
        if isinstance(term, Value):
            return term
        return self.computation._evaluate(term, self.observations, self.size)

    def subset(self, positions: Sequence[int]) -> ObservationScope:
        raise NotImplementedError("Conditional row selection is outside this pass")
