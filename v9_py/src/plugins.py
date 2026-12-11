"""Contracts for computational plugins and objectives, with no concrete implementations."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .representation import (
    Application, Assessment, Behavior, Discovery, Hypothesis, Observations,
    ObservationScope, Path, Pullback, Rank, Requirement, Slot, SlotRole, Term, TypeRef, Value,
)


@dataclass(frozen=True, slots=True)
class TypeDefinition:
    """Domain-owned value semantics; the engine never inspects a payload's layout.

    value_key is an immutable identity under the type's literal semantics.
    behavior_key is optional indexing evidence, not a proof of equivalence.
    Row selection operates on the observation axis, independent of value shape.
    storage can report allocation identities and bytes for a custom value layout.
    """
    identity: TypeRef
    validate_value: Callable[[object], bool]
    value_key: Callable[[object], Hashable]
    row_count: Callable[[object], int]
    select_rows: Callable[[object, Sequence[int]], object] | None = None
    broadcast: Callable[[object, int], object] | None = None
    behavior_equal: Callable[[object, object], bool] | None = None
    behavior_key: Callable[[object], Hashable] | None = None
    concatenate: Callable[[Sequence[object]], object] | None = None
    storage: Callable[[object], Iterable[tuple[Hashable, int]]] | None = None


class Invocation(Protocol):
    """Engine-supplied access to a resolved application on an observation scope.

    Arguments may be requested on demand, allowing conditional plugins to
    execute only the selected branches. Plugins define the actual operation.
    """
    application: Application
    scope: ObservationScope
    size: int

    def argument(self, index: int, scope: ObservationScope | None = None) -> Behavior | Value:
        """Return aligned argument behavior or an unbatched bound literal."""
        ...

    def subset(self, positions: Sequence[int]) -> ObservationScope:
        """Describe an ordered subset of the current scope."""
        ...


@dataclass(frozen=True, slots=True)
class Argument:
    type: TypeRef
    role: SlotRole = "operand"


@dataclass(frozen=True, slots=True)
class ParameterRelation:
    """A plugin-owned literal binding rule inside an acquired schema."""
    slot: Slot
    sources: tuple[int, ...]
    derive: Callable[[tuple[Value, ...]], Value]
    identity: Hashable  # Declared binding semantics, including fixed relation constants.


@dataclass(frozen=True, slots=True)
class Definition:
    """A typed primitive or acquired schema with optional mathematical capabilities.

    IDs are stable within a language. Typed variants may have separate IDs.
    A schema uses Term and formal slots; its execution can use generic binding
    and evaluation instead of a bespoke execute callback. Mathematical
    capabilities may be derived from the schema, not only supplied by humans.
    Formal slot roles and domains are part of the definition's contract.
    """
    name: str  # Stable semantic definition ID within L.
    inputs: tuple[Argument, ...]
    output: TypeRef
    execute: Callable[[Invocation], object] | None = None
    schema: Term | None = None
    relations: tuple[ParameterRelation, ...] = ()
    generalize: Callable | None = None
    # Legality is independent of which bindings a generator happens to visit.
    admissible: Callable[[tuple[Term, ...]], bool] | None = None
    enumerate_arguments: Callable[[int, Mapping[int, Term], TypeRef], Iterable[Term]] | None = None
    pullback: Callable[[Requirement, int, Mapping[int, Behavior | Value]], Pullback | None] | None = None
    complete: Callable[[CapabilityRequest], Iterable[Discovery]] | None = None
    propose: Callable[[CapabilityRequest], Iterable[Discovery]] | None = None
    prepare: Callable[[CapabilityRequest], Iterable[Discovery]] | None = None
    join: Callable[[CapabilityRequest], Iterable[Discovery]] | None = None
    # Execution commutes with selecting/reordering observation rows. Schemas derive
    # this property from their constituents; type-level concatenation is insufficient.
    row_local: bool = False
    # A bounded completion pass triggered by evidence for the operand types.
    on_evidence: Callable[[CapabilityRequest], Iterable[Discovery]] | None = None
    # One bounded batch against the current incumbent, with cursor state in the
    # request index. Return None when the current applicability is exhausted.
    propose_batch: Callable[[CapabilityRequest], Discovery | None] | None = None
    # Cheap preflight using the input type, root demand and root-to-site operand path.
    # Only False proves that the batch provider cannot serve this site.
    can_propose_batch: Callable[[TypeRef, Requirement, tuple[tuple[Definition, int], ...]], bool | None] | None = None
    # Offer the objective's priority scope for proposing. Completion can refit on the fitting scope.
    proposal_uses_pilot: bool = False
    reads_evidence: bool = True  # Existing bank consumers keep ordered acquisition.


class ComputationalAccess(Protocol):
    """Shared operations available to capabilities, without P/L/E mutation.

    A contract, not an access-control implementation or a second evaluator.
    """
    def structural_key(self, term: Term) -> Hashable: ...
    def structural_equal(self, left: Term, right: Term) -> bool: ...
    def row_local(self, term: Term) -> bool: ...
    def validate(self, term: Term, *, allow_slots: bool = False) -> TypeRef: ...
    def unresolved(self, term: Term) -> tuple[Slot, ...]: ...
    def bind(self, term: Term, bindings: Mapping[int, Term]) -> Term: ...
    def instantiate(self, application: Application) -> Term: ...
    def child_at(self, term: Term, path: Path) -> Term: ...
    def evaluate(self, term: Term, observations: Observations,
                 scope: ObservationScope | None = None) -> Behavior: ...
    def behavior_equal(self, left: Behavior, right: Behavior) -> bool: ...
    def behavior_key(self, behavior: Behavior) -> Hashable | None: ...
    def derive_requirement(self, root: Term, path: Path, requirement: Requirement,
                           observations: Observations) -> Requirement: ...
    def pullback(self, application: Application, requirement: Requirement,
                 operand: int, known: Mapping[int, Behavior | Value]) -> Pullback | None: ...


@dataclass(frozen=True, slots=True)
class CapabilityRequest:
    """Read-only inputs to one bounded construction or completion capability.

    Specialized heuristics may rank or select arguments here. They return
    discoveries, not committed state, and cooperate with the work allowance.
    Fitting receives applicable fitting-side evidence, not verification targets.
    No capability selection, ordering or service allocation is defined here.
    """
    requirement: Requirement
    observations: Observations
    definitions: tuple[Definition, ...]
    evidence: Sequence[Discovery | Assessment]
    computation: ComputationalAccess
    limit: int  # Remaining candidate/empty-result events in the current service; RCA bounds iteration.
    available: Callable[[], bool]
    size: int
    hypothesis: Hypothesis | None = None
    pullback: Pullback | None = None
    index: Callable[[Hashable, Callable], object] | None = None
    work_limit: int = 1  # RCA allowance for bounded mathematical probes per result.
    latest_evidence: Callable[[], tuple[Discovery, ...]] | None = None  # Published fitting behavior only.
    # Ordered, scoped access by operand type and half-open insertion range.
    bank_operands: Callable[[TypeRef, int, int], Sequence[Behavior]] | None = None
    fitting_evaluator: Callable[[Term], Behavior] | None = None

    def evaluate(self, term: Term) -> Behavior:
        """Evaluate on this request's fitting rows, with execution reuse when available."""
        if self.fitting_evaluator is not None:
            return self.fitting_evaluator(term)
        return self.computation.evaluate(term, self.observations)


@dataclass(frozen=True, slots=True)
class PrimitivePlugin:
    """A composable family of type semantics and computational definitions."""
    name: str
    types: tuple[TypeDefinition, ...] = ()
    definitions: tuple[Definition, ...] = ()


class Objective(Protocol):
    # Optional priority_scope(fit_scope, size) selects aligned rows for
    # ordering candidates. It supplies no verification or commitment evidence.
    def discrepancy(self, behavior: Behavior) -> Requirement | None:
        """Optional reconstruction target in a supported output domain."""
        ...

    def requirement(self, observations: Observations, output_type: TypeRef) -> Requirement:
        """Root computational requirement; RCA coordinates contextual derivation."""
        ...

    def loss(self, outputs: object, targets: object) -> object:
        ...

    def rank(self, loss: object, description_cost: float, execution_cost: float) -> Rank:
        """Comparable objective; scalar or lexicographic, lower is better."""
        ...

    def satisfied(self, rank: Rank) -> bool | None:
        """Optional satisfaction criterion; RCA owns the stopping decision."""
        ...

    def gain(self, before: Rank, after: Rank) -> float | None:
        """Optional policy feedback; no scalarization of exact ranks is prescribed."""
        ...


class CostModel(Protocol):
    """Description B(P) and deployed execution C_D(P), independent of learning work.

    No structural-unit proxy, default runtime charge or measurement backend is
    prescribed by this scaffold.
    """
    def definition_description(self, definition: Definition, computation: ComputationalAccess) -> float:
        """Additional definition charge not already included by description().

        Return zero if description() already charges its body. Legacy models
        without this hook are charged description(definition.schema) once.
        """
        ...

    def description(self, term: Term, computation: ComputationalAccess) -> float: ...
    def execution(self, term: Term, observations: Observations,
                  computation: ComputationalAccess) -> float: ...
