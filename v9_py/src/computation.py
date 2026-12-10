"""Common structural and execution operations coordinated by RCA.

These are contracts, not algorithms. Concrete value semantics, operations,
argument constraints and specialized mathematics come from the language.
"""

from collections.abc import Hashable, Mapping

from .language import Language
from .representation import (
    Application, Behavior, ObservationScope, Observations, Path, Requirement,
    Pullback, Slot, Term, TypeRef, Value,
)


class Computation:
    """The single structural/evaluation boundary used by the learning engine."""

    def __init__(self, language: Language):
        self.language = language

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
        raise NotImplementedError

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
        raise NotImplementedError

    def substitute(self, root: Term, path: Path, replacement: Term) -> Term:
        """Perform the shared structural operation underlying Replace and Compose."""
        raise NotImplementedError

    def evaluate(self, term: Term, observations: Observations,
                 scope: ObservationScope | None = None) -> Behavior:
        """Coordinate input selection, literal handling, schema binding and execution.

        Resolve definition IDs through L. Supply on-demand argument access to
        primitive execution callbacks; respect the scope of every observation.
        """
        raise NotImplementedError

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
