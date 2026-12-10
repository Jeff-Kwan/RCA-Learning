"""RCA-owned language: primitive and acquired definitions, accessed uniformly."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .plugins import Definition, PrimitivePlugin, TypeDefinition
from .representation import TypeRef


@dataclass(slots=True)
class Language:
    primitives: tuple[Definition, ...]
    types: tuple[TypeDefinition, ...] = ()
    acquired: list[Definition] = field(default_factory=list)
    revision: int = 0  # Catalog/availability change identity, not blanket evidence invalidation.

    @classmethod
    def assemble(cls, plugins: Iterable[PrimitivePlugin], *,
                 inherited: "Language | None" = None) -> "Language":
        """Combine compatible declarations with optional inherited knowledge.

        Reject conflicting semantic IDs. No copying, storage, dependency graph,
        or persistence strategy is chosen by this contract.
        """
        raise NotImplementedError

    def definition(self, identity: str) -> Definition:
        """Resolve a stable definition ID, regardless of its origin.

        Definitions referenced by valid programs/schemas must remain resolvable,
        even if excluded from future construction.
        """
        raise NotImplementedError

    def type_definition(self, identity: TypeRef) -> TypeDefinition:
        raise NotImplementedError

    def definitions(self, output: TypeRef | None = None) -> Iterable[Definition]:
        """Expose the available language for typed hypothesis construction."""
        raise NotImplementedError

    def retain(self, definition: Definition) -> None:
        """Store an admitted abstraction; admission policy belongs to RCA."""
        raise NotImplementedError

    def set_retained(self, identities: Iterable[str]) -> None:
        """Apply RCA's retention decision to construction availability.

        Preserve the meaning of existing dependent computations. No archive,
        eviction algorithm, capacity or admission policy is specified.
        """
        raise NotImplementedError
