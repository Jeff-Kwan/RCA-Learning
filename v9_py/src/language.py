"""RCA-owned language: primitive and acquired definitions, accessed uniformly."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import chain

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
        if inherited is not None:
            raise NotImplementedError("Inheriting a language is not part of the first construction pass")
        types: dict[TypeRef, TypeDefinition] = {}
        definitions: dict[str, Definition] = {}
        for plugin in plugins:
            for kind in plugin.types:
                if types.setdefault(kind.identity, kind) != kind:
                    raise ValueError(f"Conflicting type: {kind.identity}")
            for definition in plugin.definitions:
                if definitions.setdefault(definition.name, definition) != definition:
                    raise ValueError(f"Conflicting definition: {definition.name}")
        for definition in definitions.values():
            for identity in (*(argument.type for argument in definition.inputs), definition.output):
                if identity not in types:
                    raise ValueError(f"Undeclared type {identity!r} in {definition.name}")
        return cls(tuple(definitions.values()), tuple(types.values()))

    def definition(self, identity: str) -> Definition:
        """Resolve a stable definition ID, regardless of its origin.

        Definitions referenced by valid programs/schemas must remain resolvable,
        even if excluded from future construction.
        """
        for definition in chain(self.primitives, self.acquired):
            if definition.name == identity:
                return definition
        raise KeyError(identity)

    def type_definition(self, identity: TypeRef) -> TypeDefinition:
        for kind in self.types:
            if kind.identity == identity:
                return kind
        raise KeyError(identity)

    def definitions(self, output: TypeRef | None = None) -> Iterable[Definition]:
        """Expose the available language for typed hypothesis construction."""
        return (definition for definition in chain(self.primitives, self.acquired)
                if output is None or definition.output == output)

    def retain(self, definition: Definition) -> None:
        """Store an admitted abstraction; admission policy belongs to RCA."""
        raise NotImplementedError

    def set_retained(self, identities: Iterable[str]) -> None:
        """Apply RCA's retention decision to construction availability.

        Preserve the meaning of existing dependent computations. No archive,
        eviction algorithm, capacity or admission policy is specified.
        """
        raise NotImplementedError
