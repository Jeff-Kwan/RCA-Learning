"""RCA-owned language: primitive and acquired definitions, accessed uniformly."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import chain

from .plugins import Definition, PrimitivePlugin, TypeDefinition
from .representation import Input, TypeRef, Witness


@dataclass(slots=True)
class KnowledgeUse:
    activations: int = 0
    cpu_seconds: float = 0.
    contributions: dict[tuple[str, int], None] = field(default_factory=dict)
    improvements: int = 0
    expenditure: int = 0
    retrieval_cpu_seconds: float = 0.
    last_trial: int = 0

    def credit(self, task, revision):
        if (task, revision) in self.contributions:
            return
        self.improvements += 1
        self.contributions[task, revision] = None
        if len(self.contributions) > 16:
            del self.contributions[next(iter(self.contributions))]

    def fork(self):
        return replace(self, contributions=self.contributions.copy())


@dataclass(slots=True)
class ConcreteKnowledge:
    witness: Witness
    use: KnowledgeUse = field(default_factory=KnowledgeUse)


@dataclass(slots=True)
class Language:
    primitives: tuple[Definition, ...]
    types: tuple[TypeDefinition, ...] = ()
    acquired: list[Definition] = field(default_factory=list)
    revision: int = 0  # Catalog availability; semantic IDs are never rebound.
    retained: set[str] | None = None
    usage: dict[str, KnowledgeUse] = field(default_factory=dict)
    witnesses: dict = field(default_factory=dict)
    concrete: dict = field(default_factory=dict)
    support: dict = field(default_factory=dict)
    witness_revision: int = 0
    abstraction_coverage: dict[TypeRef, int] = field(default_factory=dict)
    task_index: int = 1
    _definitions: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _types: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _type_source: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _schemas: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def assemble(cls, plugins: Iterable[PrimitivePlugin], *,
                 inherited: "Language | None" = None) -> "Language":
        """Combine compatible declarations with optional inherited knowledge.

        Reject conflicting semantic IDs and copy the catalog and availability.
        Immutable declarations may be shared; run-local retention is independent.
        """
        types = {} if inherited is None else {kind.identity: kind for kind in inherited.types}
        definitions = {} if inherited is None else {item.name: item for item in inherited.primitives}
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
        result = cls(tuple(definitions.values()), tuple(types.values()))
        if inherited is not None:
            result._schemas = inherited._schemas.copy()
            for definition in inherited.acquired:
                result.retain(definition)
            result.set_retained(item.name for item in inherited.definitions()
                                if item in inherited.acquired)
            result.witnesses = inherited.witnesses.copy()
            result.witness_revision = inherited.witness_revision
            result.concrete = {key: ConcreteKnowledge(item.witness, item.use.fork())
                               for key, item in inherited.concrete.items()}
            result.support = inherited.support.copy()
            result.abstraction_coverage = inherited.abstraction_coverage.copy()
            result.usage = {name: use.fork() for name, use in inherited.usage.items()}
            result.task_index = inherited.task_index + 1
        return result

    def remember_witness(self, key, witness, capacity):
        if key not in self.witnesses and capacity:
            self.witnesses[key] = witness
            if len(self.witnesses) > capacity:
                del self.witnesses[next(iter(self.witnesses))]
            self.witness_revision += 1

    def remember_concrete(self, key, witness, capacity):
        if key not in self.concrete and capacity:
            self.concrete[key] = ConcreteKnowledge(witness)
            if len(self.concrete) > capacity:
                least = min(self.concrete, key=lambda entry: self.concrete[entry].use.improvements)
                del self.concrete[least]

    def record_support(self, key, witnesses, capacity):
        self.support.pop(key, None)
        if capacity:
            self.support[key] = witnesses
            if len(self.support) > capacity:
                del self.support[next(iter(self.support))]

    def definition(self, identity: str) -> Definition:
        """Resolve a stable definition ID, regardless of its origin.

        Definitions referenced by valid programs/schemas must remain resolvable,
        even if excluded from future construction.
        """
        if identity in self._definitions:
            return self._definitions[identity]
        for definition in chain(self.primitives, self.acquired):
            if definition.name == identity:
                self._definitions[identity] = definition
                return definition
        raise KeyError(identity)

    def type_definition(self, identity: TypeRef) -> TypeDefinition:
        if self._type_source is not self.types:
            self._types = {kind.identity: kind for kind in self.types}
            self._type_source = self.types
        return self._types[identity]

    def definitions(self, output: TypeRef | None = None) -> Iterable[Definition]:
        """Expose the available language for typed hypothesis construction."""
        acquired = (item for item in self.acquired if self.retained is None or item.name in self.retained)
        return (definition for definition in chain(self.primitives, acquired)
                if output is None or definition.output == output)

    def retain(self, definition: Definition) -> None:
        """Store an admitted abstraction; admission policy belongs to RCA."""
        try:
            existing = self.definition(definition.name)
        except KeyError:
            existing = None
        if existing is not None:
            if existing != definition:
                raise ValueError("Cannot rebind a semantic definition ID")
            return
        self.validate_schema(definition)
        self.acquired.append(definition)
        if self.retained is not None:
            self.retained.add(definition.name)
        self.revision += 1

    def validate_schema(self, definition):
        from .computation import Computation
        if id(definition) in self._schemas:
            return
        if definition.schema is None or definition.execute is not None:
            raise ValueError("Acquired definitions execute their declared schema")
        computation = Computation(self, definition.output)
        if computation.validate(definition.schema, allow_slots=True) != definition.output:
            raise ValueError("Schema result type differs from its signature")
        if any(isinstance(term, Input) for _, term in computation.occurrences(definition.schema)):
            raise ValueError("Schemas must use formal operands, not task inputs")
        slots = {slot.index: slot for slot in computation.unresolved(definition.schema)}
        derived = {relation.slot.index: relation.slot for relation in definition.relations}
        if (len(derived) != len(definition.relations)
                or any(index < len(definition.inputs) for index in derived)):
            raise ValueError("Derived parameters must have separate unique indices")
        known = {i for i, arg in enumerate(definition.inputs) if arg.role == "parameter"}
        for relation in definition.relations:
            try:
                hash(relation.identity)
            except TypeError as error:
                raise ValueError("Parameter relation requires a stable semantic identity") from error
            if (relation.slot.role != "parameter" or set(relation.sources) - known
                    or relation.slot.index not in slots
                    or slots[relation.slot.index].role != "parameter"
                    or slots[relation.slot.index].type != relation.slot.type):
                raise ValueError("Parameter relation has invalid dependencies")
            known.add(relation.slot.index)
        if set(slots) != set(range(len(definition.inputs))) | set(derived):
            raise ValueError("Schema must bind every declared formal exactly by index")
        for index, formal in enumerate(definition.inputs):
            if (formal.type, formal.role) != (slots[index].type, slots[index].role):
                raise ValueError("Schema slot differs from its signature")
        self._schemas[id(definition)] = definition

    def set_retained(self, identities: Iterable[str]) -> None:
        """Apply RCA's retention decision to construction availability.

        Preserve the meaning of existing dependent computations. No archive,
        eviction algorithm, capacity or admission policy is specified.
        """
        identities = set(identities)
        if identities - {item.name for item in self.acquired}:
            raise ValueError("Retention names an unknown acquired definition")
        current = {item.name for item in self.acquired} if self.retained is None else self.retained
        if identities != current:
            self.revision += 1
        self.retained = identities
