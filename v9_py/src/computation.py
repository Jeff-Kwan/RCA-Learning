"""Common structural and execution operations coordinated by RCA."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from operator import index as integer_index
from dataclasses import dataclass

from .language import Language
from .representation import (
    Application, Behavior, Input, ObservationScope, Observations, Path, Requirement,
    Pullback, Slot, Term, TypeRef, Value, Witness,
)


class InadmissibleArguments(ValueError):
    """A definition rejected an otherwise valid argument binding."""


class Computation:
    """The single structural/evaluation boundary used by the learning engine."""

    def __init__(self, language: Language, input_type: TypeRef):
        self.language = language
        self.input_type = input_type
        # Run-local caches require immutable terms and stable semantic declarations.
        self._keys, self._slots, self._valid, self._contexts = {}, {}, set(), {}
        self._generalizations = {}
        self._row_local = {}
        self._sizes = {}  # Only full immutable sources are retained.

    def structural_key(self, term: Term) -> Hashable:
        """Identity from term shape, definition IDs, types, slots and literal keys.

        Preserve argument order and repeated-slot identity; no implicit algebraic
        canonicalization or observational equivalence.
        """
        if term not in self._keys:
            self._keys[term] = self._structural_key(term)
        return self._keys[term]

    def _structural_key(self, term):
        if isinstance(term, Input):
            return ("input", term.type)
        if isinstance(term, Value):
            return ("value", term.type, self.language.type_definition(term.type).value_key(term.value))
        if isinstance(term, Slot):
            return ("slot", term.index, term.type, term.role)
        return ("apply", term.definition, term.type,
                tuple(self.structural_key(argument) for argument in term.arguments))

    def structural_equal(self, left: Term, right: Term) -> bool:
        """Compare structural identity, not merely agreement on observations."""
        return self.structural_key(left) == self.structural_key(right)

    def definition_key(self, definition):
        """Schema structure, formal roles and the declared mathematics of bindings."""
        return (self.structural_key(definition.schema), definition.inputs,
                tuple((self.structural_key(relation.slot), relation.sources, relation.identity)
                      for relation in definition.relations))

    @staticmethod
    def witness_instance(definition, witness):
        mapping = dict(witness.bindings)
        formals = range(len(definition.inputs))
        if len(mapping) != len(witness.bindings) or set(mapping) != set(formals):
            raise ValueError("Witness bindings must name every formal exactly once")
        return Application(definition.name, tuple(mapping[index] for index in formals), definition.output)

    def row_local(self, term: Term) -> bool:
        """Prove row-wise execution from declarations, including acquired bodies."""
        if term not in self._row_local:
            self._row_local[term] = self._is_row_local(term)
        return self._row_local[term]

    def _is_row_local(self, term):
        if not isinstance(term, Application):
            return True
        definition = self.language.definition(term.definition)
        local = (definition.row_local if definition.execute is not None else
                 definition.schema is not None and self.row_local(definition.schema))
        return local and all(self.row_local(argument) for argument in term.arguments)

    def validate(self, term: Term, *, allow_slots: bool = False) -> TypeRef:
        """Check signatures, bindings and domain constraints; return the result type."""
        identity = term, allow_slots
        if identity not in self._valid:
            slots = self.unresolved(term)  # Check repeated-slot consistency across the entire term.
            self._validate(term, allow_slots=allow_slots)
            self._valid.add(identity)
            if not slots:
                self._valid.add((term, not allow_slots))
        return term.type

    def _validate(self, term: Term, *, allow_slots: bool) -> TypeRef:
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
            if (definition.admissible is not None and not self.unresolved(term)
                    and not definition.admissible(term.arguments)):
                raise InadmissibleArguments(f"Inadmissible arguments for {term.definition}")
        return term.type

    def unresolved(self, term: Term) -> tuple[Slot, ...]:
        """List distinct unresolved arguments in their local binding scope."""
        if term in self._slots:
            return self._slots[term]
        slots = {}
        if isinstance(term, Slot):
            if term.index < 0 or term.role not in ("operand", "parameter"):
                raise ValueError("Invalid slot")
            slots[term.index] = term
        elif isinstance(term, Application):
            for argument in term.arguments:
                for slot in self.unresolved(argument):
                    prior = slots.setdefault(slot.index, slot)
                    if (prior.type, prior.role) != (slot.type, slot.role):
                        raise ValueError("Conflicting repeated slot")
        self._slots[term] = tuple(slots.values())
        return self._slots[term]

    def bind(self, term: Term, bindings: Mapping[int, Term]) -> Term:
        """Substitute typed slots consistently, allowing partial binding.

        Repeated slots share a binding; nested schemas retain their own scope.
        """
        slots = {slot.index: slot for slot in self.unresolved(term)}
        if bindings.keys() - slots.keys():
            raise ValueError("Unknown binding slot")
        for index, value in bindings.items():
            slot = slots[index]
            if self.validate(value, allow_slots=True) != slot.type:
                raise ValueError("Binding has the wrong type")
            if isinstance(value, Slot) and value.role != slot.role:
                raise ValueError("Binding has the wrong slot role")
            if slot.role == "parameter" and not isinstance(value, (Value, Slot)):
                raise ValueError("A parameter binding must be a literal or parameter slot")

        replaced = {}
        def replace(node):
            if node in replaced:
                return replaced[node]
            if isinstance(node, Slot):
                return bindings.get(node.index, node)
            result = node
            if isinstance(node, Application) and any(slot.index in bindings for slot in self.unresolved(node)):
                arguments = tuple(map(replace, node.arguments))
                if any(a is not b for a, b in zip(arguments, node.arguments)):
                    result = Application(node.definition, arguments, node.type)
            replaced[node] = result
            return result

        result = replace(term)  # Simultaneous substitution; never recurse into caller bindings.
        self.validate(result, allow_slots=True)
        return result

    def instantiate(self, application: Application) -> Term:
        """Bind an acquired schema's formal arguments, preserving its meaning.

        Formal slots must not capture unresolved caller slots. Repeated formal
        arguments share a binding, including when deriving joint requirements.
        """
        self.validate(application, allow_slots=True)
        definition = self.language.definition(application.definition)
        if definition.schema is None:
            raise ValueError("Only acquired schemas can be instantiated")
        bindings = dict(enumerate(application.arguments))
        next_index = max((slot.index for slot in self.unresolved(application)), default=-1) + 1
        for relation in definition.relations:
            values = tuple(bindings[index] for index in relation.sources)
            if all(isinstance(value, Value) for value in values):
                bound = relation.derive(values)
                if not isinstance(bound, Value) or bound.type != relation.slot.type:
                    raise ValueError("A parameter relation must return a correctly typed literal")
                self.validate(bound)
            else:
                bound = Slot(next_index, relation.slot.type, "parameter")
                next_index += 1
            bindings[relation.slot.index] = bound
        return self.bind(definition.schema, bindings)

    def recover_bindings(self, template: Term, instance: Term) -> dict[int, Term]:
        """Recover simultaneous formal bindings, checking repeated occurrences."""
        bindings = {}
        def match(pattern, concrete):
            if isinstance(pattern, Slot):
                previous = bindings.setdefault(pattern.index, concrete)
                if not self.structural_equal(previous, concrete):
                    raise ValueError("Repeated formal has inconsistent bindings")
            elif isinstance(pattern, Application) and isinstance(concrete, Application):
                if pattern.definition != concrete.definition or len(pattern.arguments) != len(concrete.arguments):
                    raise ValueError("Instance does not reconstruct its schema")
                for left, right in zip(pattern.arguments, concrete.arguments, strict=True):
                    match(left, right)
            elif not self.structural_equal(pattern, concrete):
                raise ValueError("Instance differs from its fixed structure")
        match(template, instance)
        if not self.structural_equal(self.bind(template, bindings), instance):
            raise ValueError("Bindings do not reconstruct the instance")
        return bindings

    def occurrences(self, term: Term, path: Path = ()):
        """Walk explicit syntax only; nested definitions retain their formal scope."""
        yield path, term
        if isinstance(term, Application):
            for index, argument in enumerate(term.arguments):
                yield from self.occurrences(argument, path + (index,))

    def generalize(self, terms: tuple[Term, ...]):
        """Typed structural anti-unification; equal variation columns share a slot."""
        if not terms:
            raise ValueError("Generalization requires witnesses")
        if terms in self._generalizations:
            return self._generalizations[terms]
        columns = {}
        bindings = [dict() for _ in terms]
        built = {}

        def build(nodes, role="operand"):
            identity = nodes, role
            if identity in built:
                return built[identity]
            built[identity] = result = build_column(nodes, role)
            return result

        def build_column(nodes, role):
            first = nodes[0]
            if any(node.type != first.type for node in nodes):
                raise ValueError("Cannot generalize different types")
            if isinstance(first, Application) and all(
                    isinstance(node, Application) and node.definition == first.definition for node in nodes):
                definition = self.language.definition(first.definition)
                arguments = tuple(build(tuple(node.arguments[i] for node in nodes), formal.role)
                                  for i, formal in enumerate(definition.inputs))
                return Application(first.definition, arguments, first.type)
            keys = tuple(self.structural_key(node) for node in nodes)
            if isinstance(first, Value) and len(set(keys)) == 1:
                return first
            key = role, keys
            slot = columns.get(key)
            if slot is None:
                slot = columns[key] = Slot(len(columns), first.type, role)
            for mapping, node in zip(bindings, nodes, strict=True):
                mapping[slot.index] = node
            return slot

        for term in terms:
            self.validate(term)
        schema = build(terms)
        witnesses = tuple(Witness(term, tuple(mapping.items()))
                          for term, mapping in zip(terms, bindings, strict=True))
        self._generalizations[terms] = schema, witnesses
        return self._generalizations[terms]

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
                 scope: ObservationScope | None = None, *, cache=None) -> Behavior:
        """Coordinate input selection, literal handling, schema binding and execution.

        Resolve definition IDs through L. Supply on-demand argument access to
        primitive execution callbacks; respect the scope of every observation.
        """
        self.validate(term)
        if scope is None:
            scope = observations.scope
        observations = self.select_observations(observations, scope)
        size = self._observation_size(observations)
        # The caller owns this cache for one immutable observation source. It is
        # execution reuse only: cached children do not become discovered evidence.
        return self._evaluate(term, observations, size, cache=cache)

    def _observation_size(self, observations):
        if observations.scope.rows is not None:
            return self.language.type_definition(self.input_type).row_count(observations.inputs)
        if observations not in self._sizes:
            self._sizes[observations] = self.language.type_definition(self.input_type).row_count(observations.inputs)
        return self._sizes[observations]

    def _evaluate(self, term: Term, observations: Observations, size: int,
                  overrides=None, path=(), bindings=None, cache=None) -> Behavior:
        # An override only affects its own occurrence and the ancestors on its path.
        if cache is not None and overrides is not None and not any(
                target[:len(path)] == path for target in overrides):
            overrides = None
        reusable = cache is not None and overrides is None and bindings is None
        if reusable:
            values_by_term = cache.setdefault(observations.scope, {})
            key = self.structural_key(term)
            cached = values_by_term.get(key)
            if cached is not None:
                return cached
        kind = self.language.type_definition(term.type)
        if overrides is not None and path in overrides:
            values = self.select_behavior(overrides[path], observations.scope).values
        elif isinstance(term, Input):
            values = observations.inputs
        elif isinstance(term, Slot) and bindings is not None:
            bound = bindings[term.index].get(observations.scope)
            values = kind.broadcast(bound.value, size) if isinstance(bound, Value) else bound.values
        elif isinstance(term, Value):
            if kind.broadcast is None:
                raise ValueError(f"No literal broadcast for {term.type!r}")
            values = kind.broadcast(term.value, size)
        elif isinstance(term, Application):
            definition = self.language.definition(term.definition)
            invocation = _Invocation(term, observations, self, size, overrides, path, bindings, cache,
                                     values_by_term if reusable else None)
            if definition.execute is None:
                if definition.schema is None:
                    raise ValueError("Definition has neither execution nor schema")
                arguments = {i: _Binding(invocation, i) for i in range(len(term.arguments))}
                for relation in definition.relations:
                    arguments[relation.slot.index] = _RelatedBinding(relation, arguments.copy(), self)
                values = self._evaluate(definition.schema, observations, size, bindings=arguments, cache=cache).values
            else:
                values = definition.execute(invocation)
        else:
            raise ValueError("Cannot evaluate an unresolved slot")
        if kind.row_count(values) != size:
            raise ValueError("Output rows do not align with the observation scope")
        behavior = Behavior(term, observations.scope, values)
        if reusable:
            values_by_term[key] = behavior
        return behavior

    def behavior_equal(self, left: Behavior, right: Behavior) -> bool:
        """Check aligned scope and type, then invoke domain observation equality."""
        if left.scope != right.scope or left.structure.type != right.structure.type:
            return False
        equal = self.language.type_definition(left.structure.type).behavior_equal
        if equal is None:
            raise NotImplementedError("The type does not declare observational equality")
        return bool(equal(left.values, right.values))

    def behavior_key(self, behavior: Behavior) -> Hashable | None:
        """Return an optional scoped semantic index key, not structural identity."""
        key = self.language.type_definition(behavior.structure.type).behavior_key
        return None if key is None else (behavior.scope, behavior.structure.type, key(behavior.values))

    def context_key(self, root: Term, path: Path) -> Hashable:
        """Only the surroundings of the hole determine its deferred requirement."""
        identity = root, path
        if identity not in self._contexts:
            hole = Slot(0, self.child_at(root, path).type, "operand")
            self._contexts[identity] = self.structural_key(self.substitute(root, path, hole))
        return self._contexts[identity]

    @staticmethod
    def row_positions(original, scope, size, *, allow_empty=False):
        if scope == original and original.rows is None and size >= 0:
            return tuple(range(size))
        rows = original.rows if original.rows is not None else tuple(range(size))
        if len(rows) != size or len(set(rows)) != size:
            raise ValueError("Observation rows do not align")
        if scope == original:
            return tuple(range(size))
        if (scope.partition != original.partition or scope.rows is None
                or (not scope.rows and not allow_empty) or len(set(scope.rows)) != len(scope.rows)):
            raise ValueError("Invalid observation subset")
        positions = {row: index for index, row in enumerate(rows)}
        try:
            return tuple(positions[row] for row in scope.rows)
        except KeyError as error:
            raise ValueError("Requested row is outside the observation partition") from error

    def select_behavior(self, behavior, scope):
        kind = self.language.type_definition(behavior.structure.type)
        positions = self.row_positions(behavior.scope, scope, kind.row_count(behavior.values), allow_empty=True)
        if behavior.scope == scope:
            return behavior
        if kind.select_rows is None:
            raise NotImplementedError("The type does not declare row selection")
        return Behavior(behavior.structure, scope, kind.select_rows(behavior.values, positions))

    def select_observations(self, observations, scope, target_type=None, *, allow_empty=False):
        kind = self.language.type_definition(self.input_type)
        size = self._observation_size(observations)
        if scope == observations.scope and scope.rows is None:
            return observations
        positions = self.row_positions(observations.scope, scope, size, allow_empty=allow_empty)
        if scope == observations.scope:
            return observations
        if kind.select_rows is None:
            raise NotImplementedError("The input type does not declare row selection")
        targets = observations.targets
        if target_type is not None:
            target_kind = self.language.type_definition(target_type)
            if target_kind.select_rows is None:
                raise NotImplementedError("The target type does not declare row selection")
            targets = target_kind.select_rows(targets, positions)
        return Observations(scope, kind.select_rows(observations.inputs, positions), targets)

    def pullback(self, application: Application, requirement: Requirement,
                 operand: int, known: Mapping[int, Behavior | Value]) -> Pullback | None:
        """Expose applicable mathematical properties with their guarantees.

        Acquired definitions may inherit properties by schema composition.
        Do not assume independent occurrences for repeated formal arguments.
        This does not prescribe a rule selection algorithm.
        """
        method = self.language.definition(application.definition).pullback
        return None if method is None else method(requirement, operand, known)

    def derive_requirement(self, root: Term, path: Path, requirement: Requirement,
                           observations: Observations, *, cache=None) -> Requirement:
        """Represent the contextual requirement on a structural occurrence.

        Use applicable mathematical properties or deferred context evaluation.
        Preserve observation alignment and inactive-route semantics. The exact
        contextual loss is the reference; shortcuts must state their guarantees.
        Generic replay supplies the authoritative local loss. Optional plugin
        pullbacks supply specialized fitting targets with explicit guarantees.
        A supplied execution cache belongs to the immutable observation source.
        """
        if requirement.scope != observations.scope or requirement.output_type != root.type:
            raise ValueError("Root requirement must match the computation and observation scope")
        selected = self.child_at(root, path)
        for depth, index in enumerate(path):
            parent = self.child_at(root, path[:depth])
            if self.language.definition(parent.definition).inputs[index].role == "parameter":
                raise ValueError("Parameter requirements need declared completion")
        size = self._observation_size(observations)
        if observations.scope.rows is not None:
            self.row_positions(observations.scope, observations.scope, size)

        def loss(values):
            override = Behavior(selected, observations.scope, values)
            if self.language.type_definition(selected.type).row_count(values) != size:
                raise ValueError("Replacement rows do not align with the requirement")
            behavior = self._evaluate(root, observations, size, {path: override}, cache=cache)
            return requirement.loss(behavior.values)

        def substitution_loss(term):
            program = self.substitute(root, path, term)
            return requirement.loss(self.evaluate(program, observations, cache=cache).values)

        row_local_context = self.row_local(root)
        def needs_substitution(term):
            return not row_local_context or not self.row_local(term)

        specialized = requirement
        guarantee = "loss"
        node = root
        local_observations, local_size = observations, size
        for index in path:
            definition = self.language.definition(node.definition)
            invocation = _Invocation(node, local_observations, self, local_size, cache=cache)
            try:
                if definition.schema is not None and definition.pullback is None:
                    occurrences = [path for path, term in self.occurrences(definition.schema)
                                   if isinstance(term, Slot) and term.index == index]
                    # Repeated formals require a joint pullback; generic replay remains exact.
                    pulled = (self.derive_requirement(self.instantiate(node), occurrences[0], specialized,
                              local_observations, cache=cache).specialization if len(occurrences) == 1 else None)
                else:
                    pulled = self.pullback(node, specialized, index, _KnownArguments(invocation, index))
            except (ValueError, FloatingPointError):
                # A sibling may be defined only on its active route. Replay stays authoritative.
                pulled = None
            if pulled is None:
                specialized = None
                break
            if (pulled.requirement.output_type != node.arguments[index].type
                    or pulled.guarantee not in ("loss", "minimizer", "surrogate")):
                raise ValueError("Pullback returned an incompatible requirement or guarantee")
            specialized = pulled.requirement
            if specialized.scope != local_observations.scope:
                try:
                    local_observations = self.select_observations(local_observations, specialized.scope)
                except ValueError as error:
                    raise ValueError("Pullback returned an incompatible observation scope") from error
                local_size = self._observation_size(local_observations)
            # Restricting a minimizer-equivalent function through another operation
            # need not preserve its minimizer; only loss equality composes without qualification.
            guarantee = pulled.guarantee if guarantee == "loss" else "surrogate"
            node = node.arguments[index]
        specialization = None if specialized is None else Pullback(specialized, guarantee)
        return ContextualRequirement(observations.scope, selected.type, loss, specialization,
                                     requirement, substitution_loss, needs_substitution)


@dataclass(frozen=True, slots=True)
class ContextualRequirement:
    scope: ObservationScope
    output_type: TypeRef
    evaluator: object
    specialization: Pullback | None = None
    parent: Requirement | None = None
    substitution_evaluator: Callable[[Term], object] | None = None
    needs_substitution: Callable[[Term], bool] | None = None

    def rank(self, loss, description_cost, execution_cost):
        return self.parent.rank(loss, description_cost, execution_cost)

    def loss(self, outputs):
        """Evaluate loss under an aligned behavioral intervention."""
        return self.evaluator(outputs)

    def loss_of(self, behavior):
        """Evaluate a candidate term under the actual context and fitting scope."""
        if behavior.scope != self.scope or behavior.structure.type != self.output_type:
            raise ValueError("Contextual loss requires an aligned candidate")
        if self.needs_substitution is not None and self.needs_substitution(behavior.structure):
            return self.substitution_evaluator(behavior.structure)
        return self.loss(behavior.values)

    def priority_rank(self, behavior):
        if self.specialization is not None and (
                self.needs_substitution is None or not self.needs_substitution(behavior.structure)):
            local = self.specialization.requirement
            method = getattr(local, "priority_rank", None)
            if method is not None and behavior.scope == local.scope:
                return method(behavior)
        if callable(getattr(self.parent, "priority_rank", None)):
            if behavior.scope == self.scope:
                return self.rank(self.loss_of(behavior), 0., 0.)
        return None

    def evidence_key(self):
        if self.specialization is not None:
            key = getattr(self.specialization.requirement, "evidence_key", None)
            if key is not None:
                return key()


@dataclass(frozen=True, slots=True)
class _Invocation:
    application: Application
    observations: Observations
    computation: Computation
    size: int
    overrides: object = None
    path: Path = ()
    bindings: object = None
    cache: object = None
    evaluated: object = None

    @property
    def scope(self) -> ObservationScope:
        return self.observations.scope

    def argument(self, index: int, scope: ObservationScope | None = None) -> Behavior | Value:
        scope = self.scope if scope is None else scope
        observations, size = self.observations, self.size
        if scope != self.scope:
            observations = self.computation.select_observations(observations, scope, allow_empty=True)
            size = self.computation._observation_size(observations)
        term = self.computation._argument(self.application, index)
        path = self.path + (index,)
        if self.overrides is None or path not in self.overrides:
            if isinstance(term, Value):
                return term
            if isinstance(term, Slot) and self.bindings is not None:
                return self.bindings[term.index].get(scope)
        if self.evaluated is not None and scope == self.scope:
            cached = self.evaluated.get(self.computation.structural_key(term))
            if cached is not None:
                return cached
        return self.computation._evaluate(term, observations, size, self.overrides, path, self.bindings, self.cache)

    def subset(self, positions: Sequence[int]) -> ObservationScope:
        try:
            positions = tuple(integer_index(position) for position in positions)
        except TypeError as error:
            raise ValueError("Subset positions must be integers") from error
        if len(set(positions)) != len(positions) or any(i < 0 or i >= self.size for i in positions):
            raise ValueError("Invalid subset positions")
        rows = self.scope.rows if self.scope.rows is not None else tuple(range(self.size))
        return ObservationScope(self.scope.partition, tuple(rows[i] for i in positions))


@dataclass(frozen=True, slots=True)
class _Binding:
    """A formal captures its caller's environment, not eagerly evaluated values."""
    invocation: _Invocation
    index: int

    def get(self, scope):
        return self.invocation.argument(self.index, scope)


@dataclass(frozen=True, slots=True)
class _RelatedBinding:
    relation: object
    bindings: object
    computation: Computation

    def get(self, scope):
        arguments = tuple(self.bindings[index].get(scope) for index in self.relation.sources)
        if not all(isinstance(argument, Value) for argument in arguments):
            raise ValueError("Parameter relationships require literal bindings")
        value = self.relation.derive(arguments)
        if not isinstance(value, Value) or value.type != self.relation.slot.type:
            raise ValueError("Parameter relation returned an invalid literal")
        self.computation.validate(value)
        return value


class _KnownArguments(Mapping):
    """Pullbacks request only the siblings they need, preserving parameter roles."""
    def __init__(self, invocation, omitted):
        self.invocation, self.omitted = invocation, omitted

    def __iter__(self):
        return (i for i in range(len(self.invocation.application.arguments)) if i != self.omitted)

    def __len__(self):
        return len(self.invocation.application.arguments) - 1

    def __getitem__(self, index):
        if index not in self:
            raise KeyError(index)
        argument = self.invocation.argument(index)
        formal = self.invocation.computation.language.definition(self.invocation.application.definition).inputs[index]
        if isinstance(argument, Value) and formal.role == "operand":
            return self.invocation.computation.evaluate(argument, self.invocation.observations)
        return argument

    def __contains__(self, index):
        return isinstance(index, int) and 0 <= index < len(self.invocation.application.arguments) and index != self.omitted
