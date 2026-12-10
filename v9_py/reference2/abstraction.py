"""Typed structural and relational templates derived from verified discoveries."""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache, partial
from operator import index
from time import process_time

from .representation import (COMMUTATIVE, Expr, child_at, finite, from_data,
                             literal_domain, literal_role, subterms, term, to_data)


OPAQUE = {"lookup", "scores", "key", "pair_key", "scalar", "flag", "threshold"}


def _key(node):
    return (node.op, tuple(_key(a) if isinstance(a, Expr) else a for a in node.args))


@lru_cache(maxsize=1024)
def canonical(node, *, witness=False):
    """Order integer/Boolean commutative operands and optionally normalize exact aliases."""
    rewrite = normalize_witness if witness else canonical
    args = tuple(rewrite(arg) if isinstance(arg, Expr) else arg for arg in node.args)
    op = node.op
    if witness:
        if op == "abs" and args[0].op == "sub":
            op, args = "absdiff", args[0].args
        elif op == "read":
            op = "at"
        elif op == "affine" and args[0].op == "real":
            args = (args[0].args[0], *args[1:])
    if op in COMMUTATIVE or op == "maximum" or op == "mul" and node.kind == "int":
        args = tuple(sorted(args, key=_key))
    return node if (op, args) == (node.op, node.args) else term(op, *args)


normalize_witness = partial(canonical, witness=True)


def shape(node, holes=(), path=()):
    """Return a typed skeleton while leaving fitted statistical objects opaque."""
    if path in holes:
        return "hole", node.kind
    if node.op in OPAQUE:
        return None
    parts = []
    for position, arg in enumerate(node.args):
        if isinstance(arg, Expr):
            child = shape(arg, holes, path + (position,))
            if child is None:
                return None
            parts.append(child)
        elif type(arg) in (int, float):
            parts.append(literal_role(node, position))
        else:
            return None
    return node.op, node.kind, tuple(parts)


def literal_slots(node, holes=(), path=()):
    if path not in holes:
        for position, arg in enumerate(node.args):
            if isinstance(arg, Expr):
                yield from literal_slots(arg, holes, path + (position,))
            else:
                yield node, position, arg


def binding_axes(template, input_shape=None, *, stop_on_empty=False):
    """Collect typed slots and intersect each relational literal's input bounds."""
    axes = [(None, None)] * template.literal_dimensions
    for (node, position, _), (slot, offset) in zip(
        literal_slots(template.prototype, template.holes), template.formulas, strict=True
    ):
        if slot < 0:
            continue
        role, prior = axes[slot]
        bounds = literal_domain(node, position, input_shape) if input_shape is not None else None
        if bounds is not None:
            low, high = int(bounds[0] - offset), int(bounds[1] - offset)
            if prior is not None:
                low, high = max(prior[0], low), min(prior[1], high)
            if stop_on_empty and low >= high:
                return None
            prior = low, high
        axes[slot] = (role or literal_role(node, position)), prior
    holes = {}
    for slot, path in zip(template.hole_slots, template.holes, strict=True):
        holes.setdefault(slot, (child_at(template.prototype, path).kind, None))
    return (*axes, *holes.values())


def operation_count(node, holes=(), path=()):
    if path in holes:
        return 0
    return 1 + sum(operation_count(arg, holes, path + (position,))
                   for position, arg in enumerate(node.args) if isinstance(arg, Expr))


def _encode_support(row):
    return tuple({"expression": to_data(value)} if isinstance(value, Expr) else value for value in row)


def _decode_support(row):
    return tuple(from_data(value["expression"]) if isinstance(value, dict) else value for value in row)


@dataclass(slots=True)
class Template:
    prototype: Expr
    formulas: tuple
    supports: tuple
    origins: tuple
    discovery_cpu: float
    uses: int = 0
    instantiations: int = 0
    holes: tuple = ()
    witness_sources: tuple = ()
    experience: dict = field(default_factory=dict)
    hole_bindings: tuple = ()
    witness_details: tuple = ()
    conflicting_witnesses: tuple = ()

    @property
    def identity(self):
        identity = shape(self.prototype, self.holes), self.formulas
        return (*identity, self.hole_bindings) if self.hole_bindings else identity

    @property
    def literal_dimensions(self):
        return max((slot for slot, _ in self.formulas), default=-1) + 1

    @property
    def dimensions(self):
        return self.literal_dimensions + len(set(self.hole_slots))

    @property
    def hole_slots(self):
        return self.hole_bindings or tuple(range(len(self.holes)))

    @property
    def parameter_types(self):
        return tuple(role for role, _ in binding_axes(self))

    @property
    def independent_literals(self):
        return sum(len(set(column)) > 1 for column in zip(*(row[:len(self.formulas)] for row in self.supports)))

    @property
    def arguments_eliminated(self):
        return self.independent_literals + len(self.holes) - self.dimensions

    def arguments(self, example):
        values = tuple(next(value - offset for value, (slot, offset) in
                            zip(example[:len(self.formulas)], self.formulas, strict=True) if slot == i)
                       for i in range(self.literal_dimensions))
        return values + tuple(example[len(self.formulas) + self.hole_slots.index(slot)]
                              for slot in range(len(set(self.hole_slots))))

    def instantiate(self, arguments):
        if len(arguments) != self.dimensions:
            raise ValueError("Incorrect number of template arguments")
        values = iter(self.formulas)
        holes = {path: arguments[self.literal_dimensions + slot]
                 for path, slot in zip(self.holes, self.hole_slots, strict=True)}

        def build(node, path):
            if path in holes:
                value = holes[path]
                if not isinstance(value, Expr) or value.kind != node.kind:
                    raise ValueError(f"Template hole requires {node.kind}")
                return value
            args = []
            for position, arg in enumerate(node.args):
                if isinstance(arg, Expr):
                    args.append(build(arg, path + (position,)))
                    continue
                slot, offset = next(values)
                if slot < 0:
                    args.append(offset)
                elif type(arg) is float:
                    value = float(arguments[slot])
                    args.append(value + offset if offset else value)
                else:
                    args.append(index(arguments[slot]) + offset)
            return term(node.op, *args)

        return canonical(build(self.prototype, ()))

    def bind(self, arguments=()):
        """Bind first-order arguments by slot, leaving other typed slots unresolved."""
        # The active learner currently has no callers for partial binding.
        return TemplateBinding(self).bind(arguments)

    def record(self):
        return {
            "prototype": to_data(self.prototype), "formulas": self.formulas,
            "supports": [_encode_support(row) for row in self.supports], "origins": self.origins,
            "uses": self.uses, "instantiations": self.instantiations,
            "discovery_cpu_seconds": self.discovery_cpu, "free_parameters": self.dimensions,
            "varying_literal_positions": self.independent_literals, "kind": self.prototype.kind,
            "independent_arguments_eliminated": self.arguments_eliminated,
            "holes": self.holes, "parameter_types": self.parameter_types,
            "witness_sources": self.witness_sources, "experience": list(self.experience.items()),
            "hole_bindings": self.hole_bindings, "witness_details": self.witness_details,
            "conflicting_witnesses": self.conflicting_witnesses,
        }

    @classmethod
    def restore(cls, record):
        return cls(from_data(record["prototype"]), tuple(map(tuple, record["formulas"])),
                   tuple(map(_decode_support, record["supports"])), tuple(record["origins"]),
                   record["discovery_cpu_seconds"], record.get("uses", 0), record.get("instantiations", 0),
                   tuple(map(tuple, record.get("holes", ()))), tuple(record.get("witness_sources", ())),
                   {tuple(key): dict(values) for key, values in record.get("experience", ())},
                   tuple(record.get("hole_bindings", ())), tuple(record.get("witness_details", ())),
                   tuple(record.get("conflicting_witnesses", ())))


@dataclass(frozen=True, slots=True)
class TemplateBinding:
    template: Template
    bound: tuple = ()

    @property
    def unresolved(self):
        bound = dict(self.bound)
        return tuple((slot, kind) for slot, kind in enumerate(self.template.parameter_types)
                     if slot not in bound)

    def bind(self, arguments):
        bound = dict(self.bound)
        types = self.template.parameter_types
        pairs = arguments.items() if hasattr(arguments, "items") else arguments
        for slot, value in pairs:
            if not 0 <= slot < len(types):
                raise ValueError("Unknown template argument slot")
            if slot >= self.template.literal_dimensions:
                if not isinstance(value, Expr) or value.kind != types[slot]:
                    raise ValueError(f"Template hole requires {types[slot]}")
            elif types[slot] == "finite":
                value = finite(value)
            else:
                value = index(value)
            if slot in bound and value != bound[slot]:
                raise ValueError("Conflicting binding for repeated argument")
            bound[slot] = value
        return TemplateBinding(self.template, tuple(sorted(bound.items())))

    def lower(self):
        if self.unresolved:
            raise ValueError("Unresolved template arguments")
        return self.template.instantiate(tuple(value for _, value in self.bound))


def generalize(examples, origins, *, holes=(), sources=()):
    """Anti-unify typed syntax and infer integer equality or constant offsets."""
    start = process_time()
    witnesses = {}
    for node, origin, source in zip(examples, origins, sources or ("accepted",) * len(examples),
                                    strict=True):
        witnesses.setdefault(canonical(node), (origin, source))
    examples = tuple(witnesses)
    if len(examples) < 3:
        return None
    first = examples[0]
    topology = shape(first, holes)
    if topology is None or any(shape(node, holes) != topology for node in examples[1:]):
        return None
    if holes and (operation_count(first, holes) < 3 or not all(
        len({shape(child_at(node, path)) for node in examples}) >= 2 for path in holes
    )):
        return None
    rows = tuple(tuple(value for _, _, value in literal_slots(node, holes)) +
                 tuple(child_at(node, path) for path in holes) for node in examples)
    slots = tuple(literal_slots(first, holes))
    columns = tuple(zip(*(row[:len(slots)] for row in rows)))
    bases, formulas = [], []
    varying = 0
    for (node, position, _), column in zip(slots, columns, strict=True):
        if len(set(column)) == 1:
            formulas.append((-1, column[0]))
            continue
        varying += 1
        role = literal_role(node, position)
        previous = None
        for i, (base_role, base) in enumerate(bases):
            if role != base_role:
                continue
            offset = column[0] - base[0]
            if column == base or type(offset) is int and all(a - b == offset for a, b in
                                                           zip(column, base, strict=True)):
                previous = (i, offset)
                break
        if previous is None:
            previous = (len(bases), 0)
            bases.append((role, column))
        formulas.append(previous)
    if not (bases or holes) or (operation_count(first) == 1 and
                                 not (first.op == "rect" and len(bases) < varying)):
        return None
    if holes and len(bases) + len(holes) > 4:
        return None
    hole_columns = tuple(zip(*(row[len(slots):] for row in rows)))
    hole_slots = tuple(dict.fromkeys(hole_columns))
    bindings = tuple(hole_slots.index(column) for column in hole_columns) if len(hole_columns) > len(hole_slots) else ()
    tasks, witness_sources = zip(*witnesses.values(), strict=True)
    result = Template(first, tuple(formulas), rows, tasks, 0., holes=holes,
                      witness_sources=witness_sources, hole_bindings=bindings)
    if any(result.instantiate(result.arguments(row)) != node for node, row in zip(examples, rows, strict=True)):
        return None
    result.discovery_cpu = process_time() - start
    return result


@dataclass(frozen=True, slots=True)
class Witness:
    task: str
    source: str
    investigation: str
    lineage: str | None
    original: Expr

    def record(self):
        return {"task": self.task, "source": self.source, "investigation": self.investigation,
                "lineage": self.lineage, "expression": to_data(self.original)}


def _independent(nodes, group):
    independent = {}
    for node in reversed(tuple(nodes)):
        independent.setdefault(group[node].investigation, node)
    return tuple(reversed(tuple(independent.values())))


def _relation_groups(examples, holes):
    """Index exact literal relations present in a small witness neighborhood."""
    slots = tuple(literal_slots(examples[0], holes))[:12]
    pairs = [(i, j) for i, (first, a, _) in enumerate(slots)
             for j, (second, b, _) in enumerate(slots[:i])
             if literal_role(first, a) == literal_role(second, b)]
    groups = {}
    for node in examples:
        row = tuple(value for _, _, value in literal_slots(node, holes))
        for i, j in pairs:
            a, b = row[i], row[j]
            if a == b or type(a) is int and type(b) is int:
                groups.setdefault((i, j, a - b), []).append(node)
    return groups.values()


def _repeated_holes(node):
    occurrences = {}
    stack = [(node, ())]
    for _ in range(32):
        if not stack:
            break
        part, path = stack.pop()
        if path:
            occurrences.setdefault(part, []).append(path)
        stack.extend((arg, (*path, i)) for i, arg in enumerate(part.args) if isinstance(arg, Expr))
    return next((tuple(paths[:2]) for paths in occurrences.values()
                 if len(paths) >= 2 and operation_count(node, tuple(paths[:2])) >= 3), ())


class Vocabulary:
    """Bounded witness groups and provisionally useful construction templates."""

    def __init__(self, capacity=12, *, subgroup=True, normalize=True):
        self.capacity = capacity
        self.groups = OrderedDict()
        self.templates = OrderedDict()
        self.stats = Counter()
        self.revision = 0
        self.subgroup = subgroup
        self.normalize = normalize
        self._investigations = 0

    def add(self, template):
        identity = template.identity
        prior = self.templates.get(identity)
        if prior is not None:
            witnesses = {}
            investigations = set()
            for entry in (prior, template):
                size = len(entry.supports)
                for row, origin, source, detail in zip(
                    entry.supports, entry.origins, entry.witness_sources or ("accepted",) * size,
                    entry.witness_details or (None,) * size, strict=True
                ):
                    investigation = detail["investigation"] if detail else None
                    if row not in witnesses and (investigation is None or investigation not in investigations):
                        witnesses[row] = (origin, source, detail)
                        investigations.add(investigation)
            retained = tuple(witnesses.items())[-12:]
            prior.supports = tuple(row for row, _ in retained)
            prior.origins, prior.witness_sources, prior.witness_details = zip(
                *(metadata for _, metadata in retained), strict=True)
            prior.conflicting_witnesses = template.conflicting_witnesses
            return False
        if not self.capacity:
            return False
        self.templates[identity] = template
        self.revision += 1
        self.stats["admitted"] += 1
        if len(self.templates) > self.capacity:
            victim = min(self.templates, key=lambda key: (self.templates[key].uses,
                         self.templates[key].arguments_eliminated,
                         len(set(self.templates[key].origins)), len(self.templates[key].supports),
                         -self.templates[key].dimensions))
            del self.templates[victim]
            self.stats["evicted"] += 1
        return identity in self.templates

    def observe(self, nodes, task, *, source="accepted", investigation=None, lineage=None):
        if not self.capacity:
            return
        start = process_time()
        self._investigations += 1
        if investigation is None:
            investigation = f"{task}:{self._investigations}"
        evidence = {}
        for node in nodes:
            # Include a bounded set of related executable subparts of an accepted replacement.
            for part in reversed(subterms(node)):
                if part.units >= 4:
                    normalized = normalize_witness(part) if self.normalize else canonical(part)
                    evidence.setdefault(normalized, part)
                if len(evidence) >= 10:
                    break
            if len(evidence) >= 10:
                break
        for node, original in evidence.items():
            witness = Witness(task, source, str(investigation), None if lineage is None else str(lineage), original)
            self.stats["witnesses_" + source] += 1
            if original != node:
                self.stats["normalized_witnesses"] += 1
            self._observe(node, witness, ())
            if operation_count(node) >= 4 and node.op not in OPAQUE:
                for i, arg in enumerate(node.args):
                    if isinstance(arg, Expr):
                        self._observe(node, witness, ((i,),))
                repeated = _repeated_holes(node)
                if repeated:
                    self._observe(node, witness, repeated)
        self.stats["discovery_cpu_seconds"] += process_time() - start

    def _observe(self, node, witness, holes):
        signature = shape(node, holes)
        if signature is None:
            return
        group_key = (signature, holes)
        group = self.groups.setdefault(group_key, OrderedDict())
        if node in group:
            self.stats["duplicates"] += 1
            return
        group[node] = witness
        self.groups.move_to_end(group_key)
        if len(self.groups) > 48:
            self.groups.popitem(last=False)
        if len(group) > 16:
            group.popitem(last=False)
        if len(group) < 3:
            return
        proposals = {_independent(group, group): False}
        if self.subgroup:
            related = {}
            for candidates in _relation_groups(tuple(group), holes):
                selected = _independent(candidates, group)
                if len(selected) >= 3:
                    related[selected] = selected not in proposals
            ranked = sorted(related, key=lambda nodes: (-len({group[n].task for n in nodes}), -len(nodes)))
            self.stats["coherent_subgroups"] += sum(related.values())
            proposals.update((selected, related[selected]) for selected in ranked[:4])
        for selected, subset in proposals.items():
            if len(selected) < 3:
                continue
            self.stats["generalization_attempts"] += 1
            origins = tuple(group[n].task for n in selected)
            sources = tuple(group[n].source for n in selected)
            result = generalize(selected, origins, holes=holes, sources=sources)
            if result is None or (subset and result.arguments_eliminated <= 0):
                continue
            result.witness_details = tuple(group[n].record() for n in selected)
            selected_set = set(selected)
            # Other witnesses from the same investigation are ambiguous evidence.
            investigations = {group[n].investigation for n in selected}
            result.conflicting_witnesses = tuple(group[n].record() for n in group
                                                 if n not in selected_set
                                                 and group[n].investigation not in investigations)
            self.add(result)

    def snapshot(self):
        return [template.record() for template in self.templates.values()]

    def restore(self, records):
        for row in records:
            template = Template.restore(row)
            self.templates[template.identity] = template
        if len(self.templates) > self.capacity:
            raise ValueError("Template archive exceeds capacity")
        self.revision += 1
