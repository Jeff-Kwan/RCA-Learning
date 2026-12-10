"""Indexed acquired definitions, context-local activation, and generation experience."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from itertools import islice
from math import isfinite, prod
from time import process_time

import numpy as np

from .abstraction import Vocabulary, canonical, literal_role, literal_slots, shape
from .representation import DOMAINS, Expr, from_data, subterms, to_data


FAMILIES = {
    "not": "logical", "xor": "logical", "both": "logical", "either": "logical",
    "lt": "logical", "equal": "logical", "threshold": "logical", "flag": "logical",
    "choose": "conditional", "select": "conditional",
    "lookup": "associative", "key": "associative", "pair_key": "associative",
    "read": "aggregation", "at": "aggregation", "rect": "aggregation",
    "sum_window": "aggregation", "mean": "aggregation", "sum": "aggregation",
    "min": "aggregation", "max": "aggregation", "count": "aggregation",
    "input": "aggregation", "slice": "aggregation", "length": "aggregation",
}
FITTED = {"lookup", "scores", "key", "threshold", "affine", "scalar"}


@dataclass(slots=True)
class Definition:
    task: str
    uses: int = 0
    experience: dict = field(default_factory=dict)
    acquisition_cpu: float = 0.


@dataclass(frozen=True, slots=True, eq=False)
class ResourceRef:
    identity: tuple
    prototype: object
    definition: Definition | None
    template: object
    family: str
    skeleton: object
    columns: tuple
    bounds: tuple
    fitted: bool

    @property
    def entry(self):
        return self.template if self.template is not None else self.definition


@dataclass(slots=True)
class Activation:
    nodes: tuple
    origins: dict
    stats: dict


@dataclass(frozen=True, slots=True)
class Selection:
    refs: tuple
    stats: dict
    context: tuple
    mode: str
    active_limit: int


def _structure(node):
    skeleton = shape(node)
    return skeleton if skeleton is not None else (node.op, node.kind)


def _pattern_parts(node, holes, path=()):
    if path not in holes:
        yield node
        for i, child in enumerate(node.args):
            if isinstance(child, Expr):
                yield from _pattern_parts(child, holes, path + (i,))


def _resource(node, definition=None, template=None):
    parts = subterms(node) if template is None else tuple(_pattern_parts(node, template.holes))
    columns = tuple(sorted({p.args[0] for p in parts if p.op in ("at", "read")}))
    position = max(1 + max(columns, default=-1),
                   max((sum(p.args) for p in parts if p.op == "sum_window"), default=0))
    if template is not None:
        # The prototype is only a witness. Actual argument bounds are checked
        # after instantiation, so a donor's larger input is harmless.
        position = 0
    image_dependencies = [p for p in parts if p.op == "rect"]
    image = len(image_dependencies) != 0
    row = max((p.args[2] for p in image_dependencies), default=0) if template is None else 0
    col = max((p.args[3] for p in image_dependencies), default=0) if template is None else 0
    identity = ("template", template.identity) if template is not None else ("bound", canonical(node))
    skeleton = template.identity[0] if template is not None else _structure(node)
    return ResourceRef(identity, node, definition, template, FAMILIES.get(node.op, "arithmetic"),
                       skeleton, columns, (position, image, row, col),
                       template is None and any(p.op in FITTED for p in parts))


def _structurally_compatible(ref, input_shape, width, allow_fitted):
    if width is not None and ref.prototype.width != width:
        return False
    if ref.fitted and not allow_fitted:
        return False
    position, image, row, col = ref.bounds
    return position <= prod(input_shape) and (
        not image or len(input_shape) == 2 and row <= input_shape[0] and col <= input_shape[1]
    )


def _node_compatible(node, input_shape):
    total = prod(input_shape)
    for part in subterms(node):
        if part.op in ("at", "read") and part.args[0] >= total:
            return False
        if part.op == "sum_window" and sum(part.args) > total:
            return False
        if part.op == "rect" and (len(input_shape) != 2 or part.args[2] > input_shape[0]
                                  or part.args[3] > input_shape[1]):
            return False
    return True


def _literal_domain(node, position, input_shape):
    role = literal_role(node, position)
    if role == "row":
        return 0, input_shape[0] + 1
    if role == "column":
        return 0, input_shape[1] + 1
    if role == "position":
        return 0, min(len(DOMAINS[role]), prod(input_shape))
    if role == "nonnegative" and node.op in ("at", "slice"):
        return 0, prod(input_shape) + (node.op == "slice")
    if role in DOMAINS:
        domain = DOMAINS[role]
        return domain.start, domain.stop
    if role == "bit":
        return 0, 2
    return None


def _bindings(template, input_shape, operands, rng, limit, bound=(), visited=None):
    if not template.supports:
        return
    observed = tuple(template.arguments(row) for row in template.supports)
    domains = [None] * template.literal_dimensions
    for (node, position, _), (slot, offset) in zip(
        literal_slots(template.prototype, template.holes), template.formulas, strict=True
    ):
        if slot < 0:
            continue
        bounds = _literal_domain(node, position, input_shape)
        if bounds is not None:
            low, high = (int(endpoint - offset) for endpoint in bounds)
            if domains[slot] is not None:
                a, b = domains[slot]
                low, high = max(a, low), min(b, high)
            if low >= high:
                return
            domains[slot] = low, high
    choices = {}
    parameters = template.parameter_types
    for i in range(template.literal_dimensions, template.dimensions):
        values = [node for node in operands if node.kind == parameters[i]]
        values.extend(row[i] for row in observed)
        choices[i] = tuple(dict.fromkeys(values))
    for i, domain in enumerate(domains):
        if domain is None:
            choices[i] = tuple(dict.fromkeys(row[i] for row in observed))

    fixed = dict(bound)
    for slot, value in fixed.items():
        domain = domains[slot] if slot < len(domains) else None
        if domain is not None and not domain[0] <= value < domain[1]:
            return
    if len(fixed) == template.dimensions:
        yield tuple(fixed[i] for i in range(template.dimensions))
        return
    if len(domains) == 1 and domains[0] is not None and template.dimensions == 1:
        low, high = domains[0]
        remaining = range(low, high) if visited is None else [i for i in range(low, high) if (i,) not in visited]
        sample = rng.choice(remaining, size=min(limit, len(remaining)), replace=False)
        for value in sample:
            args = (int(value),)
            if visited is not None:
                visited.add(args)
            yield args
        return
    seen = set() if visited is None else visited
    created = 0
    for _ in range(max(3, 3 * limit)):
        args = tuple(
            fixed[i] if i in fixed
            else int(rng.integers(*domains[i])) if i < len(domains) and domains[i] is not None
            else choices[i][int(rng.integers(len(choices[i])))]
            for i in range(template.dimensions)
        )
        if args not in seen:
            seen.add(args)
            yield args
            created += 1
            if created >= limit:
                break


class Library:
    def __init__(self, capacity=48, *, template_capacity=12):
        if min(capacity, template_capacity) < 0:
            raise ValueError("Negative library capacity")
        self.capacity = capacity
        self.programs = OrderedDict()
        self.parts = OrderedDict()
        self.language = Vocabulary(template_capacity)
        self.activation_stats = Counter()
        self._index = defaultdict(OrderedDict)
        self._bound = {}
        self._templates = {}
        self._vocabulary_revision = -1
        self.revision = 0
        self._rng = np.random.default_rng(0)

    def __len__(self):
        return len(self.programs) + len(self.parts)

    def items(self):
        yield from self.programs.items()
        yield from self.parts.items()

    def _keys(self, ref):
        kind = ref.prototype.kind
        yield "type", kind
        yield "family", kind, ref.family
        yield "shape", kind, ref.skeleton
        for column in ref.columns[:8]:
            yield "column", kind, column
        if ref.template is not None:
            yield "dimensions", kind, ref.template.dimensions

    def _index_ref(self, ref, *, add=True):
        self.revision += 1
        for key in self._keys(ref):
            if add:
                self._index[key][ref.identity] = ref
            else:
                bucket = self._index[key]
                bucket.pop(ref.identity, None)
                if not bucket:
                    del self._index[key]

    def _removal(self, node):
        ref = self._bound.pop(node)
        self._index_ref(ref, add=False)
        self._forget_priority(ref)

    def _add_bound(self, node, definition):
        ref = _resource(node, definition=definition)
        self._bound[node] = ref
        self._index_ref(ref)
        self._restore_priority(ref)

    def _restore_priority(self, ref):
        for context, stats in ref.entry.experience.items():
            if stats.get("accepted", 0):
                self._prefer(ref, context)

    def _prefer(self, ref, context):
        preferred = self._index["useful", context]
        preferred[ref.identity] = ref
        preferred.move_to_end(ref.identity, last=False)
        if len(preferred) > 32:
            preferred.popitem()

    def _forget_priority(self, ref):
        for context in ref.entry.experience:
            key = "useful", context
            bucket = self._index.get(key)
            if bucket is not None:
                bucket.pop(ref.identity, None)
                if not bucket:
                    del self._index[key]

    def _sync_templates(self):
        if self._vocabulary_revision == self.language.revision:
            return
        current = self.language.templates
        for key in self._templates.keys() - current.keys():
            ref = self._templates.pop(key)
            self._index_ref(ref, add=False)
            self._forget_priority(ref)
        for key, template in current.items():
            if key not in self._templates:
                ref = _resource(template.prototype, template=template)
                self._templates[key] = ref
                self._index_ref(ref)
                self._restore_priority(ref)
        self._vocabulary_revision = self.language.revision

    def resources_revision(self):
        self._sync_templates()
        return self.revision

    def contains(self, ref):
        self._sync_templates()
        return (ref.identity[1] in self._templates if ref.template is not None else ref.prototype in self._bound)

    def retain(self, program, task):
        reused = []
        program = canonical(program)
        parts = subterms(program)
        for node in parts:
            prior = self.programs.get(node) or self.parts.get(node)
            if prior is not None:
                prior.uses += 1
                reused.append({"term": to_data(node), "from_task": prior.task, "units": node.units})
        if not self.capacity:
            return reused
        if program.units > 2:
            prior = self.parts.pop(program, None)
            if prior is None and program not in self.programs:
                prior = self._new_definition(program, task)
            self.programs.setdefault(program, prior)
            self.programs.move_to_end(program)
        for part in reversed(parts[:-1]):
            if part.units <= 2 or part in self.programs:
                continue
            if part not in self.parts:
                self.parts[part] = self._new_definition(part, task)
            self.parts.move_to_end(part)
        # Archived roots hold their immutable dependency DAG, independently
        # of whether a dependency is still available as a standalone proposal.
        root_allowance = max(1, self.capacity * 2 // 3)
        while len(self.programs) > root_allowance:
            node, _ = self.programs.popitem(last=False)
            self._removal(node)
        while len(self) > self.capacity:
            victim = min(self.parts, key=lambda part: (self.parts[part].uses, -part.units))
            del self.parts[victim]
            self._removal(victim)
        return reused

    def _new_definition(self, node, task):
        start = process_time()
        definition = Definition(task)
        self._add_bound(node, definition)
        definition.acquisition_cpu = process_time() - start
        return definition

    @staticmethod
    def _utility(ref, context, experience):
        if not experience:
            return 0.
        stats = ref.entry.experience.get(context, {})
        return stats.get("gain", 0.) / (.01 + stats.get("cpu", 0.) + .001 * stats.get("evaluated", 0))

    def feedback(self, refs, context, *, stage="accepted", gain=0., cpu=0.):
        """Record distinct origins at a construction stage in a loss/role context."""
        context = tuple(context)
        refs = {ref.identity: ref for ref in refs if ref is not None}
        for ref in refs.values():
            if context not in ref.entry.experience and len(ref.entry.experience) >= 12:
                expired = next(iter(ref.entry.experience))
                del ref.entry.experience[expired]
                bucket = self._index.get(("useful", expired))
                if bucket is not None:
                    bucket.pop(ref.identity, None)
                    if not bucket:
                        del self._index["useful", expired]
            history = ref.entry.experience.setdefault(context, {})
            history[stage] = history.get(stage, 0) + 1
            if cpu:
                history["cpu"] = history.get("cpu", 0.) + max(0., float(cpu)) / len(refs)
            if stage == "accepted":
                history["gain"] = history.get("gain", 0.) + max(0., float(gain)) / len(refs)
                if ref.template is not None:
                    ref.template.uses += 1
                active = (ref.template is not None and ref.template.identity in self.language.templates or
                          ref.prototype in self.programs or ref.prototype in self.parts)
                if active:
                    self._prefer(ref, context)
            self.activation_stats["feedback_" + stage] += 1

    def _candidates(self, kinds, context, families, preferred, quota, mode, experience):
        keys = []
        if mode == "selective":
            if preferred is not None:
                for kind in kinds:
                    keys.append(("shape", kind, _structure(canonical(preferred))))
                columns = tuple(dict.fromkeys(part.args[0] for part in subterms(preferred)
                                         if part.op in ("at", "read")))[:4]
                keys.extend(("column", kind, col) for kind in kinds for col in columns)
            keys.extend(("dimensions", kind, 1) for kind in kinds)
            keys.extend(("family", kind, family) for kind in kinds for family in families)
        keys.extend(("type", kind) for kind in kinds)
        candidates = {}
        if mode == "selective" and experience:
            hints = self._index.get(("useful", context), {})
            for ref in islice(hints.values(), max(1, quota // 4)):
                if ref.prototype.kind in kinds:
                    candidates[ref.identity] = ref
        per_key = max(1, quota // len(keys))
        for key in keys:
            bucket = self._index.get(key)
            if not bucket:
                continue
            if mode == "selective":
                remaining = quota - len(candidates)
                take = min(remaining, per_key if key[0] != "type" else max(per_key, remaining // len(kinds)))
                entries = tuple(islice(bucket.values(), take))
                for ref in entries:
                    bucket.move_to_end(ref.identity)
            else:
                entries = bucket.values()
            for ref in entries:
                candidates.setdefault(ref.identity, ref)
            if mode == "selective" and len(candidates) >= quota:
                break
        return candidates.values()

    def select(self, kinds, input_shape, *, context=("mse", "prediction"), families=(),
               preferred=None, max_active=8, backoff=0, mode="selective",
               experience=True, allow_fitted=False, width=None):
        """Select typed definitions without evaluating or instantiating their arguments."""
        start = process_time()
        stats = Counter()
        context = tuple(context)
        if mode in ("off", "none", "empty"):
            return Selection((), {}, context, mode, 0)
        if mode not in ("selective", "compatible", "brute"):
            raise ValueError(f"Unknown library retrieval mode {mode}")
        kinds = (kinds,) if isinstance(kinds, str) else tuple(sorted(set(kinds)))
        if not kinds or max_active <= 0:
            return Selection((), {}, context, mode, 0)
        self._sync_templates()
        if not (self._bound or self._templates):
            return Selection((), {}, context, mode, 0)
        input_shape = tuple(input_shape)
        max_active *= 1 + min(2, backoff)
        quota = max_active * (2 + min(2, backoff)) if mode == "selective" else len(self) + len(self._templates)
        pool = []
        for ref in self._candidates(kinds, context, families, preferred, quota, mode, experience):
            stats["definitions_inspected"] += 1
            if ref.template is None and (ref.prototype not in self.programs and ref.prototype not in self.parts):
                continue
            if _structurally_compatible(ref, input_shape, width, allow_fitted):
                pool.append(ref)
        if mode == "selective":
            pool.sort(key=lambda ref: -self._utility(ref, context, experience))
        stats["selection_cpu_seconds"] = process_time() - start
        return Selection(tuple(pool), dict(stats), context, mode, max_active)

    def complete(self, selection, input_shape, *, evaluate=None, score=None,
                 max_proposals=16, rng=None, operands=(), exclude=(), bindings=None, visited=None):
        """Pilot a bounded portion of a previously selected structural pool."""
        start = process_time()
        stats = Counter(selection.stats)
        pool, mode, context = selection.refs, selection.mode, selection.context
        max_active = selection.active_limit
        if not max_active or max_proposals <= 0:
            return Activation((), {}, {})
        rng = self._rng if rng is None else rng
        input_shape = tuple(input_shape)
        bindings = bindings or {}
        scored = []
        seen = {canonical(node) for node in exclude}
        signatures = {}
        evaluated = set()
        pilots = max(max_proposals + 4, 2 * max_active) if mode == "selective" else max_proposals
        proposal_limit = 2 * pilots
        for ref in pool:
            if len(scored) >= pilots or stats["candidate_instantiations"] >= proposal_limit:
                break
            self.feedback((ref,), context, stage="retrieved")
            if ref.template is None:
                proposed = iter((ref.prototype,))
            else:
                stats["partial_hypotheses_activated"] += 1
                budget = min(12, max(2, pilots // min(4, max(1, len(pool)))))
                bound = bindings[ref.identity].bound if ref.identity in bindings else ()
                proposed = self._instances(ref.template, input_shape, operands, rng, budget, stats,
                                           bound=bound, visited=visited)
            for node in proposed:
                if len(scored) >= pilots or stats["candidate_instantiations"] >= proposal_limit:
                    break
                stats["candidate_instantiations"] += 1
                node = canonical(node)
                if node in seen:
                    stats["duplicate_proposals_avoided"] += 1
                    continue
                if not _node_compatible(node, input_shape):
                    stats["incompatible_proposals"] += 1
                    continue
                seen.add(node)
                value = 0.
                if evaluate is not None:
                    behavior_start = process_time()
                    evaluated.add(ref.identity)
                    stats["pilot_evaluations"] += 1
                    try:
                        behavior = np.asarray(evaluate(node))
                        value = float(score(node, behavior)) if score is not None else 0.
                        signature = behavior.shape, behavior.dtype.str, behavior.tobytes()
                        duplicate = signatures.get(signature)
                        if duplicate is not None:
                            stats["pilot_signature_collisions"] += 1
                            if mode == "selective":
                                prior = scored[duplicate]
                                priority = value if isfinite(value) else -float("inf")
                                if (priority, -node.units) > (prior[0], -prior[2].units):
                                    scored[duplicate] = priority, ref, node
                                continue
                        signatures[signature] = len(scored)
                    except (ValueError, IndexError, FloatingPointError, OverflowError):
                        stats["invalid_pilot_evaluations"] += 1
                        continue
                    finally:
                        cpu = process_time() - behavior_start
                        stats["pilot_cpu_seconds"] += cpu
                        self.feedback((ref,), context, stage="pilot", cpu=cpu)
                priority = value if isfinite(value) else -float("inf")
                scored.append((priority, ref, node))
        stats["definitions_behaviorally_evaluated"] = len(evaluated)
        if mode == "selective":
            scored.sort(key=lambda item: -item[0])
        result = {}
        active = {}
        for _, ref, node in scored:
            if len(result) >= max_proposals:
                break
            if ref.identity not in active and len(active) >= max_active:
                continue
            active[ref.identity] = ref
            result[node] = ref
        self.feedback(active.values(), context, stage="activated")
        stats["definitions_activated"] = len(active)
        stats["proposals_activated"] = len(result)
        stats["completion_cpu_seconds"] = process_time() - start
        stats["retrieval_cpu_seconds"] = stats["selection_cpu_seconds"] + stats["completion_cpu_seconds"]
        self.activation_stats.update(stats)
        return Activation(tuple(result), result, dict(stats))

    def activate(self, kinds, input_shape, *, evaluate=None, score=None,
                 context=("mse", "prediction"), families=(), preferred=None,
                 max_active=8, max_proposals=16, backoff=0, mode="selective",
                 experience=True, rng=None, allow_fitted=False, operands=(), exclude=(), width=None):
        selection = self.select(kinds, input_shape, context=context, families=families,
                                preferred=preferred, max_active=max_active, backoff=backoff, mode=mode,
                                experience=experience, allow_fitted=allow_fitted, width=width)
        return self.complete(selection, input_shape, evaluate=evaluate, score=score,
                             max_proposals=max_proposals, rng=rng, operands=operands, exclude=exclude)

    @staticmethod
    def _instances(template, input_shape, operands, rng, limit, stats, *, bound=(), visited=None):
        for arguments in _bindings(template, input_shape, operands, rng, limit, bound, visited):
            stats["template_instantiation_attempts"] += 1
            try:
                node = template.instantiate(arguments)
            except (ValueError, TypeError):
                stats["invalid_instantiations"] += 1
                continue
            stats["template_instantiations"] += 1
            template.instantiations += 1
            yield node

    def snapshot(self):
        return [
            {"term": to_data(node), "task": entry.task, "units": node.units, "kind": node.kind,
             "uses": entry.uses, "role": "program" if node in self.programs else "subexpression",
             "experience": list(entry.experience.items()), "acquisition_cpu_seconds": entry.acquisition_cpu}
            for node, entry in self.items()
        ]

    @classmethod
    def restore(cls, definitions, capacity=48, *, abstractions=(), template_capacity=12):
        library = cls(capacity, template_capacity=template_capacity)
        library.language.restore(abstractions)
        for record in definitions:
            node = canonical(from_data(record["term"]))
            if node in library._bound:
                continue
            target = library.programs if record["role"] == "program" else library.parts
            entry = Definition(record["task"], record.get("uses", 0),
                               {tuple(key): dict(value) for key, value in record.get("experience", ())},
                               record.get("acquisition_cpu_seconds", 0.))
            target[node] = entry
            library._add_bound(node, entry)
        if len(library) > capacity:
            raise ValueError("Library exceeds capacity")
        return library
