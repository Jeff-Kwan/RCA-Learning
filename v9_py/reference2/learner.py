"""Directed semantic learning over one context-local bank of typed expressions."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import combinations
from time import process_time

import numpy as np

from . import requirements
from .requirements import ExactRequirement, exact_numeric_probes, pack, signature, xor_partner
from .representation import (DOMAINS, SIGNATURES, WIDTH, Expr, evaluate, forward, inputs,
                       subterms, term, to_data)
from .workflow import Assessment, Budget, Investigation, Program, Task, train


@dataclass(frozen=True, slots=True)
class Config:
    seconds: float = .52
    workspace_mib: float = 24.
    representatives: int = 1
    alias_policy: str = "smallest"
    ordering: str = "unified"
    fast_pairs: bool = True
    save_recipes: bool = True
    max_units: int = 28

    def __post_init__(self):
        if min(self.seconds, self.workspace_mib, self.representatives, self.max_units) <= 0:
            raise ValueError("Search limits must be positive")
        if self.alias_policy not in ("smallest", "first", "distinct", "checked"):
            raise ValueError("Unknown semantic representative policy")
        if self.ordering not in ("unified", "staged"):
            raise ValueError("Unknown construction order")


@dataclass(frozen=True, slots=True)
class Entry:
    expr: Expr
    values: np.ndarray
    key: int | bytes
    witness: object = None


class Bank:
    def __init__(self, config):
        self.config = config
        self.keys = defaultdict(dict)
        self.bytes = 0
        self.capacity = int(config.workspace_mib * 2**20)
        self.replaced = 0

    def entries(self, kind):
        return [entry for ranked in self.keys[kind].values() for entry in ranked]

    def add(self, entry):
        representatives = self.keys[entry.expr.kind]
        choices = representatives.get(entry.key) or []
        if entry.expr in (other.expr for other in choices):
            return
        replacement = None
        if self.config.alias_policy in ("distinct", "checked"):
            replacement = next((other for other in choices if other.witness == entry.witness), None)
        if replacement is None and len(choices) >= self.config.representatives:
            if self.config.alias_policy == "first":
                return
            replacement = max(choices, key=lambda other: other.expr.units)
        if replacement is not None:
            if entry.expr.units >= replacement.expr.units:
                return
            choices.remove(replacement)
            self.replaced += 1
        else:
            cost = 192 + entry.values.nbytes + (len(entry.key) if isinstance(entry.key, bytes) else 16)
            if self.bytes + cost > self.capacity:
                return
            self.bytes += cost
            representatives[entry.key] = choices
        choices.append(entry)
        if len(choices) > 1:
            choices.sort(key=lambda other: other.expr.units)


@dataclass(slots=True)
class Goal(Program):
    key: int | bytes = field(init=False)
    requirement: ExactRequirement = field(init=False)

    def __post_init__(self):
        dtype = bool if self.kind == "bool" else np.int32
        self.y = tuple(np.asarray(rows, dtype=dtype) for rows in self.y)
        self.key = signature(self.y[0], self.kind)
        self.requirement = ExactRequirement(self.y[0])


EXACT_OPERATIONS = set(SIGNATURES)

MASK32 = (1 << 32) - 1
LANES = (MASK32 << 64) | MASK32


def plus(a, b):
    return (a + b) & LANES


def minus(a, b):
    return ((a | (1 << 32)) - b) & LANES


def pair_codes(keys):
    # Mix the high limb so repeated patterns across the two halves do not
    # systematically collide. The exact limbs still decide every match.
    return keys["low"] ^ (keys["high"] * np.uint64(11400714819323198485))


def packed_index(keys, units):
    """Use a scalar search key when folding the two Boolean limbs is injective."""
    fingerprints = pair_codes(keys)
    order = np.lexsort((units, fingerprints))
    ranked = fingerprints[order]
    equal = np.flatnonzero(ranked[1:] == ranked[:-1])
    if np.any(keys[order[equal]] != keys[order[equal + 1]]):
        return np.lexsort((units, keys["low"], keys["high"])), None
    return order, ranked


class Search:
    """Exact investigations over per-goal incumbents and their shared bank."""

    def __init__(self, state, config=Config()):
        task = state.task
        self.state, self.budget, self.expired = state, state.budget, state.budget.expired
        self.config = config
        self.x = tuple(inputs(rows) for rows in task.observations)
        state.goals = tuple(Goal(kind, rows) for kind, rows in zip(task.kinds, task.targets, strict=True))
        types = set(task.kinds)
        if len(types) != 1:
            raise ValueError("Concurrent goals must share an output type")
        self.kind = next(iter(types))
        self.bank = state.evidence["exact_bank"] = Bank(config)
        self.counts = Counter()
        self.phases = Counter()
        self.caches = state.evidence["exact_execution"] = ({}, {}, {})
        self.peak_bytes = 0
        self.schedule = self._investigations()
        self.pending = next(self.schedule)

    @contextmanager
    def phase(self, name):
        now = process_time()
        try:
            yield
        finally:
            self.phases[name] += process_time() - now

    def open(self, kind=None):
        return [g for g in self.state.goals if g.exact_at is None and (kind is None or g.kind == kind)]

    def value(self, node, split):
        cache = self.caches[split] if self.config.save_recipes else None
        return evaluate(node, self.x[split], cache)

    def verify(self, goal, node, fitted=None, *, approximate=False):
        if goal.exact_at is not None or node.units > self.config.max_units:
            return False
        result = self.engine.assess(goal, ((node, fitted, approximate),), self.score)
        if result is not None:
            self.engine.commit(goal, result)
        return goal.exact_at is not None

    def score(self, goal, hypothesis):
        node, fitted, approximate = hypothesis
        self.counts["verified_candidates"] += 1
        fitted = self.value(node, 0) if fitted is None else fitted
        exact = goal.requirement.matches(fitted)
        if fitted.dtype != goal.y[0].dtype or fitted.shape != goal.y[0].shape:
            raise ValueError("Candidate output disagrees with the target type")
        if not exact and not approximate:
            return None
        with self.phase("structural_scoring"):
            scored = self.value(node, 1)
            structural_error = error(scored, goal.y[1])
        with self.phase("validation"):
            validated = self.value(node, 2)
            validation_error = error(validated, goal.y[2])
        objective = (structural_error + validation_error) * .5 + .0001 * node.units
        if exact and structural_error == validation_error == 0.:
            exact_at = self.budget.cpu_elapsed()
        elif goal.current is None or objective < goal.current.anchor["objective"]:
            exact_at = None
        else:
            return None
        return Assessment(root=node, anchor={"objective": objective}, rank=objective, exact_at=exact_at)

    def admit(self, node, values, key=None, goals=None):
        self.counts["bank_candidates"] += 1
        kind = node.kind
        key = signature(values, kind) if key is None else key
        for goal in self.open(kind) if goals is None else goals:
            if key == goal.key:
                self.verify(goal, node, values)
        witness = None
        if self.config.alias_policy == "distinct":
            witness = (node.op, *(child.op if hasattr(child, "op") else child for child in node.args))
        elif self.config.alias_policy == "checked":
            witness = signature(evaluate(node, self.x[1][:8]), kind)
        self.bank.add(Entry(node, values, key, witness))

    def emit(self, op, operands, values, keys=None):
        goals = self.open(SIGNATURES[op][0])
        candidates = zip(operands, values, strict=True)
        if keys is None:
            for args, row in candidates:
                self.admit(term(op, *args), row, goals=goals)
        else:
            for (args, row), code in zip(candidates, keys, strict=True):
                self.admit(term(op, *args), row, int.from_bytes(code, "little"), goals)

    def atoms(self, need):
        x = self.x[0]
        if need in ("int", "bool"):
            for i in DOMAINS["position"]:
                self.admit(term("read", i), x[:, i])
            for v in DOMAINS["literal"]:
                self.admit(term("const", v), np.full(len(x), v, dtype=np.int32))
        if need == "int":
            for width in DOMAINS["width"]:
                for start in range(WIDTH - width + 1):
                    self.admit(term("sum_window", start, width),
                               x[:, start:start + width].sum(axis=1, dtype=np.int32))
        if need == "seq":
            source = term("input")
            self.admit(source, x)
            for offset in DOMAINS["offset"]:
                if offset:
                    self.admit(term("shift", source, offset), forward("shift", (x, offset), x))

    def grid(self, kinds, operations):
        atoms = [e for e in self.bank.entries("int") if e.expr.units == 2]
        if len(atoms) < 2:
            return
        a, b = np.triu_indices(len(atoms), 1)
        rows = np.stack([e.values for e in atoms])
        for op in operations:
            if self.expired() or not self.open(kinds):
                return
            i, j = (np.r_[a, b], np.r_[b, a]) if op in ("sub", "lt") else (a, b)
            values = forward(op, (rows[i], rows[j]), self.x[0])
            operands = ((atoms[u].expr, atoms[v].expr) for u, v in zip(i, j, strict=True))
            packed = np.packbits(values, axis=1, bitorder="little") if values.dtype == bool else None
            self.emit(op, operands, values, packed)

    def exact_goal(self, goal, entries=None):
        kind = goal.kind
        index = self.bank.keys[kind]
        entries = self.bank.entries(kind) if entries is None else entries
        target, key = goal.y[0], goal.key
        add, sub, absolute = (("add", "sub", "absdiff") if kind == "int"
                              else ("add_seq", "sub_seq", "absdiff_seq"))
        can_be_absolute = kind != "bool" and np.all((target >= 0) | (target == np.iinfo(np.int32).min))
        for i, entry in enumerate(entries):
            if i % 64 == 0 and self.expired():
                break
            a = entry.expr
            if a.units + 2 > self.config.max_units:
                continue
            if kind == "bool":
                if xor_partner(entry.key, (1 << len(target)) - 1) == key and self.verify(goal, term("not", a)):
                    return
                self.counts["inverse_anchors"] += 1
                for b in requirements.xor_matches(index, key, entry.key):
                    if self.verify(goal, term("xor", a, b.expr)):
                        return
                continue
            else:
                complement, left, right = exact_numeric_probes(target, entry.values)
                result = ((add, complement.tobytes()), (sub, left.tobytes()),
                          (None, right.tobytes()))
                if can_be_absolute:
                    result += ((absolute, left.tobytes()), (absolute, right.tobytes()))
            self.counts["inverse_anchors"] += 1
            for op, need in result:
                for b in index.get(need, ()):
                    proposal = term(op, a, b.expr) if op else term(sub, b.expr, a)
                    if self.verify(goal, proposal):
                        return

    def masked(self, goal):
        target = goal.y[0]
        entries = self.bank.entries(goal.kind)
        if goal.kind == "bool":
            full = (1 << len(target)) - 1
            for a in entries:
                if self.expired():
                    return
                for op, active, impossible in (("both", a.key, goal.key & ~a.key),
                                               ("either", full ^ a.key, a.key & ~goal.key)):
                    if not impossible:
                        for i, b in enumerate(entries, 1):
                            if ((b.key ^ goal.key) & active) == 0 and self.verify(goal, term(op, a.expr, b.expr)):
                                self.counts["masked_matches"] += i
                                return
                        self.counts["masked_matches"] += len(entries)
        elif goal.kind == "int":
            if not entries:
                return
            matrix = np.asarray([a.values for a in entries])
            eligible = np.flatnonzero((matrix >= target).all(axis=1))
            equal = np.packbits(matrix == target, axis=1, bitorder="little")
            equal_codes = [int.from_bytes(row, "little") for row in equal]
            full = (1 << len(target)) - 1
            for i in eligible:
                need = full ^ equal_codes[i]
                for count, j in enumerate(eligible, 1):
                    if equal_codes[j] & need == need and self.verify(
                            goal, term("minimum", entries[i].expr, entries[j].expr)):
                        self.counts["masked_matches"] += count
                        return
                self.counts["masked_matches"] += len(eligible)
            if max(map(int.bit_count, equal_codes), default=0) * 2 < len(target):
                self.counts["impossible_partitions"] += 1
                return
            for gate in self.bank.entries("bool"):
                if self.expired():
                    return
                yes, no = gate.key, full ^ gate.key
                if not yes or not no:
                    continue
                # A partial semantic requirement on each branch follows from its mask.
                # Pair a few local aliases and verify the entire candidate immediately.
                left, right = [], []
                for i, code in enumerate(equal_codes):
                    if code & yes == yes and len(left) < 3:
                        left.append(entries[i].expr)
                    if code & no == no and len(right) < 3:
                        right.append(entries[i].expr)
                    if len(left) == len(right) == 3:
                        break
                self.counts["gate_requirements"] += 2
                for a in left:
                    for b in right:
                        if self.verify(goal, term("select", gate.expr, a, b)):
                            return

    def packed_pairs(self, bank, goals):
        """Bulk XOR lookup for large dictionaries of up to 128 observations."""
        capacity = (self.bank.capacity - self.bank.bytes) // 112
        n = min(len(bank), int(np.sqrt(2 * max(0, capacity))) - 1)
        if n < 2 or self.expired():
            return
        bank = bank[:n]
        left, right = np.triu_indices(n, 1)
        size = np.asarray([entry.expr.units for entry in bank], dtype=np.int16)
        units = size[left] + size[right] + 1
        low = np.asarray([e.key & ((1 << 64) - 1) for e in bank], dtype=np.uint64)
        high = np.asarray([e.key >> 64 for e in bank], dtype=np.uint64)
        keys = np.empty(len(left), dtype=[("high", "<u8"), ("low", "<u8")])
        keys["low"] = low[left] ^ low[right]
        keys["high"] = high[left] ^ high[right]
        order, ranked = packed_index(keys, units)
        sorted_keys = keys[order] if ranked is None else ranked
        self.peak_bytes = max(self.peak_bytes, self.bank.bytes + len(left) * 112)
        self.counts["pair_candidates"] += len(left)
        self.counts["packed_batches"] += 1

        def recipe(i):
            return term("xor", bank[left[i]].expr, bank[right[i]].expr)

        required = np.empty_like(keys)
        for goal in goals:
            if self.expired():
                return
            required["low"] = keys["low"] ^ np.uint64(goal.key & ((1 << 64) - 1))
            required["high"] = keys["high"] ^ np.uint64(goal.key >> 64)
            probes = required if ranked is None else pair_codes(required)
            found = np.minimum(np.searchsorted(sorted_keys, probes), len(order) - 1)
            sibling = order[found]
            eligible = ((keys[sibling] == required) & (units + units[sibling] + 1 <= self.config.max_units)
                        & (sibling > np.arange(len(sibling))))
            self.counts["pair_probes"] += len(required)
            for i in np.flatnonzero(eligible):
                if self.expired():
                    return
                node = term("xor", recipe(i), recipe(sibling[i]))
                if self.verify(goal, node):
                    self.counts["deep_solutions"] += 1
                    break

    def pairs(self, kind):
        bank = sorted(self.bank.entries(kind), key=lambda e: e.expr.units)
        goals = self.open(kind)
        if not goals or len(bank) < 2:
            return
        is_bool = kind == "bool"
        if (is_bool and self.config.fast_pairs and len(bank) >= 320 and len(self.x[0]) <= 128
                and max(e.expr.units for e in bank) <= 5):
            self.packed_pairs(bank, goals)
            if all(g.exact_at is not None for g in goals) or self.expired():
                return
        add, sub = ("xor", None) if is_bool else (("add", "sub") if kind == "int" else ("add_seq", "sub_seq"))
        xor = int.__xor__
        output_shape = bank[0].values.shape
        weights = np.random.default_rng(11807).integers(0, 2**32, size=(2, np.prod(output_shape)),
                                                         dtype=np.uint32) if not is_bool else None

        def code(a):
            if is_bool:
                return pack(a)
            low, high = weights @ a.reshape(-1).view(np.uint32)
            return int(low) | (int(high) << 64)

        codes = [e.key if is_bool else code(e.values) for e in bank]
        targets = [g.key if is_bool else code(g.y[0]) for g in goals]
        # Recipes contain index pairs and a root operation. Materialize an AST only on a hit.
        pool = {}
        ceiling = max(0, int(self.config.workspace_mib * 2**20 - self.bank.bytes) // 176)
        if ceiling < len(codes):
            return

        def base(recipe):
            a, b, op, _ = recipe
            return bank[a].expr if op is None else term(op, bank[a].expr, bank[b].expr)

        unsolved = len(goals)

        def visit(key, recipe):
            nonlocal unsolved
            if key in pool and pool[key][-1] <= recipe[-1]:
                return
            for goal, target in zip(goals, targets, strict=True):
                if goal.exact_at is not None:
                    continue
                if target == key and self.verify(goal, base(recipe)):
                    unsolved -= 1
                    continue
                need = ((xor(target, key), add, False),) if is_bool else (
                    (minus(target, key), add, False), (minus(key, target), sub, False),
                    (plus(target, key), sub, True))
                self.counts["pair_probes"] += len(need)
                for other, op, reverse in need:
                    match = pool.get(other)
                    if match is None or recipe[-1] + match[-1] + 1 > self.config.max_units:
                        continue
                    a, b = base(recipe), base(match)
                    node = term(op, b, a) if reverse else term(op, a, b)
                    if self.verify(goal, node):
                        unsolved -= 1
                        self.counts["deep_solutions"] += 1
                        break
            if len(pool) < ceiling:
                pool[key] = recipe

        for i, key in enumerate(codes):
            visit(key, (i, -1, None, bank[i].expr.units))
        if not unsolved:
            return
        for count, (i, j) in enumerate(combinations(range(len(bank)), 2)):
            if (count % 128 == 0 and self.expired()) or len(pool) >= ceiling:
                break
            units = bank[i].expr.units + bank[j].expr.units + 1
            if units >= self.config.max_units:
                continue
            a, b = codes[i], codes[j]
            # XOR and the modulo-int32 signature are homomorphisms, so the
            # pair's fingerprint needs no materialized outputs.
            key = a ^ b if is_bool else plus(a, b)
            visit(key, (i, j, add, units))
            self.counts["pair_candidates"] += 1
            if not is_bool:
                visit(minus(a, b), (i, j, sub, units))
                visit(minus(b, a), (j, i, sub, units))
                self.counts["pair_candidates"] += 2
            if not unsolved:
                break
        self.peak_bytes = max(self.peak_bytes, self.bank.bytes + len(pool) * 176)

    def fallback(self, goal):
        entries = self.bank.entries(goal.kind)
        if not entries:
            return
        def shortlist(entry):
            return error(entry.values, goal.y[0]) + .0001 * entry.expr.units
        best = sorted(entries, key=shortlist)[:4]
        for entry in best:
            self.verify(goal, entry.expr, entry.values, approximate=True)

    def _each_open(self, operation):
        for goal in self.open():
            operation(goal)

    def _reevaluate_library(self):
        for node, _ in self.state.language.items():
            if self.expired() or not self.open():
                break
            if (node.kind == "seq") != (self.kind == "seq") or node.kind not in ("int", "bool", "seq"):
                continue
            # Exact construction keeps its grammar when the library also
            # holds learned image projections or statistical programs.
            if any(part.op not in EXACT_OPERATIONS for part in subterms(node)):
                continue
            self.counts["library_reevaluations"] += 1
            self.admit(node, self.value(node, 0))
        if self.config.ordering == "unified" and self.bank.keys[self.kind]:
            self._each_open(self.exact_goal)

    def _build_bank(self):
        if self.kind == "bool":
            self.grid("bool", ("lt", "equal"))
        elif self.kind == "int":
            self.grid("int", ("add", "sub", "minimum", "absdiff"))

    def _investigation(self, name, operation, *args):
        def observe(_item, _iteration):
            with self.phase(name):
                operation(*args)
            self.pending = next(self.schedule, None)
        return name, Investigation(observe, revision=observe)

    def _investigations(self):
        phase = self._investigation
        yield phase("library_reevaluation", self._reevaluate_library)
        yield phase("primitive_initialization", self.atoms, self.kind)
        if self.kind != "bool" and self.config.ordering == "unified":
            yield phase("exact_requirements", self._each_open, self.exact_goal)
        yield phase("expression_bank", self._build_bank)
        yield phase("exact_requirements", self._each_open, self.exact_goal)
        if self.kind == "int":
            yield phase("predicate_bank", self.grid, "int", ("lt", "equal"))
        yield phase("masked_requirements", self._each_open, self.masked)
        yield phase("memoized_composition", self.pairs, self.kind)
        yield phase("fallback", self._each_open, self.fallback)

    def prepare(self, _iteration):
        return None if self.open() else "verified"

    def offers(self, offer):
        expired = self.expired()
        # Other phases enforce their deadlines internally or supply the fallback.
        if expired and self.pending is not None and self.pending[0] == "memoized_composition":
            offer("memoized_composition")
            self.pending = next(self.schedule)
        if self.pending is not None:
            offer(*self.pending)

    def finish(self, _engine, _reason):
        self.pending = self.schedule = None
        library = self.state.language
        rows = []
        with self.phase("library_maintenance"):
            for goal in self.state.goals:
                node = goal.current.root if goal.current is not None else None
                exact = goal.exact_at is not None
                reuse = self.engine.retain(goal)
                rows.append({"program": to_data(node) if node else None,
                             "fit_validation_exact": exact, "units": node.units if node else None,
                             "nodes": len(subterms(node)) if node else None,
                             "stop": "verified" if exact else "bounded search",
                             "reused": reuse, "library_terms": len(library),
                             "library_units": sum(expr.units for expr, _ in library.items()),
                             "t_exact": goal.exact_at})
        self.counts["representative_replacements"] = self.bank.replaced
        return rows, {"cpu": self.budget.cpu_elapsed(), "wall": self.budget.elapsed(),
                      "counts": dict(self.counts), "phases": dict(self.phases),
                      "index_bytes": max(self.peak_bytes, self.bank.bytes)}


def error(a, b):
    if a.dtype == bool:
        return float(np.count_nonzero(a != b) / a.size)
    return float(np.abs(a.astype(np.int64) - b.astype(np.int64)).mean())


def learn(x, targets, kinds, library, config=Config(), *, seconds=None, wall_seconds=None, task=None):
    """Learn from three training-side splits, with a shared index for concurrent roots."""
    limit = config.seconds if seconds is None else seconds
    return train(Task(x, targets, kinds, library, "exact", Budget(wall_seconds, limit), task), config=config)


def learn_approx(*args, **kwargs):
    """Fit a statistical requirement with the shared expression and library substrate."""
    from .approximate import learn_approx as solve

    return solve(*args, **kwargs)
