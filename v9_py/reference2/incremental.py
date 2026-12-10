"""Aligned semantic signatures and bounded reuse of partition-local behavior."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import cached_property
from hashlib import blake2b

import numpy as np

from . import native
from .representation import evaluate, subterms


@dataclass(frozen=True, slots=True)
class ObservationScope:
    """A fixed input domain and the ordered row identities in a particular route."""

    partition: object
    domain: tuple
    ordered_rows: bytes | None


@dataclass(frozen=True, slots=True, eq=False)
class SemanticSignature:
    """A structural identity and its aligned finite behavior, with no array copy."""

    node: object
    observations: ObservationScope
    values: np.ndarray

    def same_observations(self, other):
        return self.observations == other.observations

    def aligned(self, other):
        if not self.same_observations(other):
            raise ValueError("Semantic signatures refer to different ordered observations")
        return self.values, other.values

    def observationally_equal(self, other):
        here, there = self.aligned(other)
        return self.node.kind == other.node.kind and np.array_equal(here, there)

    def fingerprint(self):
        """Digest contiguous behavior in this scope, packing Boolean bits big-endian."""
        packed = np.packbits(self.values) if self.node.kind == "bool" else self.values
        content = np.ascontiguousarray(packed).view(np.uint8)
        return self.node.kind, self.values.shape, self.values.dtype.str, blake2b(content, digest_size=16).digest()


@dataclass(frozen=True, slots=True)
class _Profile:
    values: np.ndarray
    cost: float
    calibration: bytes


class _Scope:
    """A routed view over a Partition, backed by its one shared LRU."""

    def __init__(self, parent, rows):
        self.parent = parent
        self.rows = rows
        self.row_key = None if rows is None else rows.tobytes()
        self.observations = ObservationScope(parent._identity, parent._domain, self.row_key)

    @cached_property
    def x(self):
        return self.parent.x if self.rows is None else self.parent.x[self.rows]

    def key(self, key):
        return key if self.row_key is None else (self.row_key, key)

    def get(self, node):
        item = self.parent._cached(self.key(node))
        if item is None:
            return None
        result = item[0]
        return result.values if isinstance(result, _Profile) else result

    def __setitem__(self, node, result):
        self.parent._store(self.key(node), result, result.nbytes + len(self.row_key or b""))
        self.parent.stats["semantic_node_rows"] += len(result)

    def scope(self, selector):
        rows = self.parent._rows[selector] if self.rows is None else self.rows[selector]
        return _Scope(self.parent, rows)

    def memo(self, key, compute):
        def with_scope():
            result, payload = compute()
            return result, payload + len(self.row_key or b"")

        return self.parent.memo(self.key(key), with_scope)

    def value(self, node):
        if node.op in ("choose", "combine") and node.units >= 256:
            found = self.get(node)
            if found is not None:
                return found
            self.parent.stats["native_subtree_executions"] += 1
            self.parent.stats["native_subtree_rows"] += len(self.parent.x) if self.rows is None else len(self.rows)
            values = self.parent.plan(node).run(self.x)
            self.parent._store(self.key(node), values, values.nbytes + len(self.row_key or b""))
            return values
        return evaluate(node, self.x, self)

    def signature(self, node):
        self.parent.stats["signatures_requested"] += 1
        return SemanticSignature(node, self.observations, self.value(node))


class Partition:
    """One fixed observation array, with immutable expression cache keys."""

    def __init__(self, x, capacity=12 * 1024**2, *, plan=native.compile_native):
        self.x = x
        self.plan = plan
        self._identity = object()
        self._domain = x.shape[1:], x.dtype.str
        self._rows = np.arange(len(x), dtype=np.intp)
        self._full = _Scope(self, None)
        self.capacity = capacity
        self.cache = OrderedDict()
        self.payload = 0
        self.peak = 0
        self.stats = Counter()
        self.current = None
        self.current_root = None
        self.current_cost = None
        self._current_calibration = None

    def _cached(self, key):
        item = self.cache.get(key)
        if item is not None:
            self.stats["cache_hits"] += 1
            self.cache.move_to_end(key)
        else:
            self.stats["cache_misses"] += 1
        return item

    def _store(self, key, result, payload):
        if payload <= self.capacity:
            prior = self.cache.pop(key, None)
            if prior is not None:
                self.payload -= prior[1]
            while len(self.cache) >= 1024 or self.payload + payload > self.capacity:
                _, (_, removed) = self.cache.popitem(last=False)
                self.payload -= removed
                self.stats["evictions"] += 1
            self.cache[key] = result, payload
            self.payload += payload
            self.record_payload()

    def memo(self, key, compute):
        item = self._cached(key)
        if item is not None:
            return item[0]
        result, payload = compute()
        self._store(key, result, payload)
        return result

    def scope(self, rows):
        if rows is None:
            return self._full
        selected = self._rows[rows]
        if selected.ndim != 1:
            raise ValueError("A semantic scope requires an ordered selector of rows")
        return _Scope(self, selected)

    def value(self, node, rows=None):
        return self.scope(rows).value(node)

    def signature(self, node, rows=None):
        return self.scope(rows).signature(node)

    def record_payload(self):
        self.peak = max(self.peak, self.payload + (0 if self.current is None else self.current.nbytes))

    def reset(self, node, output=None):
        if output is None:
            self.stats["full_incumbent_executions"] += 1
            self.stats["full_incumbent_rows"] += len(self.x)
            self.stats["full_incumbent_node_rows_upper_bound"] += len(self.x) * len(subterms(node))
            output = self.plan(node).run(self.x)
        self.current = output
        self.current_root = node
        self.current_cost = None
        self._current_calibration = None
        self.record_payload()
        return output

    def profile(self, node, plan, reuse, calibration=None):
        if reuse:
            calibration = native._costs.tobytes() if calibration is None else calibration
            item = self._cached(node)
            if item is not None and isinstance(item[0], _Profile) and item[0].calibration == calibration:
                self.stats["native_profile_cache_hits"] += 1
                return item[0].values, item[0].cost
        output, cost = plan.run(self.x, profile=True)
        self.stats["native_profile_executions"] += 1
        self.stats["native_profile_rows"] += len(self.x)
        self.stats["native_node_rows_upper_bound"] += len(self.x) * len(subterms(node))
        if reuse:
            self._store(node, _Profile(output, cost, calibration), output.nbytes + len(calibration) + 8)
        return output, cost

    def reference(self, node, *, plan, reuse=True):
        """Select an exact native anchor for the current ordered observation block."""
        calibration = native._costs.tobytes()
        if self.current_root == node and self._current_calibration == calibration:
            self.stats["current_anchor_hits"] += 1
            return self.current, self.current_cost
        output, cost = self.profile(node, plan, reuse, calibration)
        self.reset(node, output)
        self.current_cost, self._current_calibration = cost, calibration
        return output, cost

    def path_rows(self, node, path):
        """Return a local row index, or None for the complete partition."""
        rows = None
        for slot in path:
            if node.op in ("choose", "select") and slot in (1, 2):
                mask = self.value(node.args[0], rows)
                mask = mask if slot == 1 else ~mask
                rows = np.flatnonzero(mask) if rows is None else rows[mask]
            node = node.args[slot]
        return rows

    def report(self):
        return dict(self.stats, peak_payload_bytes=self.peak)
