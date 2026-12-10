"""Aligned semantic signatures and bounded reuse of partition-local behavior."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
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

    @property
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

    def value(self, node, *, native_subtrees=True):
        if native_subtrees and node.op in ("choose", "combine") and node.units >= 256:
            found = self.get(node)
            if found is not None:
                return found
            self.parent.stats["native_subtree_executions"] += 1
            self.parent.stats["native_subtree_rows"] += len(self.parent.x) if self.rows is None else len(self.rows)
            values = native.compile_native(node).run(self.x)
            self.parent._store(self.key(node), values, values.nbytes + len(self.row_key or b""))
            return values
        return evaluate(node, self.x, self)

    def signature(self, node):
        self.parent.stats["signatures_requested"] += 1
        scope = ObservationScope(self.parent._identity, self.parent._domain, self.row_key)
        return SemanticSignature(node, scope, self.value(node))


class Partition:
    """One fixed observation array, with immutable expression cache keys."""

    def __init__(self, x, capacity=12 * 1024**2):
        self.x = x
        self._identity = object()
        self._domain = x.shape[1:], x.dtype.str
        self._rows = np.arange(len(x), dtype=np.intp)
        self._full = _Scope(self, None)
        self.capacity = capacity
        self.cache = OrderedDict()
        self.keys = {}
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
            output = native.compile_native(node).run(self.x)
        self.current = output
        self.current_root = node
        self.current_cost = None
        self._current_calibration = None
        self.record_payload()
        return output

    def _profile(self, node, plan, reuse, calibration=None):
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
        output, cost = self._profile(node, plan, reuse, calibration)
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

    def changed(self, root, path, replacement):
        """Return the proposed root output, or None for an unsupported context."""
        if self.current_root != root:
            return None
        rows = self.path_rows(root, path)
        node = root
        additive = False
        for pos, slot in enumerate(path):
            if node.op == "choose" and slot == 0 and pos == len(path) - 1:
                return self.reroute(node, replacement, rows, additive)
            if node.op == "combine" and node.kind in ("scores", "real"):
                additive = True
            elif node.op not in ("choose", "select") or slot not in (1, 2):
                return None
            node = node.args[slot]
        self.stats["changed_rows"] += len(self.x) if rows is None else len(rows)
        if root.kind in ("scores", "real"):
            if replacement.op == "combine" and replacement.args[0] == node:
                delta = self.value(replacement.args[1], rows)
            elif node.op == "combine" and replacement in node.args:
                sibling = node.args[1] if replacement == node.args[0] else node.args[0]
                delta = -self.value(sibling, rows)
            elif additive:
                delta = self.value(replacement, rows) - self.value(node, rows)
            else:
                return self.update(self.value(replacement, rows), rows, False)
            return self.update(delta, rows, True)
        return self.update(self.value(replacement, rows), rows, False)

    def update(self, values, rows, additive):
        if rows is None:
            return self.current + values if additive else values
        result = self.current.copy()
        result[rows] = result[rows] + values if additive else values
        return result

    def reroute(self, node, replacement, rows, additive):
        old = self.value(node.args[0], rows)
        new = self.value(replacement, rows)
        result = self.current.copy()
        for new_value, branch in ((True, 1), (False, 2)):
            switched = np.flatnonzero((old != new) & (new == new_value))
            if not len(switched):
                continue
            switched = switched if rows is None else rows[switched]
            values = self.value(node.args[branch], switched)
            if additive:
                values = self.current[switched] + values - self.value(node.args[3 - branch], switched)
            result[switched] = values
            self.stats["rerouted_rows"] += len(switched)
        return result

    def comparisons(self, node):
        if node not in self.keys:
            _, edges = node.args
            depths = np.empty(len(edges) + 1, np.int16)
            pending = [(0, len(edges), 0)]
            while pending:
                lo, hi, depth = pending.pop()
                if lo == hi:
                    depths[lo] = depth
                else:
                    middle = (lo + hi) // 2
                    pending.extend(((lo, middle, depth + 1), (middle + 1, hi, depth + 1)))
            if len(self.keys) >= 512:
                self.keys.clear()
            self.keys[node] = float(np.mean(depths[self.value(node)]))
        else:
            self.stats["key_cost_hits"] += 1
        return self.keys[node]

    def estimated_cost(self, node, plan):
        """Exact work charges for a static plan. Dynamic instructions use native profiling."""
        ops, dst, a, b, c, d = plan.instructions.T
        unsupported = (native.JUMP, native.JUMP_FALSE, native.KNOWN,
                       native.SUM, native.MEAN, native.COUNT, native.MIN, native.MAX, native.SUM_WINDOW)
        if plan.dynamic_width or any(n in unsupported for n in set(ops)):
            return None
        costs = native._costs
        width = np.maximum(plan.widths[dst] - 1, 0)
        total = costs[native.BASE_INDEX] + costs[ops].sum() + costs[native.WIDTH_INDEX] * width.sum()
        rect = ops == native.RECT
        total += costs[native.AREA_INDEX] * np.dot(c[rect] - a[rect], d[rect] - b[rect])
        if node.kind == "scores":
            total += costs[native.SOFTMAX_INDEX] * node.width
        if (ops == native.KEY).any():
            total += costs[native.BINS_INDEX] * sum(self.comparisons(k) for k in subterms(node) if k.op == "key")
        return float(total)

    def _static_path(self, root, path):
        for slot in path:
            if root.op not in ("combine", "add", "sub", "mul", "affine", "real"):
                return False
            root = root.args[slot]
        return True

    def measure(self, root, path, replacement, candidate, *, plan=None, report_reference=False,
                reuse=True, consequential=False):
        """Measure the frozen candidate using its prepared plan when supplied."""
        if plan is None:
            plan = native.compile_native(candidate)
            self.stats["prepared_plans"] += 1
        else:
            self.stats["reused_plans"] += 1
        # The static path replays the original floating-point operation order.
        # Dynamic execution costs still require the authoritative native path.
        static = (reuse and not consequential and self.current_root == root and len(self.x)
                  and self.x.dtype in (np.dtype(np.uint8), np.dtype(np.int32))
                  and self._static_path(root, path))
        estimated_us = self.estimated_cost(candidate, plan) if static else None
        full = estimated_us is None
        if full:
            self.stats["full_fallbacks"] += 1
            self.stats["full_fallback_rows"] += len(self.x)
            output, estimated_us = self._profile(candidate, plan, reuse)
        else:
            output = self._full.value(candidate, native_subtrees=False)
            self.stats["incremental_candidates"] += 1
            self.stats["static_replay_rows"] += len(self.x)
        result = output, plan.size_bytes, estimated_us
        return (*result, full) if report_reference else result

    def report(self):
        return dict(self.stats, peak_payload_bytes=self.peak, cached_key_summaries=len(self.keys))
