"""Byte-bounded storage for reproducible execution results."""

from collections import Counter, OrderedDict
from collections.abc import Sequence
from sys import getsizeof
from weakref import ref

from .representation import Behavior


def buffers(value):
    """Report backing allocations rather than charging every view of an array."""
    if isinstance(value, tuple):
        for part in value:
            yield from buffers(part)
        return
    owner = value
    while True:
        if isinstance(owner, memoryview):
            owner = owner.obj
        elif getattr(owner, "base", None) is not None:
            owner = owner.base
        else:
            break
    size = getattr(owner, "nbytes", None)
    if size is None:
        try:
            size = memoryview(owner).nbytes
        except TypeError:
            size = getsizeof(owner)
    yield id(owner), size


class PayloadCache:
    """One allowance across partitions and scopes. Eviction removes only payloads."""
    def __init__(self, capacity, storage):
        if capacity < 0:
            raise ValueError("Cache capacity must be nonnegative")
        self.capacity = capacity
        self.storage = storage
        self.entries = OrderedDict()
        self.references = Counter()
        self.protected = set()
        self.evicted = set()
        self.bytes = self.peak = self.insertions = self.evictions = self.recomputed = self.recomputed_bytes = 0

    def store(self, scope, term, behavior):
        if scope.get(term) is behavior:
            return
        allocations = dict(self.storage(behavior))
        if sum(allocations.values()) > self.capacity:
            return
        key = id(scope), term
        if term in scope:
            self._remove(key)
        if key in self.evicted:
            self.evicted.remove(key)
            self.recomputed += 1
            self.recomputed_bytes += sum(allocations.values())
        self.insertions += 1
        self.entries[key] = scope, allocations
        dict.__setitem__(scope, term, behavior)
        for owner, size in allocations.items():
            if not self.references[owner]:
                self.bytes += size
            self.references[owner] += 1
        while self.bytes > self.capacity:
            oldest = next((item for item, (owner, _) in self.entries.items()
                           if (owner.source, owner.scope, item[1]) not in self.protected), key)
            self._remove(oldest)
            self.evicted.add(oldest)
            self.evictions += 1
        self.peak = max(self.peak, self.bytes)

    def _remove(self, key):
        scope, allocations = self.entries.pop(key)
        dict.__delitem__(scope, key[1])
        for owner, size in allocations.items():
            self.references[owner] -= 1
            if not self.references[owner]:
                del self.references[owner]
                self.bytes -= size

    def clear(self):
        for scope, _ in self.entries.values():
            dict.clear(scope)
        self.entries.clear()
        self.references.clear()
        self.protected.clear()
        self.evicted.clear()
        self.bytes = 0

    def report(self):
        return {name: getattr(self, name) for name in
                ("capacity", "bytes", "peak", "insertions", "evictions", "recomputed", "recomputed_bytes")} | {
                    "entries": len(self.entries), "allocations": len(self.references)}


class ScopePayloads(dict):
    __slots__ = ("cache", "source", "scope")

    def __init__(self, cache, source, scope):
        self.cache, self.source, self.scope = cache, source, scope

    def __setitem__(self, key, behavior):
        self.cache.store(self, key, behavior)

    def get(self, key):
        result = dict.get(self, key)
        if result is not None and self.cache.evictions:
            self.cache.entries.move_to_end((id(self), key))
        return result


class SourcePayloads(dict):
    __slots__ = ("cache", "source")

    def __init__(self, cache, source):
        super().__init__()
        self.cache, self.source = cache, source

    def setdefault(self, scope, default=None):
        if scope not in self:
            self[scope] = ScopePayloads(self.cache, self.source, scope)
        return self[scope]


class BehaviorReference(Behavior):
    """A scoped observation that can read its payload again after eviction."""

    __slots__ = ("_load", "_recent")

    def __init__(self, structure, scope, load, recent):
        object.__setattr__(self, "structure", structure)
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "_load", load)
        object.__setattr__(self, "_recent", ref(recent))

    @property
    def values(self):
        current = self._recent()
        if current is None:
            current = self._load()
            object.__setattr__(self, "_recent", ref(current))
        return current.values


class LazyEvidence(Sequence):
    """Take an ordered snapshot of references only when a method reads evidence."""

    __slots__ = ("load", "snapshot")

    def __init__(self, load):
        self.load = load
        self.snapshot = None

    def _records(self):
        if self.snapshot is None:
            self.snapshot = self.load()
            self.load = None
        return self.snapshot

    def __iter__(self):
        return iter(self._records())

    def __len__(self):
        return len(self._records())

    def __getitem__(self, index):
        return self._records()[index]
