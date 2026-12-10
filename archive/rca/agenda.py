"""One process-CPU priority queue for bounded developmental investigations."""

from collections import Counter, deque
from dataclasses import dataclass
from statistics import median


@dataclass(slots=True)
class Opportunity:
    key: tuple
    kind: str
    target: object
    revision: object
    last: float
    gain: float
    cost: float
    runs: int = 0
    misses: int = 0
    exhausted: bool = False


class Agenda:
    """Stable keys retain service history independently of contextual revisions."""

    def __init__(self, capacity=48):
        self.capacity = capacity
        self.entries = {}
        self.cost = .006
        self.recent = deque(maxlen=31)
        self.waits = deque(maxlen=2048)
        self.maximum_wait = 0.
        self.counts = Counter()
        self.trace = []

    def add(self, key, kind, target, now, *, revision=None, expected=None):
        current = self.entries.get(key)
        if current is not None:
            if current.revision != revision:
                if current.exhausted:
                    current.exhausted, current.misses = False, 0
                    self.counts[kind + "_reactivated"] += 1
                current.revision = revision
            current.target = target
            return current
        if len(self.entries) >= self.capacity:
            removable = next((k for k, item in self.entries.items() if item.exhausted), None)
            if removable is None:
                self.counts[kind + "_capacity_rejections"] += 1
                return None
            self.remove(removable)
        gain = self.cost * (.5 * (median(self.recent) if self.recent else 1.) if expected is None else expected)
        current = Opportunity(key, kind, target, revision, now, gain, self.cost)
        self.entries[key] = current
        self.counts[kind + "_created"] += 1
        return current

    def remove(self, key):
        item = self.entries.pop(key, None)
        if item is not None:
            self.counts[item.kind + ("_removed" if item.runs else "_unserved_removed")] += 1
        return item

    def choose(self, now):
        eligible = [item for item in self.entries.values() if not item.exhausted]
        if not eligible:
            return None
        scale = max(.001, median(self.recent)) if self.recent else 1.
        cycle = max(.035, self.cost * max(4, min(len(eligible), 16)))

        def priority(item):
            utility = item.gain / (item.cost + 1e-8)
            return utility / (utility + scale) + (now - item.last) / cycle

        return max(eligible, key=priority)

    def finish(self, item, started, ended, gain=0., status="promising", *, credit=0.):
        elapsed = max(1e-8, ended - started)
        wait = max(0., started - item.last)
        self.waits.append(wait)
        self.maximum_wait = max(self.maximum_wait, wait)
        item.runs += 1
        item.misses = item.misses + 1 if gain <= 0 else 0
        item.last = ended
        item.gain = .75 * item.gain + max(0., gain, credit)
        item.cost = .75 * item.cost + elapsed
        self.cost = .9 * self.cost + .1 * elapsed
        if gain > 0:
            self.recent.append(gain / elapsed)
        self.counts[item.kind + "_serviced"] += 1
        self.counts[item.kind + "_" + status] += 1
        if status in ("resolved", "exhausted"):
            item.exhausted = True
        if len(self.trace) < 3000 or item.kind == "acquired":
            if len(self.trace) < 5000:
                self.trace.append({"key": tuple(k for k in item.key if isinstance(k, (str, int))),
                                   "kind": item.kind, "cpu": elapsed,
                                   "at": ended, "wait": wait, "gain": gain, "status": status})
        if status == "invalid":
            self.remove(item.key)

    def credit(self, key, gain):
        item = self.entries.get(key)
        if item is not None and gain > 0:
            item.gain += gain

    def summary(self):
        return {"counts": dict(self.counts), "max_wait_seconds": self.maximum_wait,
                "median_recent_wait_seconds": median(self.waits) if self.waits else 0.,
                "typical_work_seconds": self.cost,
                "unserved_eligible": sum(not item.runs and not item.exhausted for item in self.entries.values()),
                "active_at_end": sum(not item.exhausted for item in self.entries.values()),
                "retained_entries": len(self.entries), "trace": self.trace}
