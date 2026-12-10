"""Learning expenditure and investigation availability."""
from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from time import perf_counter, process_time

from .representation import Investigation


@dataclass(frozen=True, slots=True)
class Budget:
    wall: float | None = None
    cpu: float | None = None
    work: int | None = None  # Completed investigation services.


class RunBudget:
    """Account for actual learning expenditure, independently of deployment cost."""
    def __init__(self, limits: Budget):
        self.limits = limits
        self.started_wall = perf_counter()
        self.started_cpu = process_time()
        self.services = 0

    def elapsed(self) -> float:
        return perf_counter() - self.started_wall

    def cpu_elapsed(self) -> float:
        return process_time() - self.started_cpu

    def available(self) -> bool:
        limits = self.limits
        return ((limits.wall is None or self.elapsed() < limits.wall)
                and (limits.cpu is None or self.cpu_elapsed() < limits.cpu)
                and (limits.work is None or self.services < limits.work))


@dataclass(slots=True)
class Opportunity:
    key: Hashable
    investigation: Investigation
    resolved: bool = False
    gain: float | None = None


class Agenda:
    """Maintain investigation identities and their availability, not priority policy."""
    def __init__(self):
        self.entries: dict[Hashable, Opportunity] = {}

    def refresh(self, offers: Iterable[tuple[Hashable, Investigation]]) -> None:
        refreshed = {}
        for key, investigation in offers:
            item = self.entries.get(key)
            if item is None:
                item = Opportunity(key, investigation)
            else:
                if item.investigation.revision != investigation.revision:
                    item.resolved = False
                item.investigation = investigation
            refreshed[key] = item
        self.entries = refreshed

    def eligible(self) -> tuple[Opportunity, ...]:
        return tuple(item for item in self.entries.values() if not item.resolved)

    def finish(self, item: Opportunity, *, revision: Hashable | None,
               gain: float | None, status: str) -> None:
        """Record a service outcome without prescribing a feedback formula."""
        item.gain = gain
        if status == "resolved" and item.investigation.revision == revision:
            item.resolved = True
