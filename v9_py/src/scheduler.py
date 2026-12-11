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
    cache_bytes: int = 512 * 1024**2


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
    services: int = 0
    last_service: int = -1
    expenditure: int = 0
    cpu_seconds: float = 0.
    benefit: float = 0.


class Agenda:
    """Maintain investigation identities and their availability, not priority policy."""
    def __init__(self):
        self.entries: dict[Hashable, Opportunity] = {}
        self.services = 0
        self.offered = ()

    def refresh(self, offers: Iterable[tuple[Hashable, Investigation]]) -> None:
        offered = []
        for key, investigation in offers:
            item = self.entries.get(key)
            if item is None:
                item = self.entries[key] = Opportunity(key, investigation)
            else:
                if item.investigation.revision != investigation.revision:
                    item.resolved = False
                item.investigation = investigation
            offered.append(item)
        self.offered = tuple(offered)

    def eligible(self) -> tuple[Opportunity, ...]:
        return tuple(item for item in self.offered if not item.resolved)

    def finish(self, item: Opportunity, *, revision: Hashable | None,
               gain: float | None, status: str, expenditure: int = 1, cpu_seconds: float = 0.,
               gain_source: Opportunity | None = None) -> None:
        """Record a service outcome without prescribing a feedback formula."""
        if status not in ("pending", "exhausted"):
            raise ValueError("Unknown service outcome")
        item.gain = gain
        item.expenditure += expenditure
        item.cpu_seconds += cpu_seconds
        if gain is not None:
            source = item if gain_source is None else gain_source
            source.benefit += max(0., gain)
        item.services += 1
        item.last_service = self.services
        self.services += 1
        if status == "exhausted" and item.investigation.revision == revision:
            item.resolved = True
