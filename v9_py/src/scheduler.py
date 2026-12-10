"""Learning expenditure and investigation scheduling contracts only.

No default scheduler, priority equation, work quantum or historical constant.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

from .representation import Investigation


@dataclass(frozen=True, slots=True)
class Budget:
    wall: float | None = None
    cpu: float | None = None
    work: int | None = None  # Work metric is declared by the eventual implementation.


class RunBudget:
    """Account for actual learning expenditure, independently of deployment cost."""
    def __init__(self, limits: Budget):
        raise NotImplementedError

    def elapsed(self) -> float:
        raise NotImplementedError

    def cpu_elapsed(self) -> float:
        raise NotImplementedError

    def available(self) -> bool:
        raise NotImplementedError


@dataclass(slots=True)
class Opportunity:
    key: Hashable
    investigation: Investigation
    # The evidence used for priority and the meaning of service history remain open.


class Agenda:
    """Maintain investigation identities and their availability, not priority policy."""
    def refresh(self, offers: Iterable[tuple[Hashable, Investigation]]) -> None:
        raise NotImplementedError

    def eligible(self) -> tuple[Opportunity, ...]:
        raise NotImplementedError

    def finish(self, item: Opportunity, *, revision: Hashable | None,
               gain: float | None, status: str) -> None:
        """Record a service outcome without prescribing a feedback formula."""
        raise NotImplementedError
