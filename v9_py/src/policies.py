"""General RCA learning decisions; these are internal, not domain plugins."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

from .representation import Assessment, Discovery, Investigation, ObservationScope

if TYPE_CHECKING:
    from .workflow import LearningState, Task
    from .scheduler import Opportunity


class LearningPolicies:
    """Declare domain-independent policy questions without choosing algorithms.

    The agenda allocates work. These hooks define the other decisions RCA owns;
    primitive capabilities cannot replace the learning lifecycle.
    """

    def investigations(self, state: LearningState, task: Task) -> Iterable[tuple[Hashable, Investigation]]:
        """Identify and prioritize useful opportunities from P, L and E."""
        raise NotImplementedError

    def select_investigation(self, state: LearningState, task: Task,
                             opportunities: tuple[Opportunity, ...]) -> Opportunity | None:
        """Allocate expenditure; no priority equation, reservation or fairness mechanism chosen."""
        raise NotImplementedError

    def observation_scope(self, investigation: Investigation, state: LearningState,
                          available: tuple[ObservationScope, ...]) -> ObservationScope:
        """Choose evidence to acquire without confusing fitting and verification scopes."""
        raise NotImplementedError

    def continue_investigation(self, investigation: Investigation, state: LearningState,
                               discoveries: tuple[Discovery, ...]) -> bool:
        """Decide whether further expenditure is justified by current evidence."""
        raise NotImplementedError

    def select_program_change(self, state: LearningState,
                              assessments: tuple[Assessment, ...]) -> Assessment | None:
        """Choose a verified R/C proposal; commitment is owned by the engine."""
        raise NotImplementedError

    def admit_definition(self, state: LearningState, assessment: Assessment) -> bool:
        """Judge abstraction utility after witness reconstruction is verified."""
        raise NotImplementedError

    def retained_definitions(self, state: LearningState) -> tuple[str, ...]:
        """Choose acquired definitions to keep available for future construction."""
        raise NotImplementedError

    def should_stop(self, state: LearningState, task: Task) -> bool:
        """Use objective satisfaction and evidence to decide whether to stop."""
        raise NotImplementedError
