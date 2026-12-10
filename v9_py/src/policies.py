"""General RCA learning decisions; these are internal, not domain plugins."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

from .representation import Assessment, Context, Investigation, ObservationScope

if TYPE_CHECKING:
    from .workflow import LearningState, Task
    from .scheduler import Opportunity


class LearningPolicies:
    """RCA decisions for the initial typed construction pass."""

    def investigations(self, state: LearningState, task: Task) -> Iterable[tuple[Hashable, Investigation]]:
        """Offer one finite construction pass over the input seed."""
        context = Context(state.revision)
        yield "ordinary", Investigation("explore", context, revision=context)

    def select_investigation(self, state: LearningState, task: Task,
                             opportunities: tuple[Opportunity, ...]) -> Opportunity | None:
        """The seed pass exposes only one eligible phase at a time."""
        return next(iter(opportunities), None)

    def observation_scope(self, investigation: Investigation, state: LearningState,
                          available: tuple[ObservationScope, ...]) -> ObservationScope:
        """Choose evidence to acquire without confusing fitting and verification scopes."""
        raise NotImplementedError

    def continue_investigation(self, investigation: Investigation, state: LearningState, task: Task,
                               assessments: tuple[Assessment, ...]) -> bool:
        """Decide whether further expenditure is justified by current evidence."""
        candidate = self.select_program_change(state, assessments)
        return (candidate is None or candidate.rank is None or state.rank is None
                or candidate.rank >= state.rank
                or task.objective.satisfied(candidate.rank) is not True)

    def select_program_change(self, state: LearningState,
                              assessments: tuple[Assessment, ...]) -> Assessment | None:
        """Choose a verified R/C proposal; commitment is owned by the engine."""
        comparable = (assessment for assessment in assessments
                      if assessment.valid and assessment.rank is not None)
        return min(comparable, key=lambda assessment: assessment.rank, default=None)

    def admit_definition(self, state: LearningState, assessment: Assessment) -> bool:
        """Judge abstraction utility after witness reconstruction is verified."""
        raise NotImplementedError

    def retained_definitions(self, state: LearningState) -> tuple[str, ...]:
        """Choose acquired definitions to keep available for future construction."""
        raise NotImplementedError

    def should_stop(self, state: LearningState, task: Task) -> bool:
        """Use objective satisfaction and evidence to decide whether to stop."""
        return state.rank is not None and task.objective.satisfied(state.rank) is True
