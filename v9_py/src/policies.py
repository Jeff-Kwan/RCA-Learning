"""General RCA learning decisions; these are internal, not domain plugins."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

from .representation import (
    Application, Assessment, Context, Investigation, LanguageModification,
    ObservationScope, ProgramModification, Witness,
)

if TYPE_CHECKING:
    from .workflow import LearningState, Task
    from .scheduler import Opportunity


class LearningPolicies:
    """General allocation and commitment decisions, independent of domain semantics."""

    def __init__(self, *, service_width: int = 1):
        # One discovery per service is the smallest bounded scheduling unit.
        if service_width < 1:
            raise ValueError("Service width must be positive")
        self.service_width = service_width

    def investigations(self, state: LearningState, task: Task) -> Iterable[tuple[Hashable, Investigation]]:
        """Keep systematic composition available as the language and context develop."""
        context = Context(state.revision)
        yield "ordinary", Investigation("explore", context,
            revision=(context, state.language.revision, state.frontier.revision))
        computation = state.frontier.computation
        for path, term in computation.occurrences(state.program):
            if path:
                parent = computation.child_at(state.program, path[:-1])
                formal = state.language.definition(parent.definition).inputs[path[-1]]
                if formal.role == "parameter":
                    continue  # Parameter solving belongs to the enclosing completion capability.
            context = Context(state.revision, path)
            yield ("directed", path), Investigation("complete", context,
                revision=(context, state.language.revision, state.frontier.revision))
            if isinstance(term, Application) and getattr(task.objective, "discrepancy", None):
                yield ("reconstruct", path), Investigation("reconstruct", context,
                    revision=(context, state.language.revision, state.frontier.revision))

        witnesses = {}
        for item in state.evidence:
            if (isinstance(item, Assessment) and item.valid
                    and isinstance(item.modification, ProgramModification)
                    and isinstance(item.modification.replacement, Application)):
                term = item.modification.replacement
                witnesses.setdefault(computation.structural_key(term), Witness(term, ()))
        if len(witnesses) > 1:  # Structural variation requires distinct witnesses.
            yield "abstract", Investigation("abstract", tuple(witnesses.values()),
                                            revision=(tuple(witnesses), state.language.revision))

    def select_investigation(self, state: LearningState, task: Task,
                             opportunities: tuple[Opportunity, ...]) -> Opportunity | None:
        """Least recently served, with stable offer order for ties; no empirical weights."""
        return min(opportunities, key=lambda item: item.last_service, default=None)

    def observation_scope(self, investigation: Investigation, state: LearningState,
                          available: tuple[ObservationScope, ...]) -> ObservationScope:
        """Choose evidence to acquire without confusing fitting and verification scopes."""
        return available[0]

    def continue_investigation(self, investigation: Investigation, state: LearningState, task: Task,
                               assessments: tuple[Assessment, ...]) -> bool:
        """Decide whether further expenditure is justified by current evidence."""
        candidate = self.select_program_change(state, assessments)
        return (candidate is None or candidate.rank is None or state.rank is None
                or candidate.rank >= state.rank
                or task.objective.satisfied(candidate.rank) is not True)

    def warrants_reconstruction_verification(self, evidence):
        """A reconstruction must preserve or improve its declared local discrepancy/cost rank."""
        return evidence.rank <= evidence.incumbent_rank

    def select_program_change(self, state: LearningState,
                              assessments: tuple[Assessment, ...]) -> Assessment | None:
        """Choose a verified R/C proposal; commitment is owned by the engine."""
        comparable = (assessment for assessment in assessments
                      if assessment.valid and assessment.rank is not None)
        return min(comparable, key=lambda assessment: assessment.rank, default=None)

    def admit_definition(self, state: LearningState, assessment: Assessment) -> bool:
        """Judge abstraction utility after witness reconstruction is verified."""
        return (assessment.valid and isinstance(assessment.modification, LanguageModification)
                and assessment.utility is not None and assessment.utility > 0)

    def retained_definitions(self, state: LearningState) -> tuple[str, ...]:
        """Choose acquired definitions to keep available for future construction."""
        return tuple(item.name for item in state.language.definitions() if item in state.language.acquired)

    def should_stop(self, state: LearningState, task: Task) -> bool:
        """Use objective satisfaction and evidence to decide whether to stop."""
        return state.rank is not None and task.objective.satisfied(state.rank) is True
