"""General RCA learning decisions; these are internal, not domain plugins."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

from .representation import (
    Application, Assessment, Context, Investigation, LanguageModification,
    ObservationScope,
)

if TYPE_CHECKING:
    from .workflow import LearningState, Task, VerificationCandidate
    from .scheduler import Opportunity


class LearningPolicies:
    """General allocation and commitment decisions, independent of domain semantics."""

    verification_fifo_period = 4
    directed_evidence_period = 8

    def __init__(self, *, service_width: int = 1, observation_rows: int | None = None, capability_work: int = 64):
        # Verification stays individually serviced; mathematical kernels may batch bounded work.
        if service_width < 1:
            raise ValueError("Service width must be positive")
        self.service_width = service_width
        if capability_work < 1:
            raise ValueError("Capability work allowance must be positive")
        self.capability_work = capability_work
        if observation_rows is not None and observation_rows < 1:
            raise ValueError("Observation batch must be positive")
        self.observation_rows = observation_rows
        self._site_identity, self._sites = None, ()

    def investigations(self, state: LearningState, task: Task) -> Iterable[tuple[Hashable, Investigation]]:
        """Keep systematic composition available as the language and context develop."""
        context = Context(state.revision)
        yield "ordinary", Investigation("explore", context,
            revision=(context, state.language.revision, state.frontier.revision))
        computation = state.frontier.computation
        identity = computation, state.program, state.revision
        if identity != self._site_identity:
            sites = []
            for path, term in computation.occurrences(state.program):
                if path:
                    parent = computation.child_at(state.program, path[:-1])
                    formal = state.language.definition(parent.definition).inputs[path[-1]]
                    if formal.role == "parameter":
                        continue  # Parameter solving belongs to the enclosing completion capability.
                sites.append((Context(state.revision, path), term))
            self._site_identity, self._sites = identity, tuple(sites)
        for context, term in self._sites:
            path = context.path
            yield ("directed", path), Investigation("complete", context,
                revision=(context, state.language.revision, state.frontier.revision))
            if isinstance(term, Application) and getattr(task.objective, "discrepancy", None):
                yield ("reconstruct", path), Investigation("reconstruct", context,
                    revision=(context, state.language.revision, state.frontier.revision))

        for key, pending in state.pending.items():
            hypothesis = pending.hypothesis
            context = hypothesis.context
            if context is not None:
                try:
                    surroundings = (computation.context_key(state.program, context.path),
                        computation.structural_key(computation.child_at(state.program, context.path))
                        if pending.reconstruct else None)
                except ValueError:
                    continue
                if surroundings != pending.surroundings:
                    continue
            slots = computation.unresolved(hypothesis.structure)
            types = tuple(dict.fromkeys(slot.type for slot in slots if slot.role == "operand"))
            if types:
                revision = (key, tuple(len(state.frontier.buckets.get(kind, ())) for kind in types))
                yield ("pending", key), Investigation("complete", hypothesis, revision=revision)

        for definition in state.language.definitions():
            if definition.prepare is not None:
                yield ("prepare", definition.name), Investigation("prepare", definition.name,
                    revision=(id(definition), task.fit.scope))
            if definition.schema is not None:
                sizes = tuple(len(state.frontier.buckets.get(arg.type, ())) for arg in definition.inputs
                              if arg.role == "operand")
                yield ("retrieve", definition.name), Investigation("retrieve", definition.name,
                    revision=(id(definition), sizes))

        witnesses = state.verified_witnesses()
        if len(witnesses) > 1:  # Structural variation requires distinct witnesses.
            yield "abstract", Investigation("abstract", witnesses,
                                            revision=(len(witnesses), state.language.revision))

    def select_investigation(self, state: LearningState, task: Task,
                             opportunities: tuple[Opportunity, ...]) -> Opportunity | None:
        """Waiting plus normalized verified productivity; alternate exploration reserve.

        Completed work events measure expenditure deterministically. CPU is recorded
        separately. With no positive scalar gain this reduces to fair service.
        """
        service = max((item.last_service for item in opportunities), default=-1) + 1
        verification = next((item for item in opportunities if item.investigation.purpose == "verify"), None)
        if verification is not None and verification.investigation.expected and service - verification.last_service >= 3:
            others = [item.cpu_seconds / item.services for item in opportunities
                      if item is not verification and item.services]
            cost = verification.cpu_seconds / max(1, verification.services)
            if cost <= max(others, default=cost):
                return verification
        ordinary = min((item for item in opportunities if item.investigation.purpose == "explore"),
                       key=lambda item: item.last_service, default=None)
        if ordinary is not None and service % 2 == 0:
            return ordinary
        if service % 4 == 1:
            if verification is not None:
                return verification
        if service % self.directed_evidence_period == 3:
            # Give open local requirements an extra turn to consume indexed evidence.
            focused = min((item for item in opportunities if item.investigation.evidence_method is not None
                           and item.investigation.expected), key=lambda item: item.last_service, default=None)
            if focused is not None:
                return focused
        unserved = next((item for item in opportunities if item.services == 0), None)
        if unserved is not None:
            return unserved
        rates = [item.benefit / max(1, item.expenditure) for item in opportunities]
        scale = max(rates, default=0.)
        clock = max((item.last_service for item in opportunities), default=-1) + 1
        return max(opportunities, key=lambda item: (clock - item.last_service) * (
            1 + (item.benefit / max(1, item.expenditure) / scale if scale else 0)), default=None)

    def observation_scope(self, investigation: Investigation, state: LearningState,
                          available: tuple[ObservationScope, ...]) -> ObservationScope:
        """Choose evidence to acquire without confusing fitting and verification scopes."""
        return available[0]

    def select_verification(self, candidates: list[VerificationCandidate], turn: int,
                            *, comparable=True) -> int:
        """Give older and unranked candidates a regular turn, with stable ties."""
        if not comparable or (turn + 1) % self.verification_fifo_period == 0:
            return 0
        return min(range(len(candidates)), key=lambda i: (
            candidates[i].rank is None, candidates[i].rank))

    def verification_group(self, groups, promising, revision, services):
        """Favor groups with a comparable fitting improvement, reserving FIFO turns."""
        first = next(iter(groups))
        if (services + 1) % self.verification_fifo_period == 0:
            return first
        return next((group for group in groups if group in promising and group[0].revision == revision), first)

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
        return (state.feasible and state.rank is not None and task.objective.satisfied(state.rank) is True
                and all(constraint.key in state.established for constraint in task.constraints))
