"""General RCA learning decisions; these are internal, not domain plugins."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

from .representation import (
    Application, Assessment, Context, Investigation, LanguageModification,
    ObservationScope, Slot,
)

if TYPE_CHECKING:
    from .workflow import LearningState, Task, VerificationCandidate
    from .scheduler import Opportunity


class LearningPolicies:
    """General allocation and commitment decisions, independent of domain semantics."""

    verification_fifo_period = 4
    directed_evidence_period = 8
    witness_capacity = 32
    support_capacity = 24
    witnesses_per_definition = 8
    concrete_capacity = 12
    concrete_activations = 1
    active_definitions = 3
    trial_work_per_task = 4

    def __init__(self, *, service_width: int = 1, observation_rows: int | None = None, capability_work: int = 64,
                 pilot_candidates: bool = False):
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
        self.pilot_candidates = pilot_candidates
        self._site_identity, self._sites = None, ()
        self._site_types = frozenset()

    def investigations(self, state: LearningState, task: Task) -> Iterable[tuple[Hashable, Investigation]]:
        """Keep systematic composition available as the language and context develop."""
        context = Context(state.revision)
        yield "ordinary", Investigation("explore", context,
            revision=(context, state.language.revision, state.frontier.revision))
        if state.inherited_concrete:
            seeds = tuple(item.witness.structure for item in state.inherited_concrete.values())
            yield ("retrieve", None), Investigation("retrieve", seeds)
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
            self._site_types = frozenset(term.type for _, term in sites)
        for context, term in self._sites:
            path = context.path
            yield ("directed", path), Investigation("complete", context,
                revision=(context, state.language.revision, state.frontier.revision))
            if isinstance(term, Application) and getattr(task.objective, "discrepancy", None):
                yield ("reconstruct", path), Investigation("reconstruct", context,
                    revision=(context, state.language.revision, state.frontier.revision))

        for key, pending in state.pending.items():
            if pending.fit is not task.fit or pending.objective is not task.objective:
                continue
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
                use = state.language.usage.get(definition.name)
                if use is None or not use.improvements:
                    if (definition.output not in self._site_types
                            or state.retrieval_work.get(definition.name, 0) >= self.trial_work_per_task):
                        continue
                sizes = tuple(len(state.frontier.buckets.get(arg.type, ())) for arg in definition.inputs
                              if arg.role == "operand")
                if all(sizes):
                    yield ("retrieve", definition.name), Investigation("retrieve", definition.name,
                        revision=(id(definition), sizes))

        if state.language.abstraction_coverage.get(task.input_type) != state.language.witness_revision:
            witnesses = state.verified_witnesses()
            if len(witnesses) > 1:
                yield "abstract", Investigation("abstract", witnesses, revision=state.language.witness_revision)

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
        return max(opportunities, key=lambda item: (service - item.last_service) * (
            1 + (item.benefit / max(1, item.expenditure) / scale if scale else 0)), default=None)

    def observation_scope(self, investigation: Investigation, state: LearningState,
                          available: tuple[ObservationScope, ...]) -> ObservationScope:
        """Choose evidence to acquire without confusing fitting and verification scopes."""
        return available[0]

    def relevant_concrete(self, requirement, candidate, incumbent) -> bool:
        """Spend a direct retrieval trial where fitting evidence supports reuse."""
        satisfied = getattr(requirement, "satisfied", None)
        if satisfied is not None:
            matched = satisfied(candidate)
            if matched is not None:
                return bool(matched)
        rank = getattr(requirement, "priority_rank", None)
        if rank is None:
            return True
        before, after = rank(incumbent), rank(candidate)
        return before is None or after is None or after < before

    def select_verification(self, candidates: list[VerificationCandidate], turn: int,
                            *, comparable=True) -> int:
        """Give older and unranked candidates a regular turn, with stable ties."""
        if not comparable or (turn + 1) % self.verification_fifo_period == 0:
            return 0
        return min(range(len(candidates)), key=lambda i: (
            candidates[i].rank is None, candidates[i].rank))

    def verification_group(self, groups, revision, services):
        """Favor groups with a comparable fitting improvement, reserving FIFO turns."""
        first = next(iter(groups))
        if (services + 1) % self.verification_fifo_period == 0:
            return first
        return next((key for key, group in groups.items() if key[0].revision == revision and group.promising), first)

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
        """Admit compression or provisionally invest in independently supported structure."""
        if not assessment.valid or not isinstance(assessment.modification, LanguageModification):
            return False
        definition = assessment.modification.definition
        witnesses = assessment.modification.witnesses
        origins = {witness.origin for witness in witnesses if witness.origin is not None}
        if (len(witnesses) >= 2 and (len(origins) >= 2 or not origins)
                and assessment.utility is not None and assessment.utility > 0):
            return True
        if len(origins) < 3:
            return False
        # A renamed primitive with unconstrained independent arguments adds no relationship.
        return (bool(definition.relations) or isinstance(definition.schema, Application)
                and len({origin.task for origin in origins}) >= 3
                and (len(definition.inputs) < len(definition.schema.arguments)
                     or any(not isinstance(arg, Slot) for arg in definition.schema.arguments)))

    def retained_definitions(self, state: LearningState, *, new_task=False) -> tuple[str, ...]:
        """Keep productive knowledge and give older compatible trials another turn."""
        proven, trial = [], []
        language = state.language
        sites = {term.type for _, term in state.frontier.computation.occurrences(state.program)} if new_task else None
        for definition in language.acquired:
            if not new_task and language.retained is not None and definition.name not in language.retained:
                continue
            use = language.usage.get(definition.name)
            if use is None or not use.improvements:
                if sites is None or definition.output in sites:
                    trial.append(definition.name)
            else:
                proven.append(definition.name)
        proven.sort(key=lambda name: self.knowledge_priority(language.usage[name]), reverse=True)
        if new_task:
            def age(name):
                use = language.usage.get(name)
                return (0, 0) if use is None else (use.last_trial, use.expenditure)
            trial = sorted(trial, key=age, reverse=True)
        limit = max(0, self.active_definitions - bool(trial))
        return tuple(proven[:limit] + trial[-1:]) if self.active_definitions else ()

    @staticmethod
    def knowledge_priority(use):
        return use.improvements / max(1, use.expenditure)

    def should_stop(self, state: LearningState, task: Task) -> bool:
        """Use objective satisfaction and evidence to decide whether to stop."""
        return (state.feasible and state.rank is not None and task.objective.satisfied(state.rank) is True
                and all(constraint.key in state.established for constraint in task.constraints))
