"""One RCA learning lifecycle, driven by declared primitives and an objective."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .computation import Computation
from .language import Language
from .plugins import CostModel, Objective, PrimitivePlugin
from .policies import LearningPolicies
from .representation import (
    Application, Assessment, Behavior, Context, Discovery, Hypothesis, Input,
    Investigation, LanguageModification, Observations, ObservationScope,
    ProgramModification, Rank, Requirement, Term, TypeRef, Witness,
)
from .scheduler import Agenda, Budget, Opportunity, RunBudget


@dataclass(frozen=True, slots=True)
class Task:
    input_type: TypeRef
    target_type: TypeRef
    output_type: TypeRef
    fit: Observations
    verification: Observations
    language: tuple[PrimitivePlugin, ...]
    objective: Objective
    budget: Budget
    costs: CostModel
    initial_program: Term | None = None
    inherited_language: Language | None = None


@dataclass(slots=True)
class LearningState:
    """S = (P, L, E). A revision identifies the current program context."""
    program: Term
    language: Language
    evidence: list[Discovery | Assessment] = field(default_factory=list)
    revision: int = 0
    rank: Rank | None = None


class RCA:
    """One learning lifecycle for all declared objectives and value types."""

    def __init__(self, task: Task, *, policies: LearningPolicies | None = None,
                 agenda: Agenda | None = None):
        self.task = task
        self.policies = LearningPolicies() if policies is None else policies
        self.agenda = Agenda() if agenda is None else agenda
        self.budget: RunBudget
        self.computation: Computation
        self.state: LearningState

    def run(self) -> LearningState:
        self.budget = RunBudget(self.task.budget)
        self.agenda.refresh(())
        self.state = self.initialize()
        while self.budget.available() and not self.policies.should_stop(self.state, self.task):
            self.agenda.refresh(self.policies.investigations(self.state, self.task))
            item = self.policies.select_investigation(self.state, self.task, self.agenda.eligible())
            if item is None or not self.budget.available():
                break
            self.step(item)
        return self.state

    def step(self, item: Opportunity) -> None:
        """Investigate, verify applicable changes, and record one service."""
        assessments = []
        for discovery in self.investigate(item.investigation):
            self.state.evidence.append(discovery)
            verified = tuple(self.verify(discovery))
            self.state.evidence.extend(verified)
            assessments.extend(verified)
            if not self.policies.continue_investigation(
                    item.investigation, self.state, self.task, tuple(assessments)):
                break
        gain, status = self.develop(tuple(assessments))
        self.agenda.finish(item, revision=item.investigation.revision, gain=gain, status=status)
        self.budget.services += 1

    def initialize(self) -> LearningState:
        """Assemble the language and assess the declared incumbent within the budget."""
        task = self.task
        language = Language.assemble(task.language, inherited=task.inherited_language)
        self.computation = Computation(language, task.input_type)
        if task.initial_program is None:
            raise ValueError("Declare an initial program for this construction pass")
        if self.computation.validate(task.initial_program) != task.output_type:
            raise ValueError("Initial program has the wrong output type")
        if task.fit.scope.partition == task.verification.scope.partition:
            raise ValueError("Fit and verification must have separate partitions")
        for observations in (task.fit, task.verification):
            inputs = language.type_definition(task.input_type).row_count(observations.inputs)
            targets = language.type_definition(task.target_type).row_count(observations.targets)
            if inputs != targets or inputs == 0:
                raise ValueError("Expected aligned, nonempty observations")
            if observations.scope.rows is not None and len(observations.scope.rows) != inputs:
                raise ValueError("Observation scope has the wrong row count")
        state = LearningState(task.initial_program, language)
        self.fit_requirement = task.objective.requirement(task.fit, task.output_type)
        if self.budget.available():
            fit = self.observe(state.program, task.fit.scope)
            state.evidence.append(Discovery(evidence=(fit,)))
        if self.budget.available():
            verification = self.observe(state.program, task.verification.scope)
            state.rank = self._rank(verification)
            state.evidence.append(Discovery(evidence=(verification,)))
        return state

    def derive_requirement(self, context: Context, scope: ObservationScope) -> Requirement:
        if context.revision != self.state.revision:
            raise ValueError("Cannot derive a requirement for a stale revision")
        if scope != self.task.fit.scope:
            raise ValueError("Construction must use the fit scope")
        root = self.fit_requirement
        if context.path:
            return self.computation.derive_requirement(
                self.state.program, context.path, root, self.task.fit)
        return root

    def construct(self, requirement: Requirement, context: Context | None) -> Iterable[Hypothesis]:
        """Enumerate the typed applications available from the input seed."""
        seed = Input(self.task.input_type)
        for definition in self.state.language.definitions(requirement.output_type):
            if not self.budget.available():
                return
            if any(argument.type != seed.type or argument.role != "operand"
                   for argument in definition.inputs):
                continue
            arguments = (seed,) * len(definition.inputs)
            if definition.admissible is None or definition.admissible(arguments):
                yield Hypothesis(Application(definition.name, arguments, definition.output), context)

    def complete(self, hypothesis: Hypothesis, requirement: Requirement) -> Discovery:
        """Record fit evidence and propose the substitution for a bound hypothesis."""
        structure = hypothesis.structure
        behavior = self.observe(structure, requirement.scope)
        modifications = ()
        if hypothesis.context is not None:
            modifications = (ProgramModification(hypothesis.context, structure, "compose"),)
        return Discovery(evidence=(behavior,), hypotheses=(hypothesis,), modifications=modifications)

    def observe(self, structure: Term, scope: ObservationScope) -> Behavior:
        for observations in (self.task.fit, self.task.verification):
            if observations.scope == scope:
                return self.computation.evaluate(structure, observations)
        raise ValueError("Unknown observation scope")

    def investigate(self, investigation: Investigation) -> Iterable[Discovery]:
        """Service the root construction offer lazily."""
        context = investigation.subject
        if investigation.purpose != "explore" or not isinstance(context, Context):
            raise NotImplementedError("This pass services root construction offers")
        requirement = self.derive_requirement(context, self.task.fit.scope)
        for hypothesis in self.construct(requirement, context):
            yield self.complete(hypothesis, requirement)

    def abstract(self, witnesses: tuple[Witness, ...]) -> Iterable[LanguageModification]:
        """Propose structurally reconstructible definitions from discoveries."""
        raise NotImplementedError

    def verify(self, discovery: Discovery) -> Iterable[Assessment]:
        """Evaluate a full proposed program on separate verification observations."""
        for modification in discovery.modifications:
            if not self.budget.available() or self.state.rank is None:
                return
            if not isinstance(modification, ProgramModification):
                raise NotImplementedError("This pass verifies program substitutions")
            if modification.context.revision != self.state.revision:
                continue
            program = self.computation.substitute(
                self.state.program, modification.context.path, modification.replacement)
            verification = self.observe(program, self.task.verification.scope)
            rank = self._rank(verification)
            if self.budget.available():
                yield Assessment(modification=modification, evidence=(*discovery.evidence, verification),
                                 valid=True, root=program, incumbent_rank=self.state.rank, rank=rank,
                                 scope=verification.scope)

    def _rank(self, behavior: Behavior) -> Rank:
        task = self.task
        loss = task.objective.loss(behavior.values, task.verification.targets)
        description = task.costs.description(behavior.structure, self.computation)
        execution = task.costs.execution(behavior.structure, task.verification, self.computation)
        return task.objective.rank(loss, description, execution)

    def applicable_evidence(self, investigation: Investigation,
                            scope: ObservationScope) -> tuple[Discovery | Assessment, ...]:
        """Expose evidence only under its valid computational and observational conditions."""
        raise NotImplementedError

    def develop(self, verified: tuple[Assessment, ...]) -> tuple[float | None, str]:
        """Choose a verified change and report the service outcome."""
        candidate = self.policies.select_program_change(self.state, verified)
        if candidate is None or not self._improves(candidate):
            return None, "resolved"
        gain = self.task.objective.gain(candidate.incumbent_rank, candidate.rank)
        self.commit(candidate)
        return gain, "resolved"

    def _improves(self, candidate: Assessment) -> bool:
        """Compare objective ranks for the same revision and scope."""
        modification = candidate.modification
        return (candidate.valid and isinstance(modification, ProgramModification)
                and modification.context.revision == self.state.revision
                and candidate.scope == self.task.verification.scope and candidate.root is not None
                and candidate.incumbent_rank == self.state.rank
                and candidate.rank is not None and self.state.rank is not None
                and candidate.rank < self.state.rank)

    def commit(self, candidate: Assessment) -> None:
        """Commit a verified improvement for the current program revision."""
        if not self._improves(candidate):
            raise ValueError("Commit requires a verified improvement on the current revision")
        self.state.program = candidate.root
        self.state.rank = candidate.rank
        self.state.revision += 1

    def admit(self, candidate: Assessment) -> None:
        """Apply a justified Abstract transition to L."""
        raise NotImplementedError
