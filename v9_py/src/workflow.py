"""One RCA learning lifecycle, driven by declared primitives and an objective."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import combinations

from .computation import Computation, ContextualRequirement
from .language import Language
from .frontier import Frontier
from .plugins import Argument, CapabilityRequest, CostModel, Definition, Objective, PrimitivePlugin
from .policies import LearningPolicies
from .representation import (
    Application, Assessment, Behavior, Context, Discovery, Hypothesis, Input,
    Investigation, LanguageModification, Observations, ObservationScope,
    ProgramModification, Rank, Requirement, RequirementEvidence, Slot, Term, TypeRef, Witness,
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
    frontier: Frontier | None = None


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
        self.agenda.entries.clear()
        self.agenda.refresh(())
        self.agenda.services = 0
        self._streams = {}
        self._behaviors = {}
        self._unavailable_behaviors = set()
        self._requirements = {}
        self._requirement_objective = self.task.objective
        self.state = self.initialize()
        while self.budget.available() and not self.policies.should_stop(self.state, self.task):
            self.agenda.refresh(self.policies.investigations(self.state, self.task))
            live = {self.work_identity(item) for item in self.agenda.eligible()}
            self._streams = {key: stream for key, stream in self._streams.items() if key in live}
            item = self.policies.select_investigation(self.state, self.task, self.agenda.eligible())
            if item is None or not self.budget.available():
                break
            self.step(item)
        return self.state

    def work_identity(self, item):
        # Pool growth reopens exhausted work without resetting an unfinished pass.
        investigation = item.investigation
        if (investigation.purpose == "explore" and isinstance(investigation.subject, Context)
                and not investigation.subject.path):
            # Root construction depends on the task's fixed requirement, not its incumbent.
            # Stable definition semantics also keep pending bindings valid as L develops.
            return item.key, None
        return item.key, self.state.revision, self.state.language.revision

    def attach_root(self, discovery):
        """Attach independent root computations to the revision being verified now."""
        def current(context):
            return Context(self.state.revision) if context is not None and not context.path else context
        return replace(discovery,
            hypotheses=tuple(replace(hypothesis, context=current(hypothesis.context))
                             for hypothesis in discovery.hypotheses),
            modifications=tuple(replace(modification, context=current(modification.context))
                                if isinstance(modification, ProgramModification) else modification
                                for modification in discovery.modifications))

    def step(self, item: Opportunity) -> None:
        """Investigate, verify applicable changes, and record one service."""
        assessments = []
        self._service_remaining = self.policies.service_width
        self._acquisition_remaining = self.policies.service_width
        identity = self.work_identity(item)
        if identity not in self._streams:
            self._streams[identity] = (item.investigation.revision, iter(self.investigate(item.investigation)))
        revision, work = self._streams[identity]
        status = "pending"
        for _ in range(self.policies.service_width):
            if not self.budget.available():
                break
            discovery = next(work, None)
            if not self.budget.available():
                break
            if discovery is None:
                status = "exhausted"
                del self._streams[identity]
                break
            self._service_remaining -= 1
            self.state.evidence.append(discovery)
            for evidence in discovery.evidence:
                if isinstance(evidence, Behavior):
                    self.state.frontier.remember(evidence.structure)
            for hypothesis in discovery.hypotheses:
                if not self.computation.unresolved(hypothesis.structure):
                    self.state.frontier.remember(hypothesis.structure)
            verified = tuple(self.verify(discovery))
            self.state.evidence.extend(verified)
            assessments.extend(verified)
            if not self.policies.continue_investigation(
                    item.investigation, self.state, self.task, tuple(assessments)):
                break
        gain = self.develop(tuple(assessments))
        self.agenda.finish(item, revision=revision, gain=gain, status=status)
        self.budget.services += 1
        self._acquisition_remaining = None
        self._service_remaining = None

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
            rows = observations.scope.rows
            if rows is not None and (len(rows) != inputs or len(set(rows)) != inputs
                                     or any(row < 0 for row in rows)):
                raise ValueError("Observation scope has invalid row identities")
        state = LearningState(task.initial_program, language, frontier=Frontier(self.computation))
        state.frontier.remember(Input(task.input_type))
        for _, term in self.computation.occurrences(state.program):
            state.frontier.remember(term)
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
        if scope.partition != self.task.fit.scope.partition:
            raise ValueError("Construction must use fitting observations")
        key = self.requirement_key(context, scope)
        if key not in self._requirements:
            observations = self.computation.select_observations(self.task.fit, scope, self.task.target_type)
            root = self.task.objective.requirement(observations, self.task.output_type)
            requirement = self.computation.derive_requirement(self.state.program, context.path, root,
                                                              observations) if context.path else root
            self._requirements[key] = requirement
            self.state.evidence.append(Discovery(evidence=(RequirementEvidence(requirement, key[0]),)))
        return self._requirements[key]

    def requirement_key(self, context, scope):
        if self._requirement_objective is not self.task.objective:
            self._requirements.clear()
            self._requirement_objective = self.task.objective
        return self.computation.context_key(self.state.program, context.path), scope, self.task.fit

    def construct(self, requirement: Requirement, context: Context | None) -> Iterable[Hypothesis]:
        """Progress through all declared output types, retaining intermediate computations."""
        while self.budget.available():
            term = self.state.frontier.next(self.budget.available)
            if term is None:
                return
            target = context if term.type == requirement.output_type else None
            yield Hypothesis(term, target)

    def request(self, requirement, hypothesis=None):
        if not self.budget.available():
            return None
        if hypothesis is not None and hypothesis.structure.type != requirement.output_type:
            raise ValueError("Completion requires a compatible requirement")
        investigation = Investigation("complete", hypothesis or requirement)
        observations = self.computation.select_observations(self.task.fit, requirement.scope,
                                                            self.task.target_type)
        return CapabilityRequest(requirement, observations,
                                 tuple(self.state.language.definitions()),
                                 self.applicable_evidence(investigation, requirement.scope, requirement=requirement),
                                 self.computation, getattr(self, "_service_remaining", None) or self.policies.service_width,
                                 self.budget.available,
                                 self.state.language.type_definition(self.task.input_type).row_count(
                                     observations.inputs), hypothesis, requirement.specialization
                                 if isinstance(requirement, ContextualRequirement) else None)

    def complete(self, hypothesis: Hypothesis, requirement: Requirement, *, reconstruct=False) -> Iterable[Discovery]:
        """Complete compatible demands; retain other typed intermediates independently."""
        if not self.budget.available():
            return
        structure = hypothesis.structure
        compatible = structure.type == requirement.output_type
        if not compatible:
            hypothesis = Hypothesis(structure)
        try:
            self.computation.validate(structure, allow_slots=True)
        except ValueError:
            yield Discovery()  # An inadmissible construction still consumed an attempt.
            return
        if not self.budget.available():
            return
        slots = self.computation.unresolved(structure)
        if slots:
            produced = False
            if isinstance(structure, Application):
                definition = self.state.language.definition(structure.definition)
                if compatible and definition.complete is not None:
                    request = self.request(requirement, hypothesis)
                    if request is not None and self.budget.available():
                        for discovery in self.capability_results(definition.complete(request)):
                            for result in self.completed(discovery, requirement, reconstruct=reconstruct, parent=hypothesis):
                                produced = True
                                yield result
                if definition.enumerate_arguments is not None and self.budget.available():
                    slot = slots[0]
                    position = next(i for i, arg in enumerate(structure.arguments)
                                    if isinstance(arg, Slot) and arg.index == slot.index)
                    known = {i: arg for i, arg in enumerate(structure.arguments)
                             if not self.computation.unresolved(arg)}
                    values = iter(definition.enumerate_arguments(position, known, slot.type))
                    while self.budget.available():
                        value = next(values, None)
                        if value is None:
                            break
                        try:
                            bound = self.computation.bind(structure, {slot.index: value})
                        except ValueError:
                            produced = True
                            yield Discovery()
                            continue
                        for result in self.complete(Hypothesis(bound, hypothesis.context), requirement,
                                                    reconstruct=reconstruct):
                            produced = True
                            yield result
            if not produced and self.budget.available():
                yield Discovery(hypotheses=(hypothesis,))
            return
        try:
            behavior = self.observe(structure, requirement.scope)
        except (ValueError, FloatingPointError):
            # A partial operation may be defined only on the occurrence's active route.
            if hypothesis.context is None or reconstruct or not self.budget.available():
                yield Discovery(hypotheses=(hypothesis,))
                return
            program = self.computation.substitute(self.state.program, hypothesis.context.path, structure)
            try:
                behavior = self.observe(program, requirement.scope)
            except (ValueError, FloatingPointError):
                yield Discovery(hypotheses=(hypothesis,))
                return
        if not self.budget.available():
            return
        evidence = (behavior,)
        permitted = True
        if reconstruct and compatible and hypothesis.context is not None:
            current = self.computation.child_at(self.state.program, hypothesis.context.path)
            observations = self.computation.select_observations(self.task.fit, requirement.scope, self.task.target_type)
            def rank(term, outputs):
                return requirement.rank(requirement.loss(outputs), self.task.costs.description(term, self.computation),
                    self.task.costs.execution(term, observations, self.computation))
            candidate_rank = rank(structure, behavior.values)
            if not self.budget.available():
                return
            incumbent = self.observe(current, requirement.scope)
            if not self.budget.available():
                return
            comparison = RequirementEvidence(requirement, self.computation.structural_key(current), behavior,
                candidate_rank, rank(current, incumbent.values))
            evidence += (comparison,)
            permitted = self.policies.warrants_reconstruction_verification(comparison)
        modifications = ()
        if hypothesis.context is not None and permitted:
            modifications = (ProgramModification(hypothesis.context, structure, "compose"),)
        if self.budget.available():
            yield Discovery(evidence=evidence, hypotheses=(hypothesis,), modifications=modifications)

    def capability_results(self, results):
        iterator = iter(results)
        while self.budget.available():
            discovery = next(iterator, None)
            if discovery is None or not self.budget.available():
                return
            yield discovery

    def completed(self, discovery, requirement, *, reconstruct=False, parent=None):
        """Flatten capability batches; empty or nonprogressing work also consumes service."""
        if not discovery.evidence and not discovery.modifications and not discovery.hypotheses:
            yield Discovery()
        for evidence in discovery.evidence:
            if not self.budget.available():
                return
            yield Discovery(evidence=(evidence,))
        for modification in discovery.modifications:
            if not self.budget.available():
                return
            if isinstance(modification, ProgramModification):
                yield from self.complete(Hypothesis(modification.replacement, modification.context), requirement,
                                         reconstruct=reconstruct)
            else:
                yield Discovery(modifications=(modification,))
        for hypothesis in discovery.hypotheses:
            if not self.budget.available():
                return
            if parent is not None and len(self.computation.unresolved(hypothesis.structure)) >= len(
                    self.computation.unresolved(parent.structure)):
                yield Discovery(hypotheses=(hypothesis,))  # No recursive completion without binding progress.
            else:
                yield from self.complete(hypothesis, requirement, reconstruct=reconstruct)

    def observe(self, structure: Term, scope: ObservationScope) -> Behavior:
        observations = next((part for part in (self.task.fit, self.task.verification)
                             if part.scope.partition == scope.partition), None)
        if observations is None:
            raise ValueError("Unknown observation scope")
        key = self.computation.structural_key(structure), scope, observations
        if key not in self._behaviors:
            self._behaviors[key] = self.computation.evaluate(structure, observations, scope)
        return self._behaviors[key]

    def investigate(self, investigation: Investigation) -> Iterable[Discovery]:
        """Dispatch declared methods through the same completion and verification lifecycle."""
        if not self.budget.available():
            return
        if investigation.purpose == "abstract":
            for pair in combinations(investigation.subject, 2):
                if not self.budget.available():
                    return
                yield Discovery(modifications=tuple(self.abstract(pair)))
            return
        context = investigation.subject
        if not isinstance(context, Context):
            raise NotImplementedError("This stage investigates typed program occurrences")
        scope = self.policies.observation_scope(investigation, self.state, (self.task.fit.scope,))
        if investigation.purpose == "reconstruct":
            try:
                behavior = self.observe(self.computation.child_at(self.state.program, context.path), scope)
            except (ValueError, FloatingPointError):
                return  # No region behavior on this scope; a routed discrepancy must be declared.
            requirement = self.task.objective.discrepancy(behavior)
            if requirement is None or not callable(getattr(requirement, "rank", None)):
                return  # Reconstruction needs a declared local discrepancy ordering.
        else:
            requirement = self.derive_requirement(context, scope)
        if investigation.purpose == "explore":
            pending = deque([None])  # None is the next typed construction; other entries are live completions.
            constructing = True
            while pending and self.budget.available():
                work = pending.popleft()
                if work is None:
                    target = Context(self.state.revision) if not context.path else context
                    hypothesis = next(iter(self.construct(requirement, target)), None)
                    if hypothesis is None:
                        constructing = False
                        continue
                    pending.append(None)
                    work = iter(self.complete(hypothesis, requirement))
                discovery = next(work, None)
                if discovery is not None:
                    pending.append(work)
                    if not constructing:
                        pending.append(None)
                        constructing = True
                    yield self.attach_root(discovery) if not context.path else discovery
        elif investigation.purpose in ("complete", "reconstruct"):
            reconstruct = investigation.purpose == "reconstruct"
            for definition in self.state.language.definitions(requirement.output_type):
                if definition.propose is not None:
                    request = self.request(requirement, Hypothesis(
                        self.computation.child_at(self.state.program, context.path), context))
                    if request is not None and self.budget.available():
                        for discovery in self.capability_results(definition.propose(request)):
                            yield from self.completed(discovery, requirement, reconstruct=reconstruct)
            deferred = {}
            for record in tuple(self.state.evidence):
                if not self.budget.available():
                    return
                if isinstance(record, Discovery):
                    for hypothesis in record.hypotheses:
                        term = hypothesis.structure
                        if term.type == requirement.output_type and self.computation.unresolved(term):
                            deferred.setdefault(self.computation.structural_key(term), term)
            for term in deferred.values():
                yield from self.complete(Hypothesis(term, context), requirement, reconstruct=reconstruct)
            for term in tuple(self.state.frontier.buckets.get(requirement.output_type, ())):
                if not self.budget.available():
                    return
                if not self.computation.structural_equal(
                        term, self.computation.child_at(self.state.program, context.path)):
                    yield from self.complete(Hypothesis(term, context), requirement, reconstruct=reconstruct)
        else:
            raise NotImplementedError(investigation.purpose)

    def abstract(self, witnesses: tuple[Witness, ...]) -> Iterable[LanguageModification]:
        """Propose structurally reconstructible definitions from discoveries."""
        existing = {self.computation.structural_key(item.schema) for item in self.state.language.acquired}
        names = {item.name for item in (*self.state.language.primitives, *self.state.language.acquired)}
        serial = len(names)
        for left, right in combinations(witnesses, 2):
            if not self.budget.available():
                return
            if left.structure.type != right.structure.type:
                continue
            schema, support = self.computation.generalize((left.structure, right.structure))
            key = self.computation.structural_key(schema)
            if not isinstance(schema, Application) or key in existing:
                continue
            existing.add(key)
            while f"acquired:{serial}" in names:
                serial += 1
            name = f"acquired:{serial}"
            names.add(name)
            slots = sorted(self.computation.unresolved(schema), key=lambda slot: slot.index)
            definition = Definition(name, tuple(Argument(slot.type, slot.role) for slot in slots),
                                    schema.type, schema=schema)
            yield LanguageModification(definition, support)

    def verify_abstraction(self, modification):
        """Reconstruct each witness before separately measuring description utility."""
        try:
            self.state.language.validate_schema(modification.definition)
            utility = 0.
            seen = set()
            preview = Language.assemble((), inherited=self.state.language)
            preview.retain(modification.definition)
            computation = Computation(preview, self.task.input_type)
            for witness in modification.witnesses:
                if not self.budget.available():
                    return None
                mapping = dict(witness.bindings)
                instance = Application(modification.definition.name,
                    tuple(mapping[i] for i in range(len(modification.definition.inputs))),
                    modification.definition.output)
                if (len(mapping) != len(witness.bindings)
                        or set(mapping) != set(range(len(modification.definition.inputs)))
                        or not computation.structural_equal(computation.instantiate(instance), witness.structure)):
                    return None
                key = computation.structural_key(witness.structure)
                if key not in seen:
                    utility += (self.task.costs.description(witness.structure, computation)
                                - self.task.costs.description(instance, computation))
                    seen.add(key)
            if not self.budget.available():
                return None
            charge = getattr(self.task.costs, "definition_description", None)
            utility -= (charge(modification.definition, computation) if charge is not None else
                        self.task.costs.description(modification.definition.schema, computation))
        except (ValueError, KeyError):
            return None
        if not modification.witnesses or not self.budget.available():
            return None
        return Assessment(modification=modification, evidence=modification.witnesses,
                          valid=True, utility=utility)

    def verify(self, discovery: Discovery) -> Iterable[Assessment]:
        """Evaluate a full proposed program on separate verification observations."""
        for modification in discovery.modifications:
            if not self.budget.available() or self.state.rank is None:
                return
            if isinstance(modification, LanguageModification):
                assessment = self.verify_abstraction(modification)
                if assessment is not None:
                    yield assessment
                continue
            if modification.context.revision != self.state.revision:
                continue
            program = self.computation.substitute(
                self.state.program, modification.context.path, modification.replacement)
            try:
                verification = self.observe(program, self.task.verification.scope)
            except (ValueError, FloatingPointError):
                continue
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
                            scope: ObservationScope, *, requirement=None) -> tuple[Discovery | Assessment, ...]:
        """Reuse current fitting evidence; bound additional acquisition per service."""
        if scope.partition != self.task.fit.scope.partition:
            raise ValueError("Capabilities receive fitting evidence only")
        allowance = getattr(self, "_acquisition_remaining", None)
        remaining = self.policies.service_width if allowance is None else allowance
        for term in tuple(self.state.frontier.terms.values()):
            if not self.budget.available() or remaining == 0:
                break
            key = self.computation.structural_key(term), scope, self.task.fit
            if key not in self._behaviors and key not in self._unavailable_behaviors:
                try:
                    self.observe(term, scope)
                except (ValueError, FloatingPointError):
                    self._unavailable_behaviors.add(key)
                remaining -= 1
        if allowance is not None:
            self._acquisition_remaining = remaining
        records = [Discovery(evidence=(behavior,)) for (_, observed, identity), behavior in self._behaviors.items()
                   if observed == scope and identity is self.task.fit]
        subject = investigation.subject
        context = subject.context if isinstance(subject, Hypothesis) else subject
        if isinstance(context, Context) and context.revision == self.state.revision:
            key = self.requirement_key(context, scope)
            if requirement is None:
                requirement = self._requirements.get(key)
            if requirement is not None:
                # The active target may be reconstruction, not the cached predictive target.
                dependency = key if requirement is self._requirements.get(key) else (key,
                    self.computation.structural_key(self.computation.child_at(self.state.program, context.path)))
                records.append(Discovery(evidence=(RequirementEvidence(requirement, dependency),)))
        return tuple(records)

    def develop(self, verified: tuple[Assessment, ...]) -> float | None:
        """Choose a verified change and report the service outcome."""
        for assessment in verified:
            if isinstance(assessment.modification, LanguageModification):
                if self.policies.admit_definition(self.state, assessment):
                    self.admit(assessment)
        candidate = self.policies.select_program_change(self.state, verified)
        if candidate is None or not self._improves(candidate):
            return None
        gain = self.task.objective.gain(candidate.incumbent_rank, candidate.rank)
        self.commit(candidate)
        return gain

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
        for _, term in self.computation.occurrences(self.state.program):
            self.state.frontier.remember(term)

    def admit(self, candidate: Assessment) -> None:
        """Apply a justified Abstract transition to L."""
        if not self.policies.admit_definition(self.state, candidate):
            raise ValueError("Admission requires valid witnesses and positive declared utility")
        self.state.language.retain(candidate.modification.definition)
        self.state.language.set_retained(self.policies.retained_definitions(self.state))
