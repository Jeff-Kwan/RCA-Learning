"""One RCA learning lifecycle, driven by declared primitives and an objective."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import chain, combinations
from time import process_time

from .computation import Computation, ContextualRequirement
from .language import KnowledgeUse, Language
from .frontier import Frontier
from .plugins import Argument, CapabilityRequest, CostModel, Definition, Objective, PrimitivePlugin
from .policies import LearningPolicies
from .representation import (
    AcceptanceConstraint, Application, Assessment, Behavior, Context, Discovery, Hypothesis, Input,
    Investigation, LanguageModification, Observations, ObservationScope,
    ProgramModification, Rank, Requirement, RequirementEvidence, Slot, Term, TypeRef, Witness,
)
from .scheduler import Agenda, Budget, Opportunity, RunBudget
from .telemetry import Telemetry


class BehaviorCache(dict):
    """One behavior store with direct scope and structural lookup views."""
    def __init__(self):
        super().__init__()
        self.by_scope, self.by_term = {}, {}
        self.execution = {}  # Subexpression reuse, separate from acquired evidence.
        self._records, self._snapshots, self.acquisition = {}, {}, {}
        self.by_type, self.type_revision = {}, {}

    def __setitem__(self, key, behavior):
        term, scope, observations = key
        kind = behavior.structure.type
        typed = self.by_type.setdefault((scope, observations, kind), [])
        previous = self.get(key)
        if previous is None:
            typed.append(behavior)
            revision = observations, kind
            self.type_revision[revision] = self.type_revision.get(revision, 0) + 1
        elif previous is not behavior:
            typed[typed.index(previous)] = behavior
        super().__setitem__(key, behavior)
        self.by_scope.setdefault((scope, observations), {})[term] = behavior
        self.by_term.setdefault((term, observations), {})[scope] = behavior
        records = self._records.get((scope, observations))
        if records is not None:  # Only scopes requested by a capability need evidence wrappers.
            records[term] = Discovery(evidence=(behavior,))
        self._snapshots.pop((scope, observations), None)

    def __delitem__(self, key):
        term, scope, observations = key
        behavior = self[key]
        super().__delitem__(key)
        kind = behavior.structure.type
        self.by_type[scope, observations, kind].remove(behavior)
        self.type_revision[observations, kind] += 1
        del self.by_scope[scope, observations][term]
        del self.by_term[term, observations][scope]
        records = self._records.get((scope, observations))
        if records is not None:
            del records[term]
        self._snapshots.pop((scope, observations), None)
        self.acquisition.pop((scope, observations), None)

    def records(self, scope, observations):
        identity = scope, observations
        if identity not in self._snapshots:
            if identity not in self._records:
                self._records[identity] = {term: Discovery(evidence=(behavior,))
                                          for term, behavior in self.by_scope.get(identity, {}).items()}
            self._snapshots[identity] = tuple(self._records[identity].values())
        return self._snapshots[identity]

    def clear(self):
        super().clear()
        self.by_scope.clear()
        self.by_term.clear()
        self.execution.clear()
        self._records.clear()
        self._snapshots.clear()
        self.acquisition.clear()
        self.by_type.clear()
        self.type_revision.clear()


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
    constraints: tuple[AcceptanceConstraint, ...] = ()


@dataclass(slots=True)
class PendingCompletion:
    hypothesis: Hypothesis
    requirement: Requirement
    reconstruct: bool
    surroundings: object
    attempted: set = field(default_factory=set)
    cursor: int = 0


@dataclass(frozen=True, slots=True)
class VerificationCandidate:
    discovery: Discovery
    rank: Rank | None
    source: Opportunity
    incumbent: Term
    promising: bool


@dataclass(slots=True)
class LearningState:
    """S = (P, L, E). A revision identifies the current program context."""
    program: Term
    language: Language
    evidence: list[Discovery | Assessment] = field(default_factory=list)
    revision: int = 0
    rank: Rank | None = None
    pending: dict = field(default_factory=dict)
    contributions: list = field(default_factory=list)
    feasible: bool = True
    established: frozenset = frozenset()
    frontier: Frontier | None = None
    _witness_cursor: int = 0
    _witnesses: dict = field(default_factory=dict)
    _witness_snapshot: tuple = ()

    def verified_witnesses(self):
        """Index newly verified structural witnesses; history remains reporting evidence."""
        previous = len(self._witnesses)
        for index in range(self._witness_cursor, len(self.evidence)):
            item = self.evidence[index]
            if (isinstance(item, Assessment) and item.valid
                    and isinstance(item.modification, ProgramModification)
                    and isinstance(item.modification.replacement, Application)):
                term = item.modification.replacement
                self._witnesses.setdefault(self.frontier.computation.structural_key(term), Witness(term, ()))
        self._witness_cursor = len(self.evidence)
        if len(self._witnesses) != previous:
            self._witness_snapshot = tuple(self._witnesses.values())
        return self._witness_snapshot


class RCA:
    """One learning lifecycle for all declared objectives and value types."""

    def __init__(self, task: Task, *, policies: LearningPolicies | None = None,
                 agenda: Agenda | None = None, telemetry: Telemetry | None = None):
        self.task = task
        self.telemetry = telemetry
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
        self._indexes = {}
        self._behaviors = BehaviorCache()
        self._unavailable_behaviors = set()
        self._requirements = {}
        self._requirement_objective = self.task.objective
        self._consumer_revision, self._consumers = None, {}
        self._site_identity, self._consumer_sites, self._site_evidence = None, {}, {}
        self._site_expectations = {}
        self._verification_groups, self._verification_turns, self._verification_seen = {}, {}, set()
        self._verification_epoch = None
        self._verification_sources = None
        self._verification_assessed = set()
        self._verification_incumbents, self._verification_promising = {}, {}
        self._verification_generation = 0
        state, reason, error = None, "exception", None
        if self.telemetry is not None:
            self.telemetry.start(self.task, self.budget)
        try:
            self.state = state = self.initialize()
            if self.telemetry is not None:
                self.telemetry.initialized(state, self.task)
            while True:
                if not self.budget.available():
                    reason = "budget"
                    break
                if self.policies.should_stop(self.state, self.task):
                    reason = "policy"
                    break
                self.agenda.refresh(chain(self.verification_offers(), self.investigation_offers()))
                ready = self.agenda.eligible()
                if self._streams:
                    offered = {item.key for item in self.agenda.offered}
                    for key in self._streams.keys() - offered:
                        del self._streams[key]
                item = self.policies.select_investigation(self.state, self.task, ready)
                if item is None:
                    reason = "no_selection" if ready else "exhausted"
                    break
                if not self.budget.available():
                    reason = "budget"
                    break
                self.step(item)
            return self.state
        except BaseException as caught:
            error = caught
            raise
        finally:
            if self.telemetry is not None:
                self.telemetry.finish(self, state, reason, error)

    def work_identity(self, item):
        # Pool growth reopens exhausted work without resetting an unfinished pass.
        investigation = item.investigation
        if investigation.evidence_method is not None:
            context = investigation.subject
            return self.task.fit, id(self.task.objective), context.path, self.evidence_dependency(context)
        if isinstance(investigation.subject, Hypothesis) or investigation.purpose in ("prepare", "retrieve"):
            return None
        if (investigation.purpose in ("explore", "complete") and isinstance(investigation.subject, Context)
                and not investigation.subject.path):
            # Root construction depends on the task's fixed requirement, not its incumbent.
            # Stable definition semantics also keep pending bindings valid as L develops.
            return None
        return self.state.revision, self.state.language.revision

    def investigation_offers(self):
        """Give each bank consumer a revision independent of other completion methods."""
        fit = self.task.fit
        revisions = self._behaviors.type_revision
        language = self.state.language
        if self._consumer_revision != language.revision:
            self._consumers = {}
            for definition in language.definitions():
                if definition.on_evidence is not None:
                    inputs = tuple(dict.fromkeys(arg.type for arg in definition.inputs if arg.role == "operand"))
                    self._consumers.setdefault(definition.output, []).append((definition.name, inputs))
            self._consumer_revision = language.revision
        site_identity = self.state.revision, language.revision, fit, id(self.task.objective)
        if self._site_identity != site_identity:
            self._site_identity = site_identity
            self._consumer_sites.clear()
            self._site_evidence.clear()
            self._site_expectations.clear()
        versions = {}
        for key, investigation in self.policies.investigations(self.state, self.task):
            yield key, investigation
            context = investigation.subject
            if investigation.purpose != "complete" or not isinstance(context, Context):
                continue
            site = key, context
            if site not in self._consumer_sites:
                output = self.computation.child_at(self.state.program, context.path).type
                self._consumer_sites[site] = tuple((("evidence", key, name), name, inputs)
                                                   for name, inputs in self._consumers.get(output, ()))
            for consumer_key, name, inputs in self._consumer_sites[site]:
                existing = self.agenda.entries.get(consumer_key)
                if (existing is not None and existing.investigation.revision[0] == site_identity
                        and existing.investigation.subject == context and not existing.resolved):
                    # Active bank readers already see appends. Only exhausted work needs a new offer revision.
                    yield consumer_key, existing.investigation
                    continue
                if inputs not in versions:
                    counts = tuple((revisions.get((fit, kind), 0), len(self.state.frontier.buckets.get(kind, ())))
                                   for kind in inputs)
                    versions[inputs] = counts if all(published or retained for published, retained in counts) else None
                counts = versions[inputs]
                if counts is None:
                    continue
                revision = site_identity, context, counts
                if existing is not None and existing.investigation.revision == revision:
                    yield consumer_key, existing.investigation
                else:
                    yield consumer_key, replace(investigation, revision=revision, evidence_method=name,
                                                expected=self._site_expectation(context))

    def _site_expectation(self, context: Context) -> float | None:
        """Report whether fitting evidence leaves the site open, satisfied, or unknown."""
        if context in self._site_expectations:
            return self._site_expectations[context]
        if context.path:
            parent = Context(context.revision, context.path[:-1])
            if self._site_expectation(parent) == 0.:
                self._site_expectations[context] = 0.
                return 0.
        fit = self.task.fit
        try:
            requirement = self.derive_requirement(context, fit.scope)
        except (ValueError, FloatingPointError):
            requirement = None
        if isinstance(requirement, ContextualRequirement):
            pullback = requirement.specialization
            requirement = (pullback.requirement if pullback is not None
                           and pullback.guarantee != "surrogate" else None)
        satisfied = getattr(requirement, "satisfied", None)
        expected = None
        if satisfied is not None:
            term = self.computation.child_at(self.state.program, context.path)
            behavior = self._behaviors.get((self.computation.structural_key(term), requirement.scope, fit))
            if behavior is not None:
                result = satisfied(behavior)
                if result is not None:
                    expected = float(not result)
        self._site_expectations[context] = expected
        return expected

    def attach_root(self, discovery, *, contextual=False):
        """Attach independent root computations to the revision being verified now."""
        records = chain(discovery.hypotheses, (change for change in discovery.modifications
                                              if isinstance(change, ProgramModification)))
        if all(record.context is None or record.context.revision == self.state.revision
               or (not contextual and record.context.path) for record in records):
            return discovery
        def current(context):
            return (Context(self.state.revision, context.path) if context is not None
                    and context.revision != self.state.revision and (contextual or not context.path) else context)
        return replace(discovery,
            hypotheses=tuple(replace(hypothesis, context=current(hypothesis.context))
                             for hypothesis in discovery.hypotheses),
            modifications=tuple(replace(modification, context=current(modification.context))
                                if isinstance(modification, ProgramModification) else modification
                                for modification in discovery.modifications))

    def attach_investigation(self, discovery, investigation):
        """Reattach surviving work before acquisition and again before commitment."""
        if isinstance(investigation.subject, Hypothesis):
            return self.attach_root(discovery, contextual=True)
        if investigation.evidence_method is not None:
            return self.attach_root(discovery, contextual=True)
        if (isinstance(investigation.subject, Context) and not investigation.subject.path
                or investigation.purpose == "retrieve"):
            return self.attach_root(discovery)
        return discovery

    def evidence_dependency(self, context):
        if not context.path:
            return None
        if context not in self._site_evidence:
            try:
                key = self.derive_requirement(context, self.task.fit.scope).evidence_key()
            except (ValueError, FloatingPointError):
                key = None
            self._site_evidence[context] = context if key is None else key
        return self._site_evidence[context]

    def verification_offers(self):
        task = self.task
        sources = task.fit, task.verification, id(task.objective), id(task.costs)
        if sources != self._verification_sources:
            self._verification_sources = sources
            self._verification_groups.clear()
            self._verification_turns.clear()
            self._verification_promising.clear()
        epoch = self.state.revision, sources
        if epoch != self._verification_epoch:
            self._verification_epoch = epoch
            self._verification_seen.clear()
            self._verification_assessed.clear()
            self._verification_incumbents.clear()
        if self._verification_groups:
            expected = any(group[0].revision == self.state.revision for group in self._verification_promising)
            yield "verify", Investigation("verify", Context(self.state.revision),
                                          revision=(epoch, self._verification_generation), expected=float(expected))

    def enqueue_verification(self, discovery, change, source):
        context = change.context
        if context.revision != self.state.revision or not self.budget.available():
            return
        identity = context.path, self.computation.structural_key(change.replacement)
        if identity in self._verification_seen:
            if self.telemetry is not None:
                self.telemetry.verification_duplicate()
            return
        self._verification_seen.add(identity)
        evidence = discovery.priority_evidence
        started = process_time() if self.telemetry is not None else None
        rank, requirement, scope = None, None, None
        if self.applicable_priority(evidence, context):
            requirement = evidence.requirement
            scope = evidence.behavior.scope
            rank = evidence.rank
            method = getattr(requirement, "priority_rank", None)
            if rank is None and callable(method):
                try:
                    rank = method(evidence.behavior)
                except (ValueError, FloatingPointError):
                    pass  # Insufficient fitting evidence leaves the proposal unranked.
        # Requirements can contain arrays. The original discovery retains the object.
        group = context, scope, id(requirement)
        if rank is not None and group not in self._verification_incumbents:
            incumbent = self.computation.child_at(self.state.program, context.path)
            behavior = self._behaviors.get((self.computation.structural_key(incumbent), scope, self.task.fit))
            prior = evidence.incumbent_rank
            if prior is None and behavior is not None and callable(method):
                try:
                    prior = method(behavior)
                except (ValueError, FloatingPointError):
                    pass
            self._verification_incumbents[group] = prior
        prior = self._verification_incumbents.get(group)
        promising = rank is not None and prior is not None and rank < prior
        # Costs break fitting ties while all candidates remain available.
        if rank is not None:
            rank += (self.task.costs.description(change.replacement, self.computation),)
        cpu = 0. if started is None else process_time() - started
        candidate = VerificationCandidate(
            Discovery(evidence=discovery.evidence, modifications=(change,),
                      priority_evidence=evidence), rank, source, self.state.program, promising)
        self._verification_groups.setdefault(group, []).append(candidate)
        if promising:
            self._verification_promising[group] = self._verification_promising.get(group, 0) + 1
        self._verification_generation += 1
        if self.telemetry is not None:
            self.telemetry.verification_enqueued(rank is not None, False, cpu)

    def applicable_priority(self, evidence, context):
        if evidence is None or evidence.behavior is None:
            return False
        scope = evidence.behavior.scope
        if scope != evidence.requirement.scope or scope.partition != self.task.fit.scope.partition:
            return False
        origin, observations = evidence.context_key
        if observations is not self.task.fit:
            return False
        if context == origin:
            return True
        if context.path == origin.path and context.path:
            key = getattr(evidence.requirement, "evidence_key", None)
            return key is not None and key() == self.evidence_dependency(context)
        # A predictive root target survives changes to the incumbent.
        return (not context.path and not origin.path and
                self._requirements.get(self.requirement_key(context, scope)) is evidence.requirement)

    def verification_candidates(self):
        while self._verification_groups and self.budget.available():
            group = self.policies.verification_group(self._verification_groups,
                self._verification_promising, self.state.revision, self.agenda.entries["verify"].services)
            candidates = self._verification_groups.pop(group)
            turn = self._verification_turns.get(group, 0)
            origin = group[0]
            context = Context(self.state.revision, origin.path)
            comparable = origin == context or self.applicable_priority(candidates[0].discovery.priority_evidence, context)
            candidate = candidates.pop(self.policies.select_verification(candidates, turn, comparable=comparable))
            if candidate.promising:
                remaining = self._verification_promising[group] - 1
                if remaining:
                    self._verification_promising[group] = remaining
                else:
                    del self._verification_promising[group]
            self._verification_turns[group] = turn + 1
            if candidates:
                self._verification_groups[group] = candidates
            discovery = candidate.discovery
            change = discovery.modifications[0]
            if origin != context:
                if context.path:
                    try:
                        before = self.computation.child_at(candidate.incumbent, context.path)
                        current = self.computation.child_at(self.state.program, context.path)
                    except ValueError:
                        self.verification_invalidated()
                        continue
                    if (not self.computation.structural_equal(before, current)
                            and not self.applicable_priority(discovery.priority_evidence, context)):
                        self.verification_invalidated()
                        continue
                discovery = replace(discovery, modifications=(replace(change, context=context),))
                if self.telemetry is not None:
                    self.telemetry.verification_rebased()
            identity = context.path, self.computation.structural_key(change.replacement)
            if identity in self._verification_assessed:
                continue
            self._verification_assessed.add(identity)
            self._verification_source = candidate.source
            yield discovery

    def verification_invalidated(self):
        if self.telemetry is not None:
            self.telemetry.verification_invalidated()

    def step(self, item: Opportunity) -> None:
        """Investigate, verify applicable changes, and record one service."""
        assessments = []
        origins = {}
        started_cpu = process_time()
        expenditure = 0
        self._service_remaining = self.policies.service_width
        self._acquisition_remaining = self.policies.service_width
        identity = self.work_identity(item)
        verifying = item.investigation.purpose == "verify"
        if verifying:
            revision = item.investigation.revision
            work = iter(self.acquire(self.verification_candidates()))
        else:
            stream = self._streams.get(item.key)
            if stream is None or stream[0] != identity:
                work = self.service_events(self.investigate(item.investigation))
                stream = self._streams[item.key] = identity, item.investigation.revision, iter(work)
            _, revision, work = stream
        status = "pending"
        for _ in range(1 if verifying else self.policies.service_width):
            if not self.budget.available():
                break
            discovery = next(work, None)
            if discovery is None:
                status = "exhausted"
                if not verifying:
                    del self._streams[item.key]
                break
            discovery = self.attach_investigation(discovery, item.investigation)
            expenditure += discovery.work
            self._service_remaining -= 1
            self.state.evidence.append(discovery)
            for evidence in discovery.evidence:
                if isinstance(evidence, Behavior):
                    self.state.frontier.remember(evidence.structure)
            for hypothesis in discovery.hypotheses:
                if isinstance(hypothesis.structure, Application):
                    self.state.language.usage.setdefault(hypothesis.structure.definition, KnowledgeUse()).activations += 1
                if not self.computation.unresolved(hypothesis.structure):
                    self.state.frontier.remember(hypothesis.structure)
            if not verifying and discovery.modifications and isinstance(discovery.modifications[0], ProgramModification):
                self.state.frontier.remember(discovery.modifications[0].replacement)
                self.enqueue_verification(discovery, discovery.modifications[0], item)
                verified = ()
            else:
                verified = tuple(self.verify(discovery))
            self.state.evidence.extend(verified)
            assessments.extend(verified)
            if verifying:
                origins.update((assessment, self._verification_source) for assessment in verified)
            if not self.policies.continue_investigation(
                    item.investigation, self.state, self.task, tuple(assessments)):
                break
        gain, committed = self.develop(tuple(assessments))
        source = origins.get(committed)
        if gain is not None:
            for _, term in self.computation.occurrences(self.state.program):
                if isinstance(term, Application):
                    self.state.language.usage.setdefault(term.definition, KnowledgeUse()).contributions.add(self.state.revision)
            sources = tuple(self.computation.structural_key(term)
                            for _, term in self.computation.occurrences(self.state.program))
            self.state.contributions.append(((source or item).key, self.state.revision, gain, sources))
        cpu_seconds = process_time() - started_cpu
        self.agenda.finish(item, revision=revision, gain=gain, status=status, gain_source=source,
                           expenditure=max(1, expenditure), cpu_seconds=cpu_seconds)
        self.budget.services += 1
        if self.telemetry is not None:
            self.telemetry.service(item, status, max(1, expenditure), cpu_seconds, self.state)
        self._acquisition_remaining = None
        self._service_remaining = None

    def service_events(self, discoveries):
        """A batched result cannot make whole-program verification unbounded."""
        for discovery in discoveries:
            if len(discovery.modifications) > 1:
                for index, modification in enumerate(discovery.modifications):
                    if not self.budget.available():
                        return
                    yield replace(discovery, modifications=(modification,), work=discovery.work if index == 0 else 1)
            else:
                yield discovery
            if discovery.status == "exhausted":
                return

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
        if len({constraint.key for constraint in task.constraints}) != len(task.constraints):
            raise ValueError("Acceptance constraint keys must be distinct")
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
        state.feasible, state.established = self.check_constraints(state.program)
        return state

    def check_constraints(self, program):
        established = set()
        feasible = True
        for constraint in self.task.constraints:
            if not self.budget.available():
                return False, frozenset(established)
            observations = next((part for part in (self.task.fit, self.task.verification)
                                 if part.scope == constraint.scope), None)
            if observations is None:
                raise ValueError("Acceptance conditions must name a complete declared partition")
            behavior = self.observe(program, constraint.scope)
            satisfied = bool(constraint.satisfied(behavior.values, observations.targets))
            if satisfied:
                established.add(constraint.key)
            elif constraint.mandatory:
                feasible = False
        return feasible, frozenset(established)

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

    def request(self, requirement, hypothesis=None, *, bank=False):
        if not self.budget.available():
            return None
        if hypothesis is not None and hypothesis.structure.type != requirement.output_type:
            raise ValueError("Completion requires a compatible requirement")
        specialization = requirement.specialization if isinstance(requirement, ContextualRequirement) else None
        if specialization is not None and specialization.requirement.scope != requirement.scope:
            requirement = specialization.requirement
        investigation = Investigation("complete", hypothesis or requirement)
        fit = self.task.fit
        observations = self.computation.select_observations(fit, requirement.scope,
                                                            self.task.target_type)
        evidence = self.applicable_evidence(investigation, requirement.scope, requirement=requirement,
                                            publish_only=bank)
        def available():
            return self.task.fit is fit and self.budget.available()

        def operands(kind, start, stop):
            if self.task.fit is not fit:
                return ()
            identity = requirement.scope, fit, kind
            cached = self._behaviors.by_type.get(identity, ())
            if start >= len(cached):
                self.applicable_evidence(investigation, requirement.scope, publish_only=True)
                cached = self._behaviors.by_type.get(identity, ())
            return cached[start:stop]
        return CapabilityRequest(requirement, observations,
                                 tuple(self.state.language.definitions()),
                                 evidence,
                                 self.computation, getattr(self, "_service_remaining", None) or self.policies.service_width,
                                 available,
                                 self.state.language.type_definition(self.task.input_type).row_count(
                                     observations.inputs), hypothesis, specialization,
                                 lambda key, factory: self.index(requirement.scope, key, factory, source=fit),
                                 self.policies.capability_work,
                                 latest_evidence=lambda: self._behaviors.records(requirement.scope, fit),
                                 bank_operands=operands if bank else None)

    def index(self, scope, key, factory, *, source=None):
        """Own disposable search evidence; its representation belongs to the capability."""
        source = self.task.fit if source is None else source
        if scope.partition != source.scope.partition:
            raise ValueError("Matching indexes receive fitting observations only")
        identity = scope, source, key
        if identity not in self._indexes:
            self._indexes[identity] = factory()
        return self._indexes[identity]

    def fitting_requests(self, requirement, hypothesis, reconstruct):
        """Refine fitting on declared ordered prefixes, never verification rows."""
        width = self.policies.observation_rows
        context = hypothesis.context
        observations = self.computation.select_observations(self.task.fit, requirement.scope, self.task.target_type)
        size = self.state.language.type_definition(self.task.input_type).row_count(observations.inputs)
        rows = requirement.scope.rows or tuple(range(size))
        if width is not None and context is not None:
            while width < size and self.budget.available():
                scope = ObservationScope(requirement.scope.partition, rows[:width])
                current = Context(self.state.revision, context.path)
                if reconstruct:
                    local = self.task.objective.discrepancy(self.observe(
                        self.computation.child_at(self.state.program, context.path), scope))
                else:
                    local = self.derive_requirement(current, scope)
                if local is not None:
                    request = self.request(local, replace(hypothesis, context=current))
                    if request is not None:
                        yield request
                width *= 2
        if self.budget.available():
            request = self.request(requirement, hypothesis)
            if request is not None:
                yield request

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
                if compatible and definition.schema is not None:
                    expansion = self.computation.instantiate(structure)
                    for discovery in self.complete(Hypothesis(expansion), requirement, reconstruct=reconstruct):
                        returned = False
                        for result in discovery.hypotheses:
                            if self.computation.unresolved(result.structure):
                                continue
                            bindings = self.computation.recover_bindings(expansion, result.structure)
                            formals = {slot.index for slot in self.computation.unresolved(structure)}
                            instance = self.computation.bind(structure, {i: value for i, value in bindings.items() if i in formals})
                            if not self.computation.structural_equal(self.computation.instantiate(instance), result.structure):
                                continue  # A fitted relation must reconstruct the primitive result.
                            returned = produced = True
                            yield from self.complete(Hypothesis(instance, hypothesis.context), requirement,
                                                     reconstruct=reconstruct)
                        if not returned:
                            yield Discovery()
                if compatible and definition.complete is not None:
                    for request in self.fitting_requests(requirement, hypothesis, reconstruct):
                        for discovery in self.capability_results(definition.complete(request), definition.name):
                            for result in self.completed(discovery, requirement, reconstruct=reconstruct, parent=hypothesis):
                                produced = True
                                yield result
                for path, slot in self.computation.occurrences(structure):
                    if not isinstance(slot, Slot) or not self.budget.available():
                        continue
                    owner = self.computation.child_at(structure, path[:-1])
                    enumerate_arguments = self.state.language.definition(owner.definition).enumerate_arguments
                    if enumerate_arguments is None:
                        continue
                    known = {i: arg for i, arg in enumerate(owner.arguments)
                             if not self.computation.unresolved(arg)}
                    values = iter(enumerate_arguments(path[-1], known, slot.type))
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
                        candidate = replace(hypothesis, structure=bound,
                            requirements=tuple((i, req) for i, req in hypothesis.requirements if i != slot.index))
                        for result in self.completed(Discovery(hypotheses=(candidate,)), requirement,
                                                     reconstruct=reconstruct, parent=hypothesis):
                            produced = True
                            yield result
                    break
            if not produced and self.budget.available():
                self.defer(hypothesis, requirement, reconstruct)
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
        comparison = None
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
        priority = None
        if hypothesis.context is not None and permitted:
            modifications = (ProgramModification(hypothesis.context, structure, "compose"),)
            if self.computation.structural_equal(behavior.structure, structure):
                dependency = hypothesis.context, self.task.fit
                priority = (RequirementEvidence(requirement, dependency, behavior)
                            if comparison is None else replace(comparison, context_key=dependency))
        if self.budget.available():
            yield Discovery(evidence=evidence, hypotheses=(hypothesis,), modifications=modifications,
                            priority_evidence=priority)

    def capability_results(self, results, definition=None):
        iterator = iter(results)
        while self.budget.available():
            started = process_time()
            discovery = next(iterator, None)
            if definition is not None:
                usage = self.state.language.usage.setdefault(definition, KnowledgeUse())
                usage.cpu_seconds += process_time() - started
            if discovery is None:
                return
            if discovery.status == "exhausted":
                yield replace(discovery, status="pending")
                return
            yield discovery

    def completed(self, discovery, requirement, *, reconstruct=False, parent=None):
        """Keep batch expenditure with the first discovery, even at the deadline."""
        results = self._complete_results(discovery, requirement, reconstruct=reconstruct, parent=parent)
        first = next(results, None)
        if first is not None:
            yield replace(first, work=first.work + discovery.work - 1) if discovery.work > 1 else first
            yield from results
            return
        hypotheses = []
        for hypothesis in discovery.hypotheses:
            try:
                self.computation.validate(hypothesis.structure, allow_slots=True)
            except ValueError:
                continue
            hypotheses.append(hypothesis)
        yield Discovery(hypotheses=tuple(hypotheses), work=discovery.work)

    def _complete_results(self, discovery, requirement, *, reconstruct, parent):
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
                self.defer(hypothesis, requirement, reconstruct)
                yield Discovery(hypotheses=(hypothesis,))  # No recursive completion without binding progress.
            else:
                yield from self.complete(hypothesis, requirement, reconstruct=reconstruct)

    def defer(self, hypothesis, requirement, reconstruct=False):
        """Remember a dependency once; only compatible pool growth reopens it."""
        slots = self.computation.unresolved(hypothesis.structure)
        if not slots:
            return
        self.computation.validate(hypothesis.structure, allow_slots=True)
        for index, demand in hypothesis.requirements:
            slot = next((slot for slot in slots if slot.index == index), None)
            if (slot is None or slot.type != demand.output_type
                    or requirement.scope.partition != self.task.fit.scope.partition):
                raise ValueError("Operand demand must match an unresolved slot and fitting scope")
            size = self.state.language.type_definition(self.task.input_type).row_count(self.task.fit.inputs)
            parent_rows = self.computation.row_positions(self.task.fit.scope, requirement.scope, size)
            self.computation.row_positions(requirement.scope, demand.scope, len(parent_rows))
        context = hypothesis.context
        surroundings = (None if context is None else (
            self.computation.context_key(self.state.program, context.path),
            self.computation.structural_key(self.computation.child_at(self.state.program, context.path))
            if reconstruct else None))
        key = (self.computation.structural_key(hypothesis.structure), surroundings,
               requirement.scope, reconstruct,
               tuple(i for i, _ in hypothesis.requirements))
        self.state.pending.setdefault(key, PendingCompletion(hypothesis, requirement, reconstruct, surroundings))

    def resume_pending(self, pending):
        """Bind later discoveries through ordinary completion and whole-program verification."""
        hypothesis = pending.hypothesis
        context = hypothesis.context
        if context is not None:
            context = Context(self.state.revision, context.path)
            hypothesis = replace(hypothesis, context=context)
        slot = next((slot for slot in self.computation.unresolved(hypothesis.structure)
                     if slot.role == "operand"), None)
        if slot is None:
            return
        demand = dict(hypothesis.requirements).get(slot.index)
        def ingredients():
            terms = self.state.frontier.buckets.get(slot.type, ())
            while pending.cursor < len(terms) and self.budget.available():
                term = terms[pending.cursor]
                pending.cursor += 1
                yield Discovery(hypotheses=(Hypothesis(term),))
            if demand is not None:
                for definition in self.state.language.definitions(slot.type):
                    if definition.propose is not None and self.budget.available():
                        request = self.request(demand, Hypothesis(slot))
                        if request is not None:
                            for discovery in self.capability_results(definition.propose(request), definition.name):
                                yield from self.completed(discovery, demand)
        for discovery in ingredients():
            if not self.budget.available():
                return
            progressed = False
            for ingredient in discovery.hypotheses:
                term = ingredient.structure
                if term.type != slot.type or self.computation.unresolved(term):
                    continue
                key = self.computation.structural_key(term)
                if key in pending.attempted:
                    continue
                pending.attempted.add(key)
                bound = self.computation.bind(hypothesis.structure, {slot.index: term})
                remaining = tuple((i, req) for i, req in hypothesis.requirements if i != slot.index)
                progressed = True
                yield from self.complete(Hypothesis(bound, context, remaining), pending.requirement,
                                         reconstruct=pending.reconstruct)
            if not progressed:
                yield Discovery()  # Empty/cyclic proposals still spend their service allowance.

    def observe(self, structure: Term, scope: ObservationScope) -> Behavior:
        observations = next((part for part in (self.task.fit, self.task.verification)
                             if part.scope.partition == scope.partition), None)
        if observations is None:
            raise ValueError("Unknown observation scope")
        key = self.computation.structural_key(structure), scope, observations
        if key not in self._behaviors:
            cache = self._behaviors.execution.setdefault(observations, {})
            cached_parts = self._behaviors.by_term.get((key[0], observations), {})
            if not cached_parts:
                behavior = self.computation.evaluate(structure, observations, scope, cache=cache)
                self._behaviors[key] = behavior
                if self.telemetry is not None:
                    size = self.computation.language.type_definition(structure.type).row_count(behavior.values)
                    self.telemetry.observed(scope, acquired=size)
                return behavior
            kind = self.computation.language.type_definition(structure.type)
            size = self.computation.language.type_definition(self.task.input_type).row_count(observations.inputs)
            base_rows = observations.scope.rows or tuple(range(size))
            wanted = scope.rows if scope.rows is not None else base_rows
            # Validation is necessary even when every requested row is cached.
            self.computation.row_positions(observations.scope, scope, size)
            parts, gathered = [], []
            remaining = set(wanted)
            if (kind.concatenate is not None and kind.select_rows is not None
                    and self.computation.row_local(structure)):
                for cached_scope, cached in cached_parts.items():
                    rows = cached_scope.rows if cached_scope.rows is not None else base_rows
                    selected = [(i, row) for i, row in enumerate(rows) if row in remaining]
                    if selected:
                        parts.append(kind.select_rows(cached.values, [i for i, _ in selected]))
                        gathered.extend(row for _, row in selected)
                        remaining.difference_update(row for _, row in selected)
                    if not remaining:
                        break
            if not parts:
                self._behaviors[key] = self.computation.evaluate(structure, observations, scope, cache=cache)
            else:
                if remaining:
                    missing = tuple(row for row in wanted if row in remaining)
                    part = self.computation.evaluate(structure, observations,
                                                    ObservationScope(scope.partition, missing), cache=cache)
                    parts.append(part.values)
                    gathered.extend(missing)
                positions = {row: i for i, row in enumerate(gathered)}
                values = kind.select_rows(kind.concatenate(parts), [positions[row] for row in wanted])
                self._behaviors[key] = Behavior(structure, scope, values)
            if self.telemetry is not None:
                self.telemetry.observed(scope, acquired=len(remaining), reused=len(wanted) - len(remaining))
        elif self.telemetry is not None:
            size = self.computation.language.type_definition(structure.type).row_count(self._behaviors[key].values)
            self.telemetry.observed(scope, reused=size, cache_hit=True)
        return self._behaviors[key]

    def investigate(self, investigation: Investigation) -> Iterable[Discovery]:
        """Dispatch declared methods through the same completion and verification lifecycle."""
        if not self.budget.available():
            return
        if investigation.purpose in ("prepare", "retrieve"):
            definition = self.state.language.definition(investigation.subject)
            context = Context(self.state.revision)
            requirement = self.derive_requirement(context, self.task.fit.scope)
            if investigation.purpose == "prepare":
                request = self.request(requirement)
                if request is not None:
                    for discovery in self.capability_results(definition.prepare(request), definition.name):
                        if (discovery.evidence and not discovery.hypotheses and not discovery.modifications
                                and all(isinstance(item, Behavior) for item in discovery.evidence)):
                            # Prepared kernels return already evaluated fitting computations.
                            for item in discovery.evidence:
                                if item.scope != requirement.scope:
                                    raise ValueError("Prepared behavior must align with the fitting scope")
                                kind = self.state.language.type_definition(self.computation.validate(item.structure))
                                if kind.row_count(item.values) != request.size:
                                    raise ValueError("Prepared behavior must align with the fitting rows")
                                key = self.computation.structural_key(item.structure), item.scope, self.task.fit
                                if key not in self._behaviors:
                                    self._behaviors[key] = item
                            yield discovery
                        else:
                            yield from self.completed(discovery, requirement)
            else:
                while self.budget.available():
                    term = self.state.frontier.next(self.budget.available, definitions=(definition,))
                    if term is None:
                        return
                    target = Context(self.state.revision) if term.type == requirement.output_type else None
                    yield from self.complete(Hypothesis(term, target), requirement)
            return
        if investigation.purpose == "abstract":
            for modification in self.abstract(investigation.subject):
                if not self.budget.available():
                    return
                yield Discovery(modifications=(modification,))
            return
        if isinstance(investigation.subject, Hypothesis):
            yield from self.resume_pending(self.state.pending[investigation.revision[0]])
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
        if investigation.evidence_method is not None:
            definition = self.state.language.definition(investigation.evidence_method)
            request = self.request(requirement, Hypothesis(
                self.computation.child_at(self.state.program, context.path), context), bank=True)
            if request is not None:
                for discovery in self.capability_results(definition.on_evidence(request), definition.name):
                    yield from self.completed(discovery, requirement)
            return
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
            def replacements():
                for term in tuple(self.state.frontier.buckets.get(requirement.output_type, ())):
                    if not self.budget.available():
                        return
                    if not self.computation.structural_equal(
                            term, self.computation.child_at(self.state.program, context.path)):
                        yield from self.complete(Hypothesis(term, context), requirement, reconstruct=reconstruct)
            def proposals(definition, method):
                request = self.request(requirement, Hypothesis(
                    self.computation.child_at(self.state.program, context.path), context))
                if request is not None and self.budget.available():
                    for discovery in self.capability_results(method(request), definition.name):
                        yield from self.completed(discovery, requirement, reconstruct=reconstruct)
            methods = [iter(proposals(definition, method)) for definition in self.state.language.definitions(requirement.output_type)
                       for method in (definition.propose, definition.join)
                       if method is not None and (reconstruct or definition.on_evidence is None)]
            if reconstruct:
                methods.insert(0, iter(replacements()))
            pending = deque(methods)
            while pending and self.budget.available():
                method = pending.popleft()
                discovery = next(method, None)
                if discovery is not None:
                    pending.append(method)
                    yield discovery
            if not reconstruct:
                yield from replacements()
        else:
            raise NotImplementedError(investigation.purpose)

    def abstract(self, witnesses: tuple[Witness, ...]) -> Iterable[LanguageModification]:
        """Propose structurally reconstructible definitions from discoveries."""
        existing = {self.computation.structural_key(item.schema) for item in self.state.language.acquired}
        names = {item.name for item in (*self.state.language.primitives, *self.state.language.acquired)}
        serial = len(names)
        groups = {}
        for witness in witnesses:
            if isinstance(witness.structure, Application):
                groups.setdefault((witness.structure.type, witness.structure.definition), []).append(witness)
        supports = chain((tuple(group) for group in groups.values() if len(group) > 2),
                         combinations(witnesses, 2))
        for group in supports:
            if not self.budget.available():
                return
            # Different root operations anti-unify to a slot, never a definition.
            if len({(witness.structure.type, witness.structure.definition) for witness in group}) != 1:
                continue
            schema, support = self.computation.generalize(tuple(witness.structure for witness in group))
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
            method = self.state.language.definition(schema.definition).generalize
            if method is not None:
                for related in method(definition, support, self.computation):
                    if not self.budget.available():
                        return
                    yield related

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
                    if self.telemetry is not None:
                        self.telemetry.abstraction_invalid()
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
            if self.telemetry is not None:
                self.telemetry.abstraction_invalid()
            return None
        if not modification.witnesses and self.telemetry is not None:
            self.telemetry.abstraction_invalid()
        if not modification.witnesses or not self.budget.available():
            return None
        return Assessment(modification=modification, evidence=modification.witnesses,
                          valid=True, utility=utility)

    def acquire(self, discoveries):
        """Stage comparative evidence only under an objective's rejection contract.

        One candidate uses one service. Partial evidence can reject, never
        authorize commitment; survivors still use the ordinary full verification.
        """
        width = self.policies.observation_rows
        factory = getattr(self.task.objective, "comparison", None)
        kind = self.state.language.type_definition(self.task.output_type)
        for discovery in discoveries:
            if not self.budget.available():
                return
            if width is None or factory is None or kind.concatenate is None or not self.state.feasible:
                yield discovery
                continue
            for modification in discovery.modifications:
                if not isinstance(modification, ProgramModification):
                    yield replace(discovery, modifications=(modification,))
                    continue
                if modification.context.revision != self.state.revision:
                    continue
                root = self.computation.substitute(self.state.program, modification.context.path,
                                                  modification.replacement)
                if not self.computation.row_local(root):
                    yield replace(discovery, modifications=(modification,))
                    continue
                observations = self.task.verification
                size = self.state.language.type_definition(self.task.input_type).row_count(observations.inputs)
                rows = observations.scope.rows or tuple(range(size))
                comparison = factory(size, self.state.rank,
                    self.task.costs.description(root, self.computation),
                    self.task.costs.execution(root, observations, self.computation))
                parts, rejected = [], False
                blocks = 0
                for start in range(0, size, width):
                    if not self.budget.available():
                        return
                    scope = ObservationScope(observations.scope.partition, rows[start:start + width])
                    blocks += 1
                    try:
                        behavior = self.observe(root, scope)
                    except (ValueError, FloatingPointError):
                        rejected = True
                        if self.telemetry is not None:
                            self.telemetry.stage_rejected(invalid=True)
                        yield Discovery(work=blocks)
                        break
                    selected = self.computation.select_observations(observations, scope, self.task.target_type)
                    comparison.add(tuple(range(start, min(start + width, size))),
                                   self.task.objective.loss(behavior.values, selected.targets))
                    parts.append(behavior.values)
                    rejected = comparison.reject()
                    if rejected:
                        if self.telemetry is not None:
                            self.telemetry.stage_rejected()
                    if rejected:
                        yield Discovery(evidence=(behavior,), work=blocks)
                        break
                if not rejected and self.budget.available():
                    key = self.computation.structural_key(root), observations.scope, observations
                    self._behaviors[key] = Behavior(root, observations.scope, kind.concatenate(parts))
                    yield replace(discovery, hypotheses=(), modifications=(modification,), work=blocks)
            if not discovery.modifications:
                yield discovery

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
            feasible, established = self.check_constraints(program)
            preserves = self.state.established <= established
            if self.budget.available():
                yield Assessment(modification=modification, evidence=(*discovery.evidence, verification),
                                 valid=feasible and preserves, root=program, incumbent_rank=self.state.rank, rank=rank,
                                 scope=verification.scope, feasible=feasible, established=established)

    def _rank(self, behavior: Behavior) -> Rank:
        task = self.task
        loss = task.objective.loss(behavior.values, task.verification.targets)
        description = task.costs.description(behavior.structure, self.computation)
        execution = task.costs.execution(behavior.structure, task.verification, self.computation)
        return task.objective.rank(loss, description, execution)

    def applicable_evidence(self, investigation: Investigation,
                            scope: ObservationScope, *, requirement=None,
                            publish_only=False) -> tuple[Discovery | Assessment, ...]:
        """Reuse current fitting evidence; bound additional acquisition per service."""
        if scope.partition != self.task.fit.scope.partition:
            raise ValueError("Capabilities receive fitting evidence only")
        allowance = getattr(self, "_acquisition_remaining", None)
        remaining = self.policies.service_width if allowance is None else allowance
        identity = scope, self.task.fit
        cursor = self._behaviors.acquisition.get(identity, 0)
        terms = self.state.frontier.ordered
        while cursor < len(terms):
            if not self.budget.available() or remaining == 0:
                break
            term = terms[cursor]
            cursor += 1
            key = self.computation.structural_key(term), scope, self.task.fit
            if key not in self._behaviors and key not in self._unavailable_behaviors:
                try:
                    self.observe(term, scope)
                except (ValueError, FloatingPointError):
                    self._unavailable_behaviors.add(key)
                remaining -= 1
        self._behaviors.acquisition[identity] = cursor
        if allowance is not None:
            self._acquisition_remaining = remaining
        if publish_only:
            return ()
        records = self._behaviors.records(scope, self.task.fit)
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
                records += (Discovery(evidence=(RequirementEvidence(requirement, dependency),)),)
        return records

    def develop(self, verified: tuple[Assessment, ...]) -> tuple[float | None, Assessment | None]:
        """Choose a verified change and report the service outcome."""
        for assessment in verified:
            if isinstance(assessment.modification, LanguageModification):
                if self.policies.admit_definition(self.state, assessment):
                    self.admit(assessment)
                elif self.telemetry is not None:
                    self.telemetry.abstraction_declined(assessment)
        candidate = self.policies.select_program_change(self.state, verified)
        if candidate is None or not self._improves(candidate):
            return None, None
        gain = self.task.objective.gain(candidate.incumbent_rank, candidate.rank)
        self.commit(candidate)
        return gain, candidate

    def _improves(self, candidate: Assessment) -> bool:
        """Compare objective ranks for the same revision and scope."""
        modification = candidate.modification
        return (candidate.valid and isinstance(modification, ProgramModification)
                and modification.context.revision == self.state.revision
                and candidate.scope == self.task.verification.scope and candidate.root is not None
                and candidate.incumbent_rank == self.state.rank
                and candidate.rank is not None and self.state.rank is not None
                and (not candidate.feasible, candidate.rank) < (not self.state.feasible, self.state.rank))

    def commit(self, candidate: Assessment) -> None:
        """Commit a verified improvement for the current program revision."""
        if not self._improves(candidate):
            raise ValueError("Commit requires a verified improvement on the current revision")
        self.state.program = candidate.root
        self.state.rank = candidate.rank
        self.state.feasible = candidate.feasible
        self.state.established = candidate.established
        self.state.revision += 1
        self._site_evidence.clear()
        if self.telemetry is not None:
            self.telemetry.committed(self.state, self.task)
        for _, term in self.computation.occurrences(self.state.program):
            self.state.frontier.remember(term)

    def admit(self, candidate: Assessment) -> None:
        """Apply a justified Abstract transition to L."""
        if not self.policies.admit_definition(self.state, candidate):
            raise ValueError("Admission requires valid witnesses and positive declared utility")
        self.state.language.retain(candidate.modification.definition)
        if self.telemetry is not None:
            self.telemetry.admitted()
        self.state.language.set_retained(self.policies.retained_definitions(self.state))
