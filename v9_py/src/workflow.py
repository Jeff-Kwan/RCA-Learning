"""One RCA learning lifecycle, driven by declared primitives and an objective."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import chain
from time import process_time
from uuid import uuid4

from .computation import Computation, ContextualRequirement, InadmissibleArguments
from .language import KnowledgeUse, Language
from .frontier import Frontier
from .memory import BehaviorReference, LazyEvidence, PayloadCache, SourcePayloads, buffers
from .plugins import Argument, CapabilityRequest, CostModel, Definition, Objective, PrimitivePlugin
from .policies import LearningPolicies
from .representation import (
    AcceptanceConstraint, Application, Assessment, Behavior, Context, Discovery, DiscoveryOrigin, Hypothesis, Input,
    Investigation, LanguageModification, Observations, ObservationScope,
    ProgramModification, Rank, Requirement, RequirementEvidence, Slot, Term, TypeRef, Witness,
)
from .scheduler import Agenda, Budget, Opportunity, RunBudget
from .telemetry import Telemetry


_RESOLVED = object()


class BehaviorCache(dict):
    """Order published observations independently of numerical payload residency."""
    def __init__(self, capacity=Budget().cache_bytes):
        super().__init__()
        self.computation = None
        self.payloads = PayloadCache(capacity, lambda behavior: buffers(behavior.values))
        self.by_scope, self.by_term = {}, {}
        self.execution = {}  # Subexpression reuse, separate from acquired evidence.
        self._snapshots, self.acquisition = {}, {}
        self.by_type, self.type_revision = {}, {}

    def bind(self, computation):
        self.computation = computation

        def storage(behavior):
            kind = computation.language.type_definition(behavior.structure.type)
            return buffers(behavior.values) if kind.storage is None else kind.storage(behavior.values)

        self.payloads.storage = storage

    def source(self, observations):
        if observations not in self.execution:
            self.execution[observations] = SourcePayloads(self.payloads, observations)
        return self.execution[observations]

    def reference(self, behavior, observations, term=None, *, store=False):
        if self.computation is None or isinstance(behavior, BehaviorReference):
            return behavior
        computation = self.computation
        structure, scope = behavior.structure, behavior.scope
        term = computation.structural_key(structure) if term is None else term
        source = self.source(observations)
        scoped = source.setdefault(scope)
        if store:
            scoped[term] = behavior

        def load():
            cached = scoped.get(term)
            if cached is not None:
                return cached
            return computation.evaluate(structure, observations, scope, cache=source)

        return BehaviorReference(structure, scope, load, behavior)

    def protect(self, program, *sources):
        key = self.computation.structural_key(program)
        self.payloads.protected = {(source, source.scope, key) for source in sources}

    def __setitem__(self, key, behavior):
        term, scope, observations = key
        behavior = self.reference(behavior, observations, term, store=True)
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
        identity = scope, observations
        self.by_scope.setdefault(identity, {})[term] = (
            Discovery(evidence=(behavior,)) if identity in self._snapshots else behavior)
        self.by_term.setdefault((term, observations), {})[scope] = behavior
        if identity in self._snapshots:
            self._snapshots[identity] = None

    def __delitem__(self, key):
        term, scope, observations = key
        behavior = self[key]
        super().__delitem__(key)
        kind = behavior.structure.type
        self.by_type[scope, observations, kind].remove(behavior)
        self.type_revision[observations, kind] += 1
        del self.by_scope[scope, observations][term]
        del self.by_term[term, observations][scope]
        if (scope, observations) in self._snapshots:
            self._snapshots[scope, observations] = None
        self.acquisition.pop((scope, observations), None)

    def records(self, scope, observations):
        identity = scope, observations
        records = self.by_scope.setdefault(identity, {})
        if identity not in self._snapshots:
            # Materialize the ordered view in place, only for scopes read by a capability.
            for term, behavior in records.items():
                records[term] = Discovery(evidence=(behavior,))
            self._snapshots[identity] = None
        if self._snapshots[identity] is None:
            self._snapshots[identity] = tuple(records.values())
        return self._snapshots[identity]

    def clear(self):
        super().clear()
        self.by_scope.clear()
        self.by_term.clear()
        self.execution.clear()
        self.payloads.clear()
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
    requirement: Requirement | None
    reconstruct: bool
    surroundings: object
    fit: Observations
    objective: Objective
    attempted: set = field(default_factory=set)
    cursor: int = 0
    template_recipes: dict = field(default_factory=dict)


def _dependency_key(requirement):
    if requirement is None:
        return None
    identity = getattr(requirement, "dependency_key", None)
    key = identity() if identity is not None else None
    # Each pending completion retains the requirement objects for the lifetime of the key.
    return (type(requirement), requirement.output_type, requirement.scope,
            ("instance", id(requirement)) if key is None else ("equivalent", key))


@dataclass(frozen=True, slots=True)
class VerificationCandidate:
    discovery: Discovery
    rank: Rank | None
    source: Opportunity
    incumbent: Term
    promising: bool
    origin: DiscoveryOrigin


@dataclass(slots=True)
class VerificationGroup:
    candidates: list[VerificationCandidate] = field(default_factory=list)
    incumbent: Rank | None = None
    incumbent_ranked: bool = False
    turn: int = 0
    promising: int = 0


@dataclass(frozen=True, slots=True)
class RequirementSummary:
    scope: ObservationScope
    output_type: TypeRef
    identity: int
    dependency: Hashable | None = None

    def evidence_key(self):
        return self.dependency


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
    inherited_concrete: dict = field(default_factory=dict)
    activated_concrete: set = field(default_factory=set)
    retrieval_work: dict[str, int] = field(default_factory=dict)
    _witness_revision: int = -1
    _witness_snapshot: tuple = ()

    def verified_witnesses(self):
        if self._witness_revision != self.language.witness_revision:
            kind = self.frontier.computation.input_type
            self._witness_snapshot = tuple(witness for (source, _), witness in self.language.witnesses.items()
                                           if source == kind)
            self._witness_revision = self.language.witness_revision
        return self._witness_snapshot


class RCA:
    """One learning lifecycle for all declared objectives and value types."""

    def __init__(self, task: Task, *, policies: LearningPolicies | None = None,
                 agenda: Agenda | None = None, telemetry: Telemetry | None = None):
        self.task = task
        self.telemetry = telemetry
        self.policies = LearningPolicies() if policies is None else policies
        self.agenda = Agenda() if agenda is None else agenda
        self._priority_view = None
        self.budget: RunBudget
        self.computation: Computation
        self.state: LearningState

    def run(self) -> LearningState:
        self.budget = RunBudget(self.task.budget)
        self._task_identity = uuid4().hex
        self._replayed_witnesses = set()
        self._discovery_origin = DiscoveryOrigin(self._task_identity, "initial", (0, 0))
        self.agenda.entries.clear()
        self.agenda.refresh(())
        self.agenda.services = 0
        self._streams = {}
        self._indexes = {}
        self._behaviors = BehaviorCache(capacity=self.task.budget.cache_bytes)
        self._unavailable_behaviors = set()
        self._requirements = {}
        self._requirement_objective = self.task.objective
        self._priority_view = None
        self._consumer_revision, self._consumers = None, {}
        self._site_identity, self._site_offers, self._site_evidence = None, {}, {}
        self._contextual_proposal_turn = 0
        self._site_expectations = {}
        self._verification_ready, self._verification_drained = {}, {}
        self._verification_epoch = None
        self._verification_seen, self._verification_assessed = set(), set()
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
            self._streams.clear()
            self._verification_ready.clear()
            self._verification_drained.clear()

    def _compact_evidence(self, evidence, *, retain_dependency=False):
        if isinstance(evidence, BehaviorReference):
            return evidence
        if isinstance(evidence, Behavior):
            source = next((part for part in (self.task.fit, self.task.verification)
                           if part.scope.partition == evidence.scope.partition), None)
            return self._behaviors.reference(evidence, source) if source is not None else None
        if isinstance(evidence, RequirementEvidence):
            requirement = evidence.requirement
            if not isinstance(requirement, RequirementSummary):
                key = getattr(requirement, "evidence_key", None) if retain_dependency else None
                requirement = RequirementSummary(requirement.scope, requirement.output_type, id(requirement),
                                                 key() if key is not None else None)
            return replace(evidence, requirement=requirement,
                           behavior=self._compact_evidence(evidence.behavior))
        return evidence

    def _compact_history(self, record):
        evidence = record.evidence
        if any(not isinstance(item, (BehaviorReference, Witness)) for item in evidence):
            evidence = tuple(item for e in evidence if (item := self._compact_evidence(e)) is not None)
        if isinstance(record, Discovery):
            hypotheses = record.hypotheses
            if any(hypothesis.requirements for hypothesis in hypotheses):
                hypotheses = tuple(replace(hypothesis, requirements=()) if hypothesis.requirements else hypothesis
                                   for hypothesis in hypotheses)
            if evidence is record.evidence and hypotheses is record.hypotheses and record.priority_evidence is None:
                return record
            return replace(record, evidence=evidence, hypotheses=hypotheses, priority_evidence=None)
        return record if evidence is record.evidence else replace(record, evidence=evidence)

    def work_identity(self, item):
        # Pool growth reopens exhausted work without resetting an unfinished pass.
        investigation = item.investigation
        if investigation.purpose == "propose":
            return investigation.revision
        if investigation.evidence_method is not None:
            context = investigation.subject
            return self.task.fit, id(self.task.objective), context.path, self.evidence_dependency(context)
        if (isinstance(investigation.subject, Hypothesis)
                or investigation.purpose in ("prepare", "retrieve", "abstract")):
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
            self._consumers, self._batch_proposers = {}, {}
            for definition in language.definitions():
                if definition.propose_batch is not None:
                    self._batch_proposers.setdefault(definition.output, []).append(definition)
                if definition.on_evidence is not None:
                    inputs = tuple(dict.fromkeys(arg.type for arg in definition.inputs if arg.role == "operand"))
                    self._consumers.setdefault(definition.output, []).append((definition.name, inputs))
            self._consumer_revision = language.revision
        fitting_identity = (fit, id(self.task.objective),
                            self.task.input_type, self.task.target_type, self.task.output_type)
        site_identity = self.state.revision, language.revision, *fitting_identity
        if self._site_identity != site_identity:
            self._site_identity = site_identity
            self._site_offers.clear()
            self._site_evidence.clear()
            self._site_expectations.clear()
        versions = {}
        contextual = []
        for key, investigation in self.policies.investigations(self.state, self.task):
            yield key, investigation
            context = investigation.subject
            if investigation.purpose != "complete" or not isinstance(context, Context):
                continue
            if context not in self._site_offers:
                output = self.computation.child_at(self.state.program, context.path).type
                providers = self._applicable_batch_proposers(context, output) if self._batch_proposers else ()
                proposal = None
                if providers:
                    revision = context, *fitting_identity, tuple(id(item) for item in providers)
                    proposal = Investigation("propose", context, revision=revision)
                self._site_offers[context] = self._consumers.get(output, ()), providers, proposal
            consumers, _, proposal = self._site_offers[context]
            if proposal is not None:
                if context.path:
                    contextual.append(proposal)
                else:
                    yield ("propose", key), proposal
            for name, inputs in consumers:
                consumer_key = "evidence", key, name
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
        if contextual:
            key = "propose", "contextual"
            revision = tuple(site.revision for site in contextual)
            existing = self.agenda.entries.get(key)
            if existing is not None and existing.investigation.revision == revision:
                yield key, existing.investigation
            else:
                yield key, Investigation("propose", tuple(contextual), revision=revision)

    def _applicable_batch_proposers(self, context, output):
        providers = self._batch_proposers.get(output, ())
        if not any(item.can_propose_batch is not None for item in providers):
            return providers
        root = self.derive_requirement(Context(context.revision), self.task.fit.scope)
        node = self.state.program
        parents = []
        for index in context.path:
            parents.append((self.state.language.definition(node.definition), index))
            node = node.arguments[index]
        path = tuple(parents)
        return tuple(item for item in providers if item.can_propose_batch is None
                     or item.can_propose_batch(self.task.input_type, root, path) is not False)

    def _site_expectation(self, context: Context) -> float | None:
        """Report whether fitting evidence leaves the site open, satisfied, or unknown."""
        if context in self._site_expectations:
            return self._site_expectations[context]
        if context.path and self._site_expectation(Context(context.revision, context.path[:-1])) == 0.:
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

    def attach_investigation(self, discovery, investigation):
        """Reattach eligible work to the current program revision before emission."""
        subject = investigation.subject
        contextual = isinstance(subject, Hypothesis) or investigation.evidence_method is not None
        if not (contextual or investigation.purpose == "retrieve" or isinstance(subject, Context) and not subject.path):
            return discovery
        revision = self.state.revision

        def stale(record):
            site = record.context
            return site is not None and site.revision != revision and (contextual or not site.path)

        def attach(record):
            return replace(record, context=Context(revision, record.context.path)) if stale(record) else record

        edits = (change for change in discovery.modifications if isinstance(change, ProgramModification))
        if not any(map(stale, chain(discovery.hypotheses, edits))):
            return discovery
        return replace(discovery, hypotheses=tuple(map(attach, discovery.hypotheses)),
            modifications=tuple(attach(change) if isinstance(change, ProgramModification) else change
                                for change in discovery.modifications))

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
        if self._verification_epoch is None or sources != self._verification_epoch[1]:
            self._verification_ready.clear()
        epoch = self.state.revision, sources
        if epoch != self._verification_epoch:
            self._verification_epoch = epoch
            self._verification_seen.clear()
            self._verification_assessed.clear()
            self._verification_drained.clear()
        if self._verification_ready:
            expected = any(context.revision == self.state.revision and group.promising
                           for (context, _, _), group in self._verification_ready.items())
            yield "verify", Investigation("verify", Context(self.state.revision),
                                          revision=(epoch, self._verification_generation), expected=float(expected))

    def enqueue_verification(self, change, evidence, history, source):
        context = change.context
        if context.revision != self.state.revision or not self.budget.available():
            return
        identity = context.path, self.computation.structural_key(change.replacement)
        if identity in self._verification_seen:
            if self.telemetry is not None:
                self.telemetry.verification_duplicate()
            return
        self._verification_seen.add(identity)
        started = process_time() if self.telemetry is not None else None
        rank, requirement, scope, sampled_positions = None, None, None, None
        if self.applicable_priority(evidence, context):
            evidence, sampled_positions = self.sample_priority(evidence, context)
            requirement = evidence.requirement
            scope = evidence.behavior.scope
            rank = evidence.rank
            method = getattr(requirement, "priority_rank", None)
            if rank is None and callable(method):
                try:
                    rank = method(evidence.behavior)
                except (ValueError, FloatingPointError):
                    pass  # Insufficient fitting evidence leaves the proposal unranked.
        # Group by the live mathematical requirement. The queue stores its compact identity.
        key = context, scope, id(requirement)
        group = self._verification_ready.get(key)
        if group is None:
            group = self._verification_drained.pop(key, None)
            if group is None:
                group = VerificationGroup()
            self._verification_ready[key] = group
        if rank is not None and not group.incumbent_ranked:
            incumbent = self.computation.child_at(self.state.program, context.path)
            key, fit = self.computation.structural_key(incumbent), self.task.fit
            behavior = self._behaviors.get((key, scope, fit))
            if behavior is None and sampled_positions is not None:
                original = self._behaviors.get((key, fit.scope, fit))
                if original is not None:
                    kind = self.state.language.type_definition(incumbent.type)
                    behavior = Behavior(incumbent, scope, kind.select_rows(original.values, sampled_positions))
            prior = evidence.incumbent_rank
            if prior is None and behavior is not None and callable(method):
                try:
                    prior = method(behavior)
                except (ValueError, FloatingPointError):
                    pass
            group.incumbent = prior
            group.incumbent_ranked = True
        promising = rank is not None and group.incumbent is not None and rank < group.incumbent
        # Costs break fitting ties while all candidates remain available.
        if rank is not None:
            rank += (self.task.costs.description(change.replacement, self.computation),)
        cpu = 0. if started is None else process_time() - started
        queued = Discovery(evidence=history.evidence, modifications=(change,),
                           priority_evidence=self._compact_evidence(evidence, retain_dependency=True))
        candidate = VerificationCandidate(queued, rank, source, self.state.program, promising,
                                          self._discovery_origin)
        group.candidates.append(candidate)
        group.promising += promising
        self._verification_generation += 1
        if self.telemetry is not None:
            self.telemetry.verification_enqueued(rank is not None, False, cpu)

    def _priority_subset(self, context, structure, requirement):
        fit = self.task.fit
        choose = getattr(self.task.objective, "priority_scope", None)
        if (not callable(choose) or requirement.scope != fit.scope
                or self.cached_requirement(self.requirement_key(context, fit.scope)) is not requirement
                or not self.computation.row_local(self.state.program)
                or not self.computation.row_local(structure)):
            return None
        kind = self.state.language.type_definition(structure.type)
        size = self.state.language.type_definition(self.task.input_type).row_count(fit.inputs)
        scope = choose(fit.scope, size)
        if scope == fit.scope or kind.select_rows is None:
            return None
        key = fit, scope, self.task.target_type
        if self._priority_view is None or self._priority_view[0] != key:
            positions = self.computation.row_positions(fit.scope, scope, size)
            observations = self.computation.select_observations(fit, scope, self.task.target_type)
            self._priority_view = key, observations, positions
        return scope, self._priority_view[2]

    def sample_priority(self, evidence, context):
        """Select a fitting scope before any contextual ranking replay."""
        fit, behavior = self.task.fit, evidence.behavior
        if evidence.rank is not None or behavior.scope != fit.scope:
            view = self._priority_view
            if self.policies.pilot_candidates and view is not None and view[0] == (
                    fit, behavior.scope, self.task.target_type):
                return evidence, view[2]
            return evidence, None
        subset = self._priority_subset(context, behavior.structure, evidence.requirement)
        if subset is None:
            return evidence, None
        scope, positions = subset
        kind = self.state.language.type_definition(behavior.structure.type)
        requirement = self.derive_requirement(context, scope)
        sample = Behavior(behavior.structure, scope, kind.select_rows(behavior.values, positions))
        return RequirementEvidence(requirement, (context, fit), sample), positions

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
        if context.path or origin.path:
            return False
        current = self.cached_requirement(self.requirement_key(context, scope))
        requirement = evidence.requirement
        return (id(current) == requirement.identity if isinstance(requirement, RequirementSummary)
                else current is requirement)

    def verification_candidates(self):
        while self._verification_ready and self.budget.available():
            key = self.policies.verification_group(self._verification_ready, self.state.revision,
                                                   self.agenda.entries["verify"].services)
            group = self._verification_ready.pop(key)
            origin = key[0]
            context = Context(self.state.revision, origin.path)
            comparable = origin == context or self.applicable_priority(
                group.candidates[0].discovery.priority_evidence, context)
            index = self.policies.select_verification(group.candidates, group.turn, comparable=comparable)
            candidate = group.candidates.pop(index)
            group.promising -= candidate.promising
            group.turn += 1
            if group.candidates:
                self._verification_ready[key] = group
            elif origin == context:
                self._verification_drained[key] = group
            discovery = candidate.discovery
            change = discovery.modifications[0]
            if origin != context:
                if context.path:
                    try:
                        before = self.computation.child_at(candidate.incumbent, context.path)
                        current = self.computation.child_at(self.state.program, context.path)
                    except ValueError:
                        valid = False
                    else:
                        valid = (self.computation.structural_equal(before, current)
                                 or self.applicable_priority(discovery.priority_evidence, context))
                    if not valid:
                        if self.telemetry is not None:
                            self.telemetry.verification_invalidated()
                        continue
                discovery = replace(discovery, modifications=(replace(change, context=context),))
                if self.telemetry is not None:
                    self.telemetry.verification_rebased()
            identity = context.path, self.computation.structural_key(change.replacement)
            if identity in self._verification_assessed:
                continue
            self._verification_assessed.add(identity)
            self._verification_source = candidate.source
            self._discovery_origin = candidate.origin
            yield discovery

    def step(self, item: Opportunity) -> None:
        """Investigate, verify applicable changes, and record one service."""
        assessments = []
        started_cpu = process_time()
        expenditure = 0
        self._service_remaining = self.policies.service_width
        self._acquisition_remaining = self.policies.service_width
        retrieved = None
        verifying = item.investigation.purpose == "verify"
        if verifying:
            revision = item.investigation.revision
            work = self.verification_candidates()
        else:
            identity = self.work_identity(item)
            stream = self._streams.get(item.key)
            if stream is None or stream[0] != identity:
                stream = self._streams[item.key] = (identity, item.investigation.revision,
                    self.resolve_results(self.investigate(item.investigation)))
            _, revision, work = stream
        status = "pending"
        for index in range(1 if verifying else self.policies.service_width):
            if not self.budget.available():
                break
            discovery = next(work, None)
            root = None
            if verifying and discovery is not None:
                discovery, root = self.stage_verification(discovery)
            if discovery is None:
                status = "exhausted"
                if not verifying:
                    del self._streams[item.key]
                break
            if not verifying:
                discovery = self.attach_investigation(discovery, item.investigation)
                self._discovery_origin = DiscoveryOrigin(
                    self._task_identity, item.investigation.purpose, (self.budget.services, index))
            expenditure += discovery.work
            self._service_remaining -= 1
            change = discovery.modifications[0] if discovery.modifications else None
            edit = change if not verifying and isinstance(change, ProgramModification) else None
            concrete = discovery.concrete_source
            if concrete is not None:
                retrieved = concrete
                discovery = replace(discovery, concrete_source=None)
            history = self._compact_history(discovery)
            self.state.evidence.append(history)
            terms = dict.fromkeys(evidence.structure for evidence in discovery.evidence if isinstance(evidence, Behavior))
            if concrete is not None and terms:
                self.state.activated_concrete.add(concrete)
            for hypothesis in discovery.hypotheses:
                if isinstance(hypothesis.structure, Application):
                    self.state.language.usage.setdefault(hypothesis.structure.definition, KnowledgeUse()).activations += 1
                if not self.computation.unresolved(hypothesis.structure):
                    terms[hypothesis.structure] = None
            if edit is not None:
                terms[edit.replacement] = None
            for term in terms:
                self.state.frontier.remember(term)
            if edit is not None:
                self.enqueue_verification(edit, discovery.priority_evidence, history, item)
                verified = ()
            else:
                verified = tuple(self.verify(discovery, root=root))
            self.state.evidence.extend(map(self._compact_history, verified))
            assessments.extend(verified)
            for assessment in verified:
                if isinstance(assessment.modification, ProgramModification) and self._improves(assessment):
                    self.remember_witnesses((assessment.modification.replacement,), self._discovery_origin)
            if not self.policies.continue_investigation(
                    item.investigation, self.state, self.task, tuple(assessments)):
                break
        gain, committed = self.develop(tuple(assessments))
        # A program edit can commit only in a verification service, which assesses one edit.
        source = self._verification_source if verifying and committed is not None else None
        if gain is not None:
            sources = tuple(self.computation.structural_key(term)
                            for _, term in self.computation.occurrences(self.state.program))
            self.state.contributions.append(((source or item).key, self.state.revision, gain, sources))
        cpu_seconds = process_time() - started_cpu
        expenditure = max(1, expenditure)
        if item.investigation.purpose == "abstract" and status == "exhausted" and self.budget.available():
            self.state.language.abstraction_coverage[self.task.input_type] = revision
        if item.investigation.purpose == "retrieve":
            subject = item.investigation.subject
            if isinstance(subject, str):
                use = self.state.language.usage.setdefault(subject, KnowledgeUse())
                use.last_trial = self.state.language.task_index
                self.state.retrieval_work[subject] = self.state.retrieval_work.get(subject, 0) + expenditure
            elif retrieved is not None:
                use = self.state.inherited_concrete[retrieved].use
                use.activations += 1
            else:
                use = None
            if use is not None:
                use.expenditure += expenditure
                use.retrieval_cpu_seconds += cpu_seconds
        self.agenda.finish(item, revision=revision, gain=gain, status=status, gain_source=source,
                           expenditure=expenditure, cpu_seconds=cpu_seconds)
        self.budget.services += 1
        if self.telemetry is not None:
            self.telemetry.service(item, status, expenditure, cpu_seconds, self.state)
        self._acquisition_remaining = None
        self._service_remaining = None

    def initialize(self) -> LearningState:
        """Assemble the language and assess the declared incumbent within the budget."""
        task = self.task
        language = Language.assemble(task.language, inherited=task.inherited_language)
        self.computation = Computation(language, task.input_type)
        self._behaviors.bind(self.computation)
        if task.initial_program is None:
            raise ValueError("Declare an initial program for this construction pass")
        if self.computation.validate(task.initial_program) != task.output_type:
            raise ValueError("Initial program has the wrong output type")
        self._behaviors.protect(task.initial_program, task.fit, task.verification)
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
        language.set_retained(self.policies.retained_definitions(state, new_task=True))
        state.frontier.remember(Input(task.input_type))
        site_types = set()
        for _, term in self.computation.occurrences(state.program):
            state.frontier.remember(term)
            site_types.add(term.type)
        compatible = [(key, item) for key, item in reversed(language.concrete.items())
                      if key[0] == task.input_type and key[1] not in state.frontier.terms]
        compatible.sort(key=lambda entry: (entry[1].witness.structure.type == task.output_type,
                                           entry[1].witness.structure.type in site_types,
                                           self.policies.knowledge_priority(entry[1].use)), reverse=True)
        for key, item in compatible[:self.policies.concrete_activations]:
            if not self.budget.available():
                break
            state.inherited_concrete[key] = item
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
            observations = self._fitting_view(scope)
            root = self.task.objective.requirement(observations, self.task.output_type)
            requirement = root
            if context.path:
                cache = self._behaviors.source(self.task.fit)
                requirement = self.computation.derive_requirement(
                    self.state.program, context.path, root, observations, cache=cache)
            self._requirements[key] = context.path, requirement
            summary = RequirementSummary(requirement.scope, requirement.output_type, id(requirement))
            self.state.evidence.append(Discovery(evidence=(RequirementEvidence(summary, key[0]),)))
        return self._requirements[key][1]

    def cached_requirement(self, key):
        entry = self._requirements.get(key)
        return None if entry is None else entry[1]

    def _fitting_view(self, scope: ObservationScope) -> Observations:
        source = self.task.fit, scope, self.task.target_type
        view = self._priority_view
        return view[1] if view is not None and view[0] == source else self.computation.select_observations(*source)

    def requirement_key(self, context, scope):
        if self._requirement_objective is not self.task.objective:
            self._requirements.clear()
            self._requirement_objective = self.task.objective
        return self.computation.context_key(self.state.program, context.path), scope, self.task.fit

    def request(self, requirement, hypothesis=None, *, bank=False, reads_evidence=True):
        if not self.budget.available():
            return None
        if hypothesis is not None and hypothesis.structure.type != requirement.output_type:
            raise ValueError("Completion requires a compatible requirement")
        specialization = requirement.specialization if isinstance(requirement, ContextualRequirement) else None
        if specialization is not None and specialization.requirement.scope != requirement.scope:
            requirement = specialization.requirement
        investigation = Investigation("complete", hypothesis or requirement)
        fit = self.task.fit
        observations = self._fitting_view(requirement.scope)
        def available():
            return self.task.fit is fit and self.budget.available()

        def load_evidence():
            return (self.applicable_evidence(investigation, requirement.scope, requirement=requirement, acquire=False)
                    if self.task.fit is fit else ())

        if bank or reads_evidence:
            self.applicable_evidence(investigation, requirement.scope, publish_only=True)
        evidence = LazyEvidence(load_evidence) if reads_evidence and not bank else ()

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
                                 bank_operands=operands if bank else None,
                                 fitting_evaluator=lambda term: self.computation.evaluate(
                                     term, observations, cache=self._behaviors.source(fit)))

    def index(self, scope, key, factory, *, source=None):
        """Own disposable search evidence; its representation belongs to the capability."""
        source = self.task.fit if source is None else source
        if scope.partition != source.scope.partition:
            raise ValueError("Matching indexes receive fitting observations only")
        identity = scope, source, key
        if identity not in self._indexes:
            self._indexes[identity] = factory()
        return self._indexes[identity]

    def fitting_requests(self, requirement, hypothesis, reconstruct, reads_evidence=True):
        """Refine fitting on declared ordered prefixes, never verification rows."""
        width = self.policies.observation_rows
        context = hypothesis.context
        observations = self._fitting_view(requirement.scope)
        size = self.state.language.type_definition(self.task.input_type).row_count(observations.inputs)
        rows = requirement.scope.rows or tuple(range(size))
        if width is not None and context is not None:
            while width < size and self.budget.available():
                scope = ObservationScope(requirement.scope.partition, rows[:width])
                current = Context(self.state.revision, context.path)
                if reconstruct:
                    local = self.task.objective.discrepancy(self.observe_region(current, scope))
                else:
                    local = self.derive_requirement(current, scope)
                if local is not None:
                    request = self.request(local, replace(hypothesis, context=current), reads_evidence=reads_evidence)
                    if request is not None:
                        yield request
                width *= 2
        if self.budget.available():
            request = self.request(requirement, hypothesis, reads_evidence=reads_evidence)
            if request is not None:
                yield request

    def observe_region(self, context, scope):
        region = self.computation.child_at(self.state.program, context.path)
        return self.observe(region, scope)

    @staticmethod
    def bound_hypothesis(hypothesis, slot, bound):
        demands = tuple((index, req) for index, req in hypothesis.requirements if index != slot.index)
        return replace(hypothesis, structure=bound, requirements=demands)

    def complete(self, hypothesis: Hypothesis, requirement: Requirement | None = None,
                 *, reconstruct=False) -> Iterable[Discovery]:
        """Complete compatible demands; retain other typed intermediates independently."""
        if not self.budget.available():
            return
        structure = hypothesis.structure
        if requirement is None or structure.type != requirement.output_type:
            requirement = None
            if hypothesis.context is not None:
                hypothesis = replace(hypothesis, context=None)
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
                if requirement is not None and definition.schema is not None:
                    expansion = self.computation.instantiate(structure)
                    formals = {slot.index for slot in slots}
                    for discovery in self.complete(Hypothesis(expansion), requirement, reconstruct=reconstruct):
                        returned = False
                        for result in discovery.hypotheses:
                            if self.computation.unresolved(result.structure):
                                continue
                            bindings = self.computation.recover_bindings(expansion, result.structure)
                            instance = self.computation.bind(structure, {i: value for i, value in bindings.items() if i in formals})
                            if not self.computation.structural_equal(self.computation.instantiate(instance), result.structure):
                                continue  # A fitted relation must reconstruct the primitive result.
                            returned = produced = True
                            yield from self.complete(Hypothesis(instance, hypothesis.context), requirement,
                                                     reconstruct=reconstruct)
                        if not returned:
                            yield Discovery()
                if requirement is not None and definition.complete is not None:
                    for request in self.fitting_requests(requirement, hypothesis, reconstruct,
                                                         definition.reads_evidence):
                        for result in self.resolve_results(definition.complete(request), requirement,
                                definition=definition.name, reconstruct=reconstruct, parent=hypothesis):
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
                        candidate = self.bound_hypothesis(hypothesis, slot, bound)
                        for result in self.resolve_results((Discovery(hypotheses=(candidate,)),), requirement,
                                                     reconstruct=reconstruct, parent=hypothesis):
                            produced = True
                            yield result
                    break
            if not produced and self.budget.available():
                self.defer(hypothesis, requirement, reconstruct)
                yield Discovery(hypotheses=(hypothesis,))
            return
        predictive = requirement
        if self.policies.pilot_candidates and not reconstruct and hypothesis.context is not None:
            context = hypothesis.context
            if not context.path:
                context = Context(self.state.revision)
            if context.revision == self.state.revision:
                subset = self._priority_subset(context, structure, requirement)
                if subset is not None:
                    predictive = self.derive_requirement(context, subset[0])
        scope = self.task.fit.scope if predictive is None else predictive.scope
        try:
            behavior = self.observe(structure, scope)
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
        if reconstruct and hypothesis.context is not None:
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
                priority = (RequirementEvidence(predictive, dependency, behavior)
                            if comparison is None else replace(comparison, context_key=dependency))
        if self.budget.available():
            yield Discovery(evidence=evidence, hypotheses=(hypothesis,), modifications=modifications,
                            priority_evidence=priority)

    def resolve_results(self, results, requirement=_RESOLVED, *, definition=None, reconstruct=False,
                        parent=None, prepared_size=None, refit=None):
        """Interpret capability results and emit at most one edit per service event.

        Investigation output has already been resolved. It keeps its evidence on
        the first edit, while a capability's evidence arrives before its seeds.
        """
        resolving = requirement is not _RESOLVED
        iterator = iter(results)
        while not resolving or definition is None or self.budget.available():
            if definition is not None:
                started = process_time()
            discovery = next(iterator, None)
            if definition is not None:
                use = self.state.language.usage.setdefault(definition, KnowledgeUse())
                use.cpu_seconds += process_time() - started
            if discovery is None:
                return
            if isinstance(discovery, Hypothesis):
                yield from self.complete(discovery, requirement, reconstruct=reconstruct)
                continue
            changes = discovery.modifications
            if not resolving and len(changes) <= 1:
                yield discovery
            elif prepared_size is not None and discovery.evidence and not changes and not discovery.hypotheses and all(
                    isinstance(item, Behavior) for item in discovery.evidence):
                yield self.publish_prepared(discovery, requirement.scope, prepared_size)
            else:
                target = requirement
                if refit is not None and any(self.computation.unresolved(h.structure) for h in discovery.hypotheses):
                    target = self.derive_requirement(*refit)
                extra = discovery.work - 1 if resolving else max(0, discovery.work - len(changes))
                subjects = chain(discovery.evidence, changes, discovery.hypotheses) if resolving else changes
                emitted = False
                for index, subject in enumerate(subjects):
                    if not self.budget.available():
                        if not resolving:
                            return
                        break
                    if resolving and isinstance(subject, ProgramModification):
                        subject = Hypothesis(subject.replacement, subject.context)
                    if isinstance(subject, Hypothesis):
                        if (parent is not None and index >= len(discovery.evidence) + len(changes)
                                and len(self.computation.unresolved(subject.structure))
                                >= len(self.computation.unresolved(parent.structure))):
                            self.defer(subject, target, reconstruct)
                            events = (Discovery(hypotheses=(subject,)),)
                        else:
                            events = self.complete(subject, target, reconstruct=reconstruct)
                    elif isinstance(subject, (ProgramModification, LanguageModification)):
                        priority = discovery.priority_evidence if not resolving else None
                        if (priority is not None and (priority.behavior is None
                                or not isinstance(subject, ProgramModification)
                                or not self.computation.structural_equal(priority.behavior.structure, subject.replacement))):
                            priority = None
                        first_edit = not resolving and not emitted
                        events = (Discovery(evidence=discovery.evidence if first_edit else (),
                            hypotheses=discovery.hypotheses if first_edit else (), modifications=(subject,),
                            priority_evidence=priority, concrete_source=discovery.concrete_source if not resolving else None,
                            status=discovery.status if not resolving else "pending"),)
                    else:
                        events = (Discovery(evidence=(subject,)),)
                    for event in events:
                        yield replace(event, work=event.work + extra) if extra else event
                        extra, emitted = 0, True
                if resolving and not emitted:
                    hypotheses = []
                    for hypothesis in discovery.hypotheses:
                        try:
                            self.computation.validate(hypothesis.structure, allow_slots=True)
                        except ValueError:
                            continue
                        hypotheses.append(hypothesis)
                    yield Discovery(hypotheses=tuple(hypotheses), work=discovery.work)
            if discovery.status == "exhausted":
                return

    def publish_prepared(self, discovery, scope, size):
        published = []
        fit = self.task.fit
        for item in discovery.evidence:
            if item.scope != scope:
                raise ValueError("Prepared behavior must align with the fitting scope")
            kind = self.state.language.type_definition(self.computation.validate(item.structure))
            if kind.row_count(item.values) != size:
                raise ValueError("Prepared behavior must align with the fitting rows")
            key = self.computation.structural_key(item.structure), scope, fit
            if key not in self._behaviors:
                self._behaviors[key] = item
            published.append(self._behaviors[key])
        return replace(discovery, evidence=tuple(published), status="pending")

    def defer(self, hypothesis, requirement, reconstruct=False):
        """Remember a dependency once; only compatible pool growth reopens it."""
        slots = self.computation.unresolved(hypothesis.structure)
        if not slots:
            return
        self.computation.validate(hypothesis.structure, allow_slots=True)
        scope = self.task.fit.scope if requirement is None else requirement.scope
        for index, demand in hypothesis.requirements:
            slot = next((slot for slot in slots if slot.index == index), None)
            if (slot is None or slot.type != demand.output_type
                    or scope.partition != self.task.fit.scope.partition):
                raise ValueError("Operand demand must match an unresolved slot and fitting scope")
            size = self.state.language.type_definition(self.task.input_type).row_count(self.task.fit.inputs)
            parent_rows = self.computation.row_positions(self.task.fit.scope, scope, size)
            self.computation.row_positions(scope, demand.scope, len(parent_rows))
        context = hypothesis.context
        surroundings = (None if context is None else (
            self.computation.context_key(self.state.program, context.path),
            self.computation.structural_key(self.computation.child_at(self.state.program, context.path))
            if reconstruct else None))
        fit, objective = self.task.fit, self.task.objective
        key = (self.computation.structural_key(hypothesis.structure), surroundings, fit, id(objective),
               _dependency_key(requirement), reconstruct,
               tuple((i, _dependency_key(demand)) for i, demand in sorted(
                   hypothesis.requirements, key=lambda entry: entry[0])))
        self.state.pending.setdefault(key, PendingCompletion(
            hypothesis, requirement, reconstruct, surroundings, fit, objective))

    def pooled_seeds(self, kind, *, context=None, pending=None):
        """Visit an occurrence's replacement snapshot or a pending operand's unread tail."""
        terms = self.state.frontier.buckets.get(kind, ())
        cursor = 0 if pending is None else pending.cursor
        if pending is None:
            terms = tuple(terms)
        while cursor < len(terms) and self.budget.available():
            term = terms[cursor]
            cursor += 1
            if pending is not None:
                pending.cursor = cursor
            if context is not None and self.computation.structural_equal(
                    term, self.computation.child_at(self.state.program, context.path)):
                continue
            yield Hypothesis(term, context)

    def recipe_seeds(self, definition, *, recipes=None, target=None):
        while self.budget.available():
            term = self.state.frontier.next(self.budget.available, definitions=(definition,), recipes=recipes)
            if term is None:
                return
            context = Context(self.state.revision) if term.type == target else None
            yield Hypothesis(term, context)

    def resume_pending(self, pending):
        """Use closed seeds as bindings for a deferred hypothesis."""
        hypothesis = pending.hypothesis
        if hypothesis.context is not None:
            hypothesis = replace(hypothesis, context=Context(self.state.revision, hypothesis.context.path))
        slot = next((slot for slot in self.computation.unresolved(hypothesis.structure)
                     if slot.role == "operand"), None)
        if slot is None:
            return
        demand = dict(hypothesis.requirements).get(slot.index)

        def ingredients():
            for seed in self.pooled_seeds(slot.type, pending=pending):
                yield (seed,)
            if demand is None:
                return
            definitions = tuple(self.state.language.definitions(slot.type))
            for definition in definitions:
                if definition.propose is not None:
                    for result in self.directed_results(definition, definition.propose, demand, Hypothesis(slot)):
                        yield result.hypotheses
            # Probe only parameterized families over closed operands, with this demand's cursors.
            for definition in definitions:
                if ((definition.complete is not None or definition.schema is not None)
                        and any(arg.role == "parameter" for arg in definition.inputs)):
                    seeds = self.recipe_seeds(definition, recipes=pending.template_recipes)
                    for result in self.resolve_results(seeds, demand):
                        yield result.hypotheses

        for seeds in ingredients():
            if not self.budget.available():
                return
            progressed = False
            for ingredient in seeds:
                term = ingredient.structure
                if term.type != slot.type or self.computation.unresolved(term):
                    continue
                key = self.computation.structural_key(term)
                if key in pending.attempted:
                    continue
                pending.attempted.add(key)
                progressed = True
                try:
                    bound = self.computation.bind(hypothesis.structure, {slot.index: term})
                except InadmissibleArguments:
                    yield Discovery()
                else:
                    yield from self.complete(self.bound_hypothesis(hypothesis, slot, bound),
                                             pending.requirement, reconstruct=pending.reconstruct)
            if not progressed:
                yield Discovery()  # Empty/cyclic proposals still spend their service allowance.

    def observe(self, structure: Term, scope: ObservationScope) -> Behavior:
        observations = next((part for part in (self.task.fit, self.task.verification)
                             if part.scope.partition == scope.partition), None)
        if observations is None:
            raise ValueError("Unknown observation scope")
        key = self.computation.structural_key(structure), scope, observations
        cache = self._behaviors.source(observations)
        if key in self._behaviors:
            if self.telemetry is not None:
                resident = key[0] in cache.setdefault(scope)
                size = len(scope.rows) if scope.rows is not None else self.computation._observation_size(observations)
                self.telemetry.observed(scope, reused=size if resident else 0,
                                        acquired=0 if resident else size, cache_hit=resident)
            return self._behaviors[key]

        prior = self._behaviors.by_term.get((key[0], observations)) or ()
        behavior = None
        if prior:
            kind = self.computation.language.type_definition(structure.type)
            size = self.computation.language.type_definition(self.task.input_type).row_count(observations.inputs)
            base_rows = observations.scope.rows or tuple(range(size))
            wanted = scope.rows if scope.rows is not None else base_rows
            # A cached trajectory still needs scope validation.
            self.computation.row_positions(observations.scope, scope, size)
            remaining = set(wanted)
            if (kind.concatenate is not None and kind.select_rows is not None
                    and self.computation.row_local(structure)):
                parts, gathered = [], []
                for cached_scope, cached in prior.items():
                    if key[0] not in cache.setdefault(cached_scope):
                        continue
                    rows = cached_scope.rows if cached_scope.rows is not None else base_rows
                    selected = [(i, row) for i, row in enumerate(rows) if row in remaining]
                    if selected:
                        parts.append(kind.select_rows(cached.values, [i for i, _ in selected]))
                        selected_rows = [row for _, row in selected]
                        gathered.extend(selected_rows)
                        remaining.difference_update(selected_rows)
                    if not remaining:
                        break
                if parts:
                    if remaining:
                        missing = tuple(row for row in wanted if row in remaining)
                        sub = ObservationScope(scope.partition, missing)
                        parts.append(self.computation.evaluate(structure, observations, sub, cache=cache).values)
                        gathered.extend(missing)
                    positions = {row: i for i, row in enumerate(gathered)}
                    values = kind.select_rows(kind.concatenate(parts), [positions[row] for row in wanted])
                    behavior = Behavior(structure, scope, values)
        if behavior is None:
            behavior = self.computation.evaluate(structure, observations, scope, cache=cache)
        self._behaviors[key] = behavior
        if self.telemetry is not None:
            if prior:
                self.telemetry.observed(scope, acquired=len(remaining), reused=len(wanted) - len(remaining))
            else:
                kind = self.computation.language.type_definition(structure.type)
                self.telemetry.observed(scope, acquired=kind.row_count(behavior.values))
        return self._behaviors[key]

    def directed_results(self, definition, method, requirement, subject=None, *, reconstruct=False,
                         live=False, batch_scope=None):
        """Resolve nominations from a fitting snapshot, live bank, or fresh batch requests."""
        def request():
            if isinstance(subject, Context):
                incumbent = self.computation.child_at(self.state.program, subject.path)
                return self.request(requirement, Hypothesis(incumbent, subject), bank=live,
                                    reads_evidence=live or definition.reads_evidence)
            return self.request(requirement, subject)

        def batches():
            while (current := request()) is not None:
                result = method(current)
                if result is None:
                    return
                yield result

        if batch_scope is None:
            current = request()
            if current is None or not self.budget.available():
                return
            results = method(current)
        else:
            results = batches()
        refit = (subject, batch_scope) if batch_scope is not None and batch_scope != requirement.scope else None
        yield from self.resolve_results(results, requirement, definition=definition.name, reconstruct=reconstruct,
                                        prepared_size=current.size if subject is None else None, refit=refit)

    def investigate(self, investigation: Investigation) -> Iterable[Discovery]:
        """Dispatch declared methods through the same completion and verification lifecycle."""
        if not self.budget.available():
            return
        if investigation.purpose in ("prepare", "retrieve"):
            context = Context(self.state.revision)
            requirement = self.derive_requirement(context, self.task.fit.scope)
            if investigation.purpose == "retrieve" and isinstance(investigation.subject, tuple):
                for key, item in self.state.inherited_concrete.items():
                    if not self.budget.available():
                        return
                    term = item.witness.structure
                    if key[1] in self.state.frontier.terms:
                        continue
                    target = context if term.type == requirement.output_type else None
                    if target is not None:
                        fit = self.task.fit
                        try:
                            behavior = self.computation.evaluate(term, fit)
                            incumbent = self.observe(self.state.program, fit.scope)
                            relevant = self.policies.relevant_concrete(requirement, behavior, incumbent)
                        except (ValueError, FloatingPointError):
                            relevant = False
                        if not self.budget.available():
                            return
                        if not relevant:
                            yield Discovery(concrete_source=key)
                            continue
                        self._behaviors[key[1], fit.scope, fit] = behavior
                    for discovery in self.complete(Hypothesis(term, target), requirement):
                        yield replace(discovery, concrete_source=key)
                return
            definition = self.state.language.definition(investigation.subject)
            if investigation.purpose == "prepare":
                yield from self.directed_results(definition, definition.prepare, requirement)
            else:
                if definition.name not in self._replayed_witnesses:
                    self._replayed_witnesses.add(definition.name)
                    yield from self.replay_witness(definition, requirement)
                seeds = self.recipe_seeds(definition, target=requirement.output_type)
                yield from self.resolve_results(seeds, requirement)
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
        if investigation.purpose == "propose" and isinstance(investigation.subject, tuple):
            sites = investigation.subject
            pending = deque((index, iter(self.investigate(site))) for index, site in enumerate(sites))
            pending.rotate(-(self._contextual_proposal_turn % len(sites)))
            while pending and self.budget.available():
                index, work = pending.popleft()
                self._contextual_proposal_turn = index + 1
                discovery = next(work, None)
                if discovery is not None:
                    pending.append((index, work))
                    yield discovery
                elif pending:
                    yield Discovery()
            return
        context = investigation.subject
        if not isinstance(context, Context):
            raise NotImplementedError("This stage investigates typed program occurrences")
        scope = self.policies.observation_scope(investigation, self.state, (self.task.fit.scope,))
        if investigation.purpose == "reconstruct":
            try:
                behavior = self.observe_region(context, scope)
            except (ValueError, FloatingPointError):
                return  # No region behavior on this scope; a routed discrepancy must be declared.
            requirement = self.task.objective.discrepancy(behavior)
            if requirement is None or not callable(getattr(requirement, "rank", None)):
                return  # Reconstruction needs a declared local discrepancy ordering.
        elif investigation.purpose != "propose":
            requirement = self.derive_requirement(context, scope)
        if investigation.evidence_method is not None:
            definition = self.state.language.definition(investigation.evidence_method)
            yield from self.directed_results(definition, definition.on_evidence, requirement, context, live=True)
            return
        if investigation.purpose == "explore":
            pending = deque([None])  # None is the next typed construction; other entries are live completions.
            constructing = True
            while pending and self.budget.available():
                work = pending.popleft()
                if work is None:
                    target = Context(self.state.revision) if not context.path else context
                    term = self.state.frontier.next(self.budget.available)
                    if term is None:
                        constructing = False
                        continue
                    pending.append(None)
                    hypothesis = Hypothesis(term, target if term.type == requirement.output_type else None)
                    work = iter(self.complete(hypothesis, requirement))
                discovery = next(work, None)
                if discovery is not None:
                    pending.append(work)
                    if not constructing:
                        pending.append(None)
                        constructing = True
                    yield discovery
        elif investigation.purpose in ("propose", "complete", "reconstruct"):
            reconstruct = investigation.purpose == "reconstruct"

            def completed_batches(definition):
                selected = scope
                choose = getattr(self.task.objective, "priority_scope", None)
                if (definition.proposal_uses_pilot and callable(choose)
                        and self.computation.row_local(self.state.program)):
                    fit = self.task.fit
                    kind = self.state.language.type_definition(self.task.input_type)
                    pilot = choose(fit.scope, kind.row_count(fit.inputs))
                    selected = self.policies.observation_scope(investigation, self.state, (pilot, scope))
                local = self.derive_requirement(context, selected)
                yield from self.directed_results(definition, definition.propose_batch, local, context, batch_scope=scope)

            if investigation.purpose == "propose":
                _, providers, _ = self._site_offers[context]
                pending = deque(completed_batches(definition) for definition in providers)
            else:
                seeds = self.pooled_seeds(requirement.output_type, context=context)
                replacements = self.resolve_results(seeds, requirement, reconstruct=reconstruct)
                pending = deque(self.directed_results(definition, method, requirement, context, reconstruct=reconstruct)
                                for definition in self.state.language.definitions(requirement.output_type)
                                for method in (definition.propose, definition.join)
                                if method is not None and (reconstruct or definition.on_evidence is None))
                if reconstruct:
                    pending.appendleft(replacements)
            while pending and self.budget.available():
                method = pending.popleft()
                discovery = next(method, None)
                if discovery is not None:
                    pending.append(method)
                    yield discovery
            if investigation.purpose == "complete":
                yield from replacements
        else:
            raise NotImplementedError(investigation.purpose)

    def replay_witness(self, definition, requirement):
        """Try one validated binding through ordinary completion and verification."""
        computation = self.computation
        key = self.task.input_type, computation.definition_key(definition)
        support = self.state.language.support.get(key, ())
        if not support or not self.budget.available():
            return
        by_term = {computation.structural_key(w.structure): w for w in support}
        for path, node in computation.occurrences(self.state.program):
            witness = by_term.get(computation.structural_key(node))
            if witness is not None:
                context = Context(self.state.revision, path)
                local = self.derive_requirement(context, requirement.scope)
                break
        else:
            witness = support[0]
            context, local = None, None
        instance = computation.witness_instance(definition, witness)
        if self.telemetry is not None:
            self.telemetry.witness_instance_proposed()
        yield from self.complete(Hypothesis(instance, context), local)

    def abstract(self, witnesses: tuple[Witness, ...]) -> Iterable[LanguageModification]:
        """Generalize related witnesses and extend verified support for each schema."""
        language, computation = self.state.language, self.computation
        existing = {computation.definition_key(item): item for item in language.acquired}
        names = {item.name for item in (*language.primitives, *language.acquired)}
        groups, shapes = {}, {}
        for witness in witnesses:
            term = witness.structure
            if isinstance(term, Application):
                root = term.type, term.definition
                shape = tuple(arg.definition if isinstance(arg, Application) else arg.type for arg in term.arguments)
                arguments = tuple(computation.structural_key(arg) for arg in term.arguments)
                repeated = tuple(arguments.index(key) for key in arguments)
                groups.setdefault(root, []).append(witness)
                shapes.setdefault((root, "shape", shape), []).append(witness)
                if len(set(repeated)) < len(repeated):
                    shapes.setdefault((root, "shared", repeated), []).append(witness)

        def families():
            seen = set()
            for family in chain(groups.values(), shapes.values()):
                size = len(family)
                if size < 2:
                    continue
                for group in chain((tuple(family),),
                                   (tuple(family[i:i + 3]) for i in range(size - 2)),
                                   (tuple(family[i:i + 2]) for i in range(size - 1))):
                    if group not in seen:
                        seen.add(group)
                        yield group

        serial = len(names)
        offered = set()
        for group in families():
            if not self.budget.available():
                return
            schema, bindings = computation.generalize(tuple(witness.structure for witness in group))
            if not isinstance(schema, Application):
                continue
            support = tuple(replace(bound, origin=source.origin)
                            for bound, source in zip(bindings, group, strict=True))
            while f"acquired:{serial}" in names:
                serial += 1
            name = f"acquired:{serial}"
            serial += 1
            slots = sorted(computation.unresolved(schema), key=lambda slot: slot.index)
            definition = Definition(name, tuple(Argument(slot.type, slot.role) for slot in slots),
                                    schema.type, schema=schema)
            method = language.definition(schema.definition).generalize
            related = () if method is None else method(definition, support, computation)
            origins = {computation.structural_key(w.structure): w.origin for w in support}
            for modification in chain((LanguageModification(definition, support),), related):
                if not self.budget.available():
                    return
                item = modification.definition
                identity = computation.definition_key(item)
                key = self.task.input_type, identity
                previous = language.support.get(key, ())
                combined = self.merge_support(previous, tuple(
                    replace(w, origin=origins.get(computation.structural_key(w.structure)))
                    for w in modification.witnesses))
                evidence = key, tuple(computation.structural_key(w.structure) for w in combined)
                if (evidence in offered or evidence[1] ==
                        tuple(computation.structural_key(w.structure) for w in previous)):
                    continue
                offered.add(evidence)
                yield LanguageModification(existing.get(identity, item), combined)

    def merge_support(self, previous, additional):
        """Prefer independent witnesses within the bounded support for a hypothesis."""
        keyed = {}
        for witness in chain(previous, additional):
            keyed.setdefault(self.computation.structural_key(witness.structure), witness)
        unique, repeats, origins = [], [], set()
        for witness in keyed.values():
            if witness.origin is not None and witness.origin in origins:
                repeats.append(witness)
            else:
                unique.append(witness)
                origins.add(witness.origin)
        return tuple(chain(unique, repeats))[:self.policies.witnesses_per_definition]

    def verify_abstraction(self, modification):
        """Reconstruct each witness before separately measuring description utility."""
        try:
            utility = 0.
            seen = {}
            language = self.state.language
            if modification.definition in language.acquired:
                computation = self.computation
            else:
                preview = Language(language.primitives, language.types, language.acquired.copy())
                preview.retain(modification.definition)
                computation = Computation(preview, self.task.input_type)
            for witness in modification.witnesses:
                if not self.budget.available():
                    return None
                instance = computation.witness_instance(modification.definition, witness)
                if not computation.structural_equal(computation.instantiate(instance), witness.structure):
                    raise ValueError("Abstraction does not reconstruct its witness")
                key = computation.structural_key(witness.structure)
                if key not in seen:
                    utility += (self.task.costs.description(witness.structure, computation)
                                - self.task.costs.description(instance, computation))
                    seen[key] = witness
            if not self.budget.available():
                return None
            charge = getattr(self.task.costs, "definition_description", None)
            utility -= (charge(modification.definition, computation) if charge is not None else
                        self.task.costs.description(modification.definition.schema, computation))
            if not seen:
                raise ValueError("Abstraction requires at least one witness")
        except (ValueError, KeyError):
            if self.telemetry is not None:
                self.telemetry.abstraction_invalid()
            return None
        if not self.budget.available():
            return None
        witnesses = tuple(seen.values())
        return Assessment(modification=replace(modification, witnesses=witnesses),
                          evidence=witnesses, valid=True, utility=utility)

    def stage_verification(self, discovery):
        """Acquire comparative blocks for a current, queued edit."""
        if not self.budget.available():
            return None, None
        width = self.policies.observation_rows
        factory = getattr(self.task.objective, "comparison", None)
        kind = self.state.language.type_definition(self.task.output_type)
        if width is None or factory is None or kind.concatenate is None or not self.state.feasible:
            return discovery, None

        modification, = discovery.modifications
        root = self.computation.substitute(self.state.program, modification.context.path, modification.replacement)
        if not self.computation.row_local(root):
            return discovery, root
        observations = self.task.verification
        size = self.state.language.type_definition(self.task.input_type).row_count(observations.inputs)
        rows = observations.scope.rows or tuple(range(size))
        comparison = factory(size, self.state.rank,
            self.task.costs.description(root, self.computation),
            self.task.costs.execution(root, observations, self.computation))
        parts = []
        for blocks, start in enumerate(range(0, size, width), 1):
            if not self.budget.available():
                return None, None
            stop = min(start + width, size)
            scope = ObservationScope(observations.scope.partition, rows[start:stop])
            try:
                behavior = self.observe(root, scope)
            except (ValueError, FloatingPointError):
                if self.telemetry is not None:
                    self.telemetry.stage_rejected(invalid=True)
                return Discovery(work=blocks), None
            selected = self.computation.select_observations(observations, scope, self.task.target_type)
            comparison.add(tuple(range(start, stop)), self.task.objective.loss(behavior.values, selected.targets))
            parts.append(behavior.values)
            if comparison.reject():
                if self.telemetry is not None:
                    self.telemetry.stage_rejected()
                return Discovery(evidence=(behavior,), work=blocks), None
        if not self.budget.available():
            return None, None
        key = self.computation.structural_key(root), observations.scope, observations
        self._behaviors[key] = Behavior(root, observations.scope, kind.concatenate(parts))
        return replace(discovery, work=len(parts)), root

    def verify(self, discovery: Discovery, *, root=None) -> Iterable[Assessment]:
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
            program = root if root is not None else self.computation.substitute(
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
                            publish_only=False, acquire=True) -> tuple[Discovery | Assessment, ...]:
        """Reuse current fitting evidence; bound additional acquisition per service."""
        if scope.partition != self.task.fit.scope.partition:
            raise ValueError("Capabilities receive fitting evidence only")
        allowance = getattr(self, "_acquisition_remaining", None)
        remaining = self.policies.service_width if allowance is None else allowance
        identity = scope, self.task.fit
        cursor = self._behaviors.acquisition.get(identity, 0)
        terms = self.state.frontier.ordered
        while acquire and cursor < len(terms):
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
            cached = self.cached_requirement(key)
            if requirement is None:
                requirement = cached
            if requirement is not None:
                # The active target may be reconstruction, not the cached predictive target.
                dependency = key if requirement is cached else (key,
                    self.computation.structural_key(self.computation.child_at(self.state.program, context.path)))
                records += (Discovery(evidence=(RequirementEvidence(requirement, dependency),)),)
        return records

    def develop(self, verified: tuple[Assessment, ...]) -> tuple[float | None, Assessment | None]:
        """Choose a verified change and report the service outcome."""
        for assessment in verified:
            if not assessment.valid or not isinstance(assessment.modification, LanguageModification):
                continue
            modification = assessment.modification
            language = self.state.language
            key = self.task.input_type, self.computation.definition_key(modification.definition)
            support = self.merge_support(language.support.get(key, ()), modification.witnesses)
            language.record_support(key, support, self.policies.support_capacity)
            if modification.definition in language.acquired:
                continue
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

    def remember_witnesses(self, terms, origin, *, concrete=False):
        """Retain verified syntax and provenance without observation payloads."""
        language = self.state.language
        # Keep the verified root ahead of its components when the bounded bank fills.
        for term in reversed(terms):
            if not isinstance(term, Application):
                continue
            key = self.task.input_type, self.computation.structural_key(term)
            previous = self.state.inherited_concrete.get(key) or language.concrete.get(key)
            witness = previous.witness if previous is not None else Witness(term, (), origin)
            language.remember_witness(key, witness, self.policies.witness_capacity)
            if concrete:
                language.remember_concrete(key, witness, self.policies.concrete_capacity)

    def commit(self, candidate: Assessment) -> None:
        """Commit a verified improvement for the current program revision."""
        if not self._improves(candidate):
            raise ValueError("Commit requires a verified improvement on the current revision")
        old = {self.computation.structural_key(term)
               for _, term in self.computation.occurrences(self.state.program) if isinstance(term, Application)}
        terms = tuple(term for _, term in self.computation.occurrences(candidate.root))
        concrete, definitions = set(), set()
        for term in terms:
            if isinstance(term, Application):
                key = self.computation.structural_key(term)
                if key not in old:
                    concrete.add((self.task.input_type, key))
                    definitions.add(term.definition)
        self.state.program = candidate.root
        self._behaviors.protect(candidate.root, self.task.fit, self.task.verification)
        self.state.rank = candidate.rank
        self.state.feasible = candidate.feasible
        self.state.established = candidate.established
        self.state.revision += 1
        for key, (path, _) in tuple(self._requirements.items()):
            if not path:
                continue
            try:
                current = self.computation.context_key(candidate.root, path)
            except ValueError:
                current = None
            if current != key[0]:
                del self._requirements[key]
        self._site_evidence.clear()
        if self.telemetry is not None:
            self.telemetry.committed(self.state, self.task)
        for name in definitions:
            self.state.language.usage.setdefault(name, KnowledgeUse()).credit(self._task_identity, self.state.revision)
        for key in concrete & self.state.activated_concrete:
            self.state.inherited_concrete[key].use.credit(self._task_identity, self.state.revision)
        self.remember_witnesses(terms, self._discovery_origin, concrete=True)
        for term in terms:
            self.state.frontier.remember(term)

    def admit(self, candidate: Assessment) -> None:
        """Apply a justified Abstract transition to L."""
        if not self.policies.admit_definition(self.state, candidate):
            raise ValueError("Admission requires valid witnesses and sufficient reuse evidence")
        self.state.language.retain(candidate.modification.definition)
        self.state.language.usage.setdefault(candidate.modification.definition.name,
            KnowledgeUse(last_trial=self.state.language.task_index))
        if self.telemetry is not None:
            self.telemetry.admitted()
        self.state.language.set_retained(self.policies.retained_definitions(self.state))
