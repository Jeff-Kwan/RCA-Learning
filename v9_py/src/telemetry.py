"""Optional, bounded observations of RCA; never a source of learning decisions."""

from collections import Counter, defaultdict
from dataclasses import asdict
from time import perf_counter, process_time

from .representation import Application, Assessment, Discovery, LanguageModification


class Telemetry:
    """One reusable run collector. Report construction and output follow training.

    Rank-only satisfaction checks at initialization/commit preserve exact milestones
    without an unbounded commit history. No evaluation or fitting is performed.
    Service and capability CPU are overlapping views and must not be added.
    """
    def __init__(self, *, trace_limit=0):
        if not isinstance(trace_limit, int) or trace_limit < 0:
            raise ValueError("trace_limit must be a nonnegative integer")
        self.trace_limit = trace_limit
        self._report = None

    def start(self, task, budget):
        self._report = None
        self._cpu, self._wall = budget.started_cpu, budget.started_wall
        self._budgets = asdict(task.budget)
        self._partitions = {task.fit.scope.partition: 'fitting', task.verification.scope.partition: 'verification'}
        self._counts = Counter()
        self._evidence = {role: Counter() for role in ('fitting', 'verification')}
        self._investigations = defaultdict(Counter)
        self._trace, self._dropped, self._cursor = [], 0, 0
        self._initial = self._final = self._first_objective = self._first_satisfactory = None
        self._first_commit = None
        self._verification = Counter()
        self._initial_structures = 0
        self._initial_usage = {}
        self._initial_concrete = {}

    def _time(self):
        return {'cpu_seconds': process_time() - self._cpu, 'wall_seconds': perf_counter() - self._wall}

    def _record(self, record):
        if len(self._trace) < self.trace_limit:
            self._trace.append(record)
        else:
            self._dropped += 1

    def _progress(self, state, task):
        record = {**self._time(), 'revision': state.revision, 'rank': state.rank,
                  'feasible': state.feasible,
                  'all_constraints_established': all(c.key in state.established for c in task.constraints)}
        satisfied = None if state.rank is None else task.objective.satisfied(state.rank)
        record['objective_satisfied'] = satisfied
        if satisfied is True:
            if self._first_objective is None:
                self._first_objective = record
            if state.feasible and self._first_satisfactory is None:
                self._first_satisfactory = record
        self._final = record
        return record

    def initialized(self, state, task):
        self._initial_structures = len(state.frontier.terms)
        self._initial_usage = {name: self._usage_totals(use) for name, use in state.language.usage.items()}
        self._initial_concrete = {key: self._usage_totals(item.use) for key, item in state.inherited_concrete.items()}
        self._initial = self._progress(state, task)
        self._consume(state)

    def committed(self, state, task):
        self._counts['commits'] += 1
        progress = self._progress(state, task)
        if self._first_commit is None:
            self._first_commit = progress
        self._record({'event': 'commit', **progress})

    def verification_duplicate(self):
        self._verification['duplicates'] += 1

    def verification_rebased(self):
        self._verification['rebased'] += 1

    def verification_invalidated(self):
        self._verification['invalidated_site'] += 1

    def verification_enqueued(self, ranked, evicted, cpu):
        self._verification['ranked' if ranked else 'unranked'] += 1
        self._verification['evicted'] += evicted
        self._verification['ranking_cpu_seconds'] += cpu

    def _consume(self, state):
        for index in range(self._cursor, len(state.evidence)):
            record = state.evidence[index]
            if isinstance(record, Discovery):
                self._counts['returned_hypotheses'] += len(record.hypotheses)
                self._counts['abstraction_proposals'] += sum(
                    isinstance(change, LanguageModification) for change in record.modifications)
            elif isinstance(record, Assessment):
                self._counts['completed_assessments'] += 1
                if isinstance(record.modification, LanguageModification):
                    self._counts['valid_abstraction_assessments'] += bool(record.valid)
                else:
                    self._counts['full_program_assessments'] += 1
        self._cursor = len(state.evidence)

    def service(self, item, status, expenditure, cpu_seconds, state):
        self._consume(state)
        totals = self._investigations[item.investigation.purpose]
        totals.update(services=1, expenditure=expenditure, cpu_seconds=cpu_seconds)
        totals[status] += 1
        if item.gain is not None:
            totals['reported_gain'] += item.gain
            totals['services_with_gain'] += 1
        self._record({'event': 'service', 'purpose': item.investigation.purpose,
                      'service': item.last_service + 1, 'status': status,
                      'expenditure': expenditure, 'cpu_seconds': cpu_seconds, 'gain': item.gain})

    def observed(self, scope, acquired=0, reused=0, *, cache_hit=False):
        totals = self._evidence[self._partitions[scope.partition]]
        totals['observe_calls'] += 1
        totals['rows_evaluated'] += acquired
        totals['rows_reused'] += reused
        if cache_hit:
            totals['cache_hits'] += 1

    def stage_rejected(self, *, invalid=False):
        self._counts['staged_invalid' if invalid else 'staged_rejections'] += 1

    def abstraction_invalid(self):
        self._counts['invalid_abstractions'] += 1

    def abstraction_declined(self, assessment):
        self._counts['utility_rejections' if assessment.utility is not None and assessment.utility <= 0
                     else 'other_policy_rejections'] += 1

    def admitted(self):
        self._counts['admissions'] += 1

    def witness_instance_proposed(self):
        self._counts['witness_instance_proposals'] += 1

    @staticmethod
    def _usage_totals(use):
        return use.activations, use.cpu_seconds, use.improvements, use.expenditure, use.retrieval_cpu_seconds

    def _usage_delta(self, use, previous):
        fields = ('hypothesis_activations', 'capability_cpu_seconds', 'verified_improving_revisions',
                  'retrieval_work', 'retrieval_cpu_seconds')
        return {key: current - before for key, current, before in
                zip(fields, self._usage_totals(use), previous or (0,) * len(fields), strict=True)}

    def finish(self, engine, state, reason, error=None):
        elapsed = self._time()
        if state is not None:
            self._consume(state)
        used = Counter()
        concrete_used = set()
        if state is not None:
            for _, term in engine.computation.occurrences(state.program):
                if isinstance(term, Application):
                    used[term.definition] += 1
                    if state.inherited_concrete:
                        concrete_used.add((engine.task.input_type, engine.computation.structural_key(term)))
        usage = {} if state is None else {name: {
            **self._usage_delta(item, self._initial_usage.get(name)),
            'final_program_occurrences': used[name],
        } for name, item in state.language.usage.items() if name in used or
            self._usage_totals(item) != self._initial_usage.get(name)}
        for name, count in used.items():
            usage.setdefault(name, {'hypothesis_activations': 0, 'capability_cpu_seconds': 0.,
                'verified_improving_revisions': 0, 'retrieval_work': 0,
                'retrieval_cpu_seconds': 0., 'final_program_occurrences': count})
        concrete = Counter()
        if state is not None:
            for key, item in state.inherited_concrete.items():
                concrete.update(self._usage_delta(item.use, self._initial_concrete.get(key)))
                concrete['final_program_terms'] += key in concrete_used and key in state.activated_concrete
        first = self._first_satisfactory
        self._report = {
            'run': {**elapsed, 'budgets': self._budgets, 'termination': reason,
                    'exception': None if error is None else type(error).__name__,
                    'completed_services': engine.budget.services},
            'progress': {'initial': self._initial, 'final': self._final,
                'commits': self._counts['commits'], 'first_objective_satisfaction': self._first_objective,
                'first_verified_improvement': self._first_commit,
                'first_satisfactory_incumbent': first,
                'search_after_satisfaction': None if first is None else {
                    key: elapsed[key] - first[key] for key in ('cpu_seconds', 'wall_seconds')}},
            'investigations': {name: dict(totals) for name, totals in self._investigations.items()},
            'verification_priority': dict(self._verification),
            'discovery': {**{key: self._counts[key] for key in (
                'returned_hypotheses', 'completed_assessments', 'full_program_assessments')},
                'new_retained_structures': None if state is None else len(state.frontier.terms) - self._initial_structures},
            'evidence': {**{role: dict(totals) for role, totals in self._evidence.items()},
                         'staged_rejections': self._counts['staged_rejections'],
                         'staged_invalid': self._counts['staged_invalid']},
            'language': {**{key: self._counts[key] for key in (
                'abstraction_proposals', 'invalid_abstractions', 'valid_abstraction_assessments',
                'utility_rejections', 'other_policy_rejections', 'admissions',
                'witness_instance_proposals')}, 'usage': usage,
                'concrete': {'selected_terms': len(self._initial_concrete),
                             'activated_terms': 0 if state is None else len(state.activated_concrete), **concrete},
                'task_identity': engine._task_identity},
            'resources': {'frontier_structures': None if state is None else len(state.frontier.terms),
                'pending_dependencies': None if state is None else len(state.pending),
                'knowledge_witnesses': None if state is None else len(state.language.witnesses),
                'knowledge_concrete': None if state is None else len(state.language.concrete),
                'knowledge_support_groups': None if state is None else len(state.language.support),
                'active_acquired_definitions': None if state is None else len(state.language.retained or ()),
                'behavior_cache_entries': len(engine._behaviors),
                'requirement_cache_entries': len(engine._requirements), 'index_instances': len(engine._indexes),
                'numerical_cache': engine._behaviors.payloads.report()},
            'trace': list(self._trace), 'trace_limit': self.trace_limit, 'trace_records_dropped': self._dropped,
        }

    def report(self):
        """Return the completed summary; callers own serialization and output."""
        if self._report is None:
            raise RuntimeError("No completed telemetry run")
        return self._report
