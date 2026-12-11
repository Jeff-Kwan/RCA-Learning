from dataclasses import replace
from itertools import repeat
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from v9_py.src.computation import Computation
from v9_py.src.objectives.squared_error import SquaredError
from v9_py.src.policies import LearningPolicies
from v9_py.src.primitives.real import REAL
from v9_py.src.representation import Context, Discovery, ProgramModification, Value
from v9_py.src.scheduler import Budget
from v9_py.src.telemetry import Telemetry
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task
from v9_py.task.squaring import squaring_task
from v9_py.task.reuse import reuse_task, DevelopUntilReuse


class Ordinary(LearningPolicies):
    def should_stop(self, state, task):
        return False

    def investigations(self, state, task):
        return ((key, work) for key, work in super().investigations(state, task) if key == 'ordinary')


class TwoCommits(RCA):
    def investigate(self, investigation):
        for value in (1., 3.):
            revision = self.state.revision
            yield Discovery(modifications=(ProgramModification(Context(revision), Value(REAL, value)),))
            while self.state.revision == revision:
                yield Discovery()
        yield from repeat(Discovery())


def constant_task(objective=None):
    task = squaring_task()
    return replace(task, budget=Budget(work=4), initial_program=Value(REAL, 0.),
        objective=SquaredError(0) if objective is None else objective,
        fit=replace(task.fit, targets=np.full(64, 3.)),
        verification=replace(task.verification, targets=np.full(64, 3.)))


class TelemetryTests(TestCase):
    def test_same_learning_and_evaluation_with_and_without_telemetry(self):
        class RecordingRCA(RCA):
            def step(self, item):
                self.decisions.append((item.key, item.investigation.purpose, self.state.revision))
                super().step(item)
        original = Computation.evaluate
        for task, policy in ((negation_task(), LearningPolicies), (squaring_task(), LearningPolicies),
                             (replace(reuse_task(), budget=Budget(work=300)), DevelopUntilReuse)):
            runs = []
            for collector in (None, Telemetry(trace_limit=2)):
                calls = []
                def evaluate(computation, term, observations, scope=None, **options):
                    calls.append((computation.structural_key(term), observations.scope, scope))
                    return original(computation, term, observations, scope, **options)
                engine = RecordingRCA(task, policies=policy(), telemetry=collector)
                engine.decisions = []
                # Compare allocations with equal service CPU, which is an input to the policy.
                with patch('v9_py.src.workflow.process_time', return_value=0.), \
                        patch.object(Computation, 'evaluate', evaluate), \
                        patch.object(type(task.objective), 'loss', autospec=True,
                                     side_effect=type(task.objective).loss) as loss, \
                        patch.object(type(task.objective), 'requirement', autospec=True,
                                     side_effect=type(task.objective).requirement) as fitting:
                    state = engine.run()
                runs.append((engine.computation.structural_key(state.program), state.revision,
                             engine.decisions, calls, loss.call_count, fitting.call_count))
                self.assertTrue(all(call[1].partition in ('fit', 'verification') for call in calls))
                if collector is not None:
                    report = collector.report()
                    self.assertEqual(report['progress']['commits'], state.revision)
                    self.assertEqual(sum(x['services'] for x in report['investigations'].values()), engine.budget.services)
                    self.assertEqual(sum(x['expenditure'] for x in report['investigations'].values()),
                                     sum(item.expenditure for item in engine.agenda.entries.values()))
                    self.assertAlmostEqual(sum(x['cpu_seconds'] for x in report['investigations'].values()),
                                           sum(item.cpu_seconds for item in engine.agenda.entries.values()))
                    self.assertEqual(report['progress']['final']['rank'], state.rank)
                    self.assertIsNotNone(report['progress']['first_satisfactory_incumbent'])
                    self.assertLessEqual(len(report['trace']), 2)
                    json.dumps(report)
                    if policy is DevelopUntilReuse:
                        self.assertGreater(report['language']['admissions'], 0)
                        self.assertGreater(report['language']['usage'][state.program.definition]['final_program_occurrences'], 0)
            self.assertEqual(runs[0], runs[1])

    def test_commit_times_gain_none_and_bounded_history(self):
        class NoGain(SquaredError):
            def gain(self, before, after):
                return None
        collector = Telemetry(trace_limit=1)
        times = [dict(cpu_seconds=c, wall_seconds=w) for c, w in ((.1, .2), (1., 2.), (3., 4.), (8., 9.))]
        engine = TwoCommits(constant_task(NoGain(0)), policies=Ordinary(), telemetry=collector)
        with patch.object(collector, '_time', side_effect=times):
            state = engine.run()
        report = collector.report()
        self.assertEqual(state.revision, 2)
        self.assertEqual(report['progress']['commits'], 2)
        self.assertEqual(report['progress']['first_satisfactory_incumbent']['revision'], 2)
        self.assertEqual(report['progress']['search_after_satisfaction'], dict(cpu_seconds=5., wall_seconds=5.))
        self.assertEqual(report['run']['termination'], 'budget')
        self.assertEqual(len(report['trace']), 1)
        self.assertEqual(report['trace_records_dropped'], 5)  # Two commits and four services.
        self.assertNotIn('reported_gain', report['investigations']['explore'])

    def test_initial_satisfaction_feasibility_and_reset(self):
        from v9_py.src.representation import AcceptanceConstraint
        task = negation_task(Budget(work=3))
        task = replace(task, fit=replace(task.fit, targets=task.fit.inputs),
                       verification=replace(task.verification, targets=task.verification.inputs))
        collector = Telemetry()
        engine = RCA(task, telemetry=collector)
        engine.run()
        first = collector.report()
        self.assertEqual(first['run']['termination'], 'policy')
        self.assertEqual(first['progress']['first_satisfactory_incumbent']['revision'], 0)
        impossible = AcceptanceConstraint('required', task.fit.scope, lambda outputs, targets: False)
        engine.task = replace(task, constraints=(impossible,), budget=Budget(work=1))
        engine.run()
        report = collector.report()
        self.assertIsNotNone(report['progress']['first_objective_satisfaction'])
        self.assertIsNone(report['progress']['first_satisfactory_incumbent'])
        self.assertEqual(report['progress']['commits'], 0)
        self.assertEqual(first['run']['completed_services'], 0)
        self.assertEqual(report['run']['completed_services'], 1)

    def test_expiry_exhaustion_and_exception_propagation(self):
        class Empty(LearningPolicies):
            def investigations(self, state, task):
                return ()
        for engine, reason in ((RCA(negation_task(Budget(cpu=0))), 'budget'),
                               (RCA(negation_task(), policies=Empty()), 'exhausted')):
            engine.telemetry = Telemetry()
            engine.run()
            report = engine.telemetry.report()
            self.assertEqual(report['run']['termination'], reason)
            self.assertEqual(report['run']['completed_services'], 0)
            self.assertIsNone(report['progress']['first_satisfactory_incumbent'])
        class Broken(RCA):
            def investigate(self, investigation):
                raise RuntimeError('original failure')
        engine = Broken(negation_task(), telemetry=Telemetry())
        with self.assertRaisesRegex(RuntimeError, 'original failure'):
            engine.run()
        report = engine.telemetry.report()
        self.assertEqual(report['run']['termination'], 'exception')
        self.assertEqual(report['run']['exception'], 'RuntimeError')
        self.assertEqual(report['run']['completed_services'], 0)
        engine.task = replace(engine.task, initial_program=None)
        with self.assertRaises(ValueError):
            engine.run()
        self.assertIsNone(engine.telemetry.report()['progress']['initial'])

    def test_cache_reuse_and_staged_rejection_are_counted(self):
        class BadCandidate(RCA):
            def investigate(self, investigation):
                yield Discovery(modifications=(ProgramModification(Context(0), Value(REAL, 100.)),))
        engine = BadCandidate(replace(squaring_task(), budget=Budget(work=3)),
            policies=Ordinary(observation_rows=8), telemetry=Telemetry())
        state = engine.run()
        report = engine.telemetry.report()
        self.assertEqual(state.revision, 0)
        self.assertEqual(report['evidence']['staged_rejections'], 1)
        self.assertEqual(report['evidence']['verification']['rows_evaluated'], 72)
        self.assertEqual(report['discovery']['full_program_assessments'], 0)
        engine = TwoCommits(constant_task(), policies=Ordinary(observation_rows=8), telemetry=Telemetry())
        engine.task = replace(engine.task, budget=Budget(work=60))
        engine.run()
        report = engine.telemetry.report()
        self.assertGreater(report['evidence']['verification']['cache_hits'], 0)
        self.assertGreater(report['evidence']['verification']['rows_reused'], 0)
        self.assertEqual(report['progress']['commits'], 2)

    def test_invalid_witness_and_utility_rejections_are_distinct(self):
        from v9_py.src.plugins import Argument, Definition
        from v9_py.src.representation import Input, LanguageModification, Slot, Witness
        definition = Definition('identity', (Argument(REAL),), REAL, schema=Slot(0, REAL, 'operand'))
        source = Input(REAL)
        valid = LanguageModification(definition, (Witness(source, ((0, source),)),))
        invalid = replace(valid, witnesses=(Witness(source, ((0, Value(REAL, 1.)),)),))
        class Abstractions(RCA):
            def investigate(self, investigation):
                yield Discovery(modifications=(invalid, valid))
        engine = Abstractions(replace(squaring_task(), budget=Budget(work=5)),
                              policies=Ordinary(), telemetry=Telemetry())
        engine.run()
        report = engine.telemetry.report()
        language = report['language']
        self.assertEqual(language['abstraction_proposals'], 2)
        self.assertEqual(language['invalid_abstractions'], 1)
        self.assertEqual(language['valid_abstraction_assessments'], 1)
        self.assertEqual(language['utility_rejections'], 1)
        self.assertEqual(language['admissions'], 0)
        self.assertEqual(report['investigations']['explore']['exhausted'], 1)
        self.assertEqual(report['run']['termination'], 'exhausted')

    def test_cross_scope_reuse_counts_only_missing_evaluated_rows(self):
        from v9_py.src.representation import Application, Input, ObservationScope
        term = Application('mul', (Input(REAL), Input(REAL)), REAL)
        class Observe(RCA):
            def initialize(self):
                state = super().initialize()
                self.observe(term, ObservationScope('fit', (4, 1)))
                self.observe(term, ObservationScope('fit', (1, 3, 4)))
                return state
        class Empty(Ordinary):
            def investigations(self, state, task):
                return ()
        engine = Observe(squaring_task(), policies=Empty(), telemetry=Telemetry())
        engine.run()
        report = engine.telemetry.report()
        self.assertEqual(report['evidence']['fitting']['rows_evaluated'], 67)
        self.assertEqual(report['evidence']['fitting']['rows_reused'], 2)
        saved = json.dumps(report)
        engine.observe(term, engine.task.fit.scope)
        self.assertEqual(json.dumps(engine.telemetry.report()), saved)
