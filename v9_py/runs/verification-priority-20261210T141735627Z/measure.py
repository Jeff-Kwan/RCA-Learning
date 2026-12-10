"""Paired bounded diagnostics against the saved pre-priority implementation."""
from dataclasses import replace
import gc
import importlib
import json
from pathlib import Path
from statistics import median
import sys
from time import process_time
from types import ModuleType

import numpy as np

folder = Path(__file__).resolve().parent
snapshot = ModuleType('rca_priority_before')
snapshot.__path__ = [str(folder / 'before.DNkW2Qip'), str(folder.parents[1])]
sys.modules[snapshot.__name__] = snapshot


def trial(prefix, case, seed, trial_id):
    def module(name):
        return importlib.import_module(f'{prefix}.{name}')

    workflow = module('src.workflow')
    scheduler = module('src.scheduler')
    policies = module('src.policies')
    rep = module('src.representation')
    telemetry = module('src.telemetry')
    runner = module('tasks.__main__')
    collector = telemetry.Telemetry()
    if case == 'noisy_squaring':
        task = module('task.squaring').squaring_task()
        task = replace(task, budget=scheduler.Budget(cpu=.52, wall=6.24))
    else:
        panel = 'historical' if seed in runner.protocol.SEEDS['historical'] else 'fresh'
        _, group, seconds, specs = next(runner.protocol.groups(panel, 'standalone', (seed,)))
        row = next(row for row in runner.protocol.data('standalone', seed, group, specs, range(4)) if row[0] == case)
        task = runner.declare_task((row,), seconds)

    class Timed(workflow.RCA):
        stage_cpu = verify_cpu = 0.
        first_commit = None

        def commit(self, candidate):
            super().commit(candidate)
            if self.first_commit is None:
                self.first_commit = self.budget.cpu_elapsed()

        def acquire(self, discoveries):
            source_cpu = 0.
            def timed_source():
                nonlocal source_cpu
                iterator = iter(discoveries)
                while True:
                    start = process_time()
                    result = next(iterator, None)
                    source_cpu += process_time() - start
                    if result is None:
                        return
                    yield result
            iterator = super().acquire(timed_source())
            while True:
                before = source_cpu
                start = process_time()
                result = next(iterator, None)
                self.stage_cpu += process_time() - start - (source_cpu - before)
                if result is None:
                    return
                yield result

        def verify(self, discovery):
            if not any(isinstance(change, rep.ProgramModification) for change in discovery.modifications):
                yield from super().verify(discovery)
                return
            start = process_time()
            assessed = tuple(super().verify(discovery))
            self.verify_cpu += process_time() - start
            yield from assessed

    engine = Timed(task, policies=policies.LearningPolicies(observation_rows=64), telemetry=collector)
    gc.collect()
    state = engine.run()
    report = collector.report()
    if case == 'noisy_squaring':
        exact = None
        solved = task.objective.satisfied(state.rank)
    else:
        exact = all(np.array_equal(
            engine.computation.evaluate(state.program, rep.Observations(rep.ObservationScope(split),
                row[1][part], row[2][part])).values, row[2][part])
            for part, split in enumerate(runner.SPLITS))
        solved = exact
    priority = report.get('verification_priority', {})
    return dict(version='before' if prefix == snapshot.__name__ else 'after', case=case, seed=seed, trial=trial_id,
                solved=solved, exact=exact, learner_cpu=report['run']['cpu_seconds'],
                first_improvement_cpu=engine.first_commit, termination=report['run']['termination'],
                priority=priority, verification_cpu=engine.verify_cpu+engine.stage_cpu,
                verification_rows=report['evidence']['verification'].get('rows_evaluated', 0),
                retained=report['discovery']['new_retained_structures'],
                assessments=report['discovery']['full_program_assessments'])


if __name__ == '__main__':
    import os
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    workloads = [('sequence',401), ('sequence',1201), ('narrow_xor2',401),
                 ('parity4',401), ('conditional',401), ('noisy_squaring',None)]
    prefixes = (snapshot.__name__, 'v9_py')
    results = []
    for case, seed in workloads:
        for prefix in prefixes:
            trial(prefix, case, seed, None)
        for i in range(3):
            order = prefixes if (i + workloads.index((case, seed))) % 2 == 0 else prefixes[::-1]
            for prefix in order:
                results.append(trial(prefix, case, seed, i))
        print(case, seed, [(name, sum(r['solved'] for r in results if r['case']==case and r['seed']==seed and r['version']==name),
                            round(median(r['learner_cpu'] for r in results if r['case']==case and r['seed']==seed and r['version']==name), 4))
                           for name in ('before','after')], flush=True)
        (folder / 'paired.json').write_text(json.dumps(results, indent=2) + '\n')
