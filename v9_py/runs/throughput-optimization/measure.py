"""Focused throughput/profile diagnostics; no search or benchmark protocol run."""
import argparse
import cProfile
from dataclasses import replace
import json
from pathlib import Path
import pstats
from statistics import median
from time import process_time

import numpy as np

from v9_py.src.representation import Application, Context, Discovery, Hypothesis, Input, ProgramModification, Value
from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.src.primitives.integer import INTEGER
from v9_py.tasks import protocol
from v9_py.tasks.__main__ import declare_task
from v9_py.reference2 import learner as ref, workflow as ref_workflow
from v9_py.reference2.library import Library
from v9_py.reference2.representation import term, evaluate


def setup():
    seed, group, seconds, spec = next(protocol.groups('historical', 'standalone', (401,)))
    row = next(row for row in protocol.data('standalone', seed, group, spec, range(4)) if row[0] == 'narrow_xor2')
    engine = RCA(replace(declare_task((row,), seconds), budget=Budget(work=0)))
    engine.run()
    engine.budget.limits = Budget()
    engine.state.rank = engine._rank(engine.observe(engine.state.program, engine.task.verification.scope))
    requirement = engine.derive_requirement(Context(0), engine.task.fit.scope)
    source = Input(engine.task.input_type)
    read = next(d.name for d in engine.state.language.definitions() if d.name.endswith('.read'))
    columns = [Application(read, (source, Value(INTEGER, i)), INTEGER) for i in range(16)]
    comparisons = [Application('int.lt', (columns[i], columns[j]), 'bool') for i in range(8) for j in range(8, 16)]
    candidates = [Application('xor', (a, b), 'bool') for a in comparisons for b in comparisons]
    refs = [term('lt', term('read', i), term('read', j)) for i in range(8) for j in range(8, 16)]
    reference_candidates = [term('xor', a, b) for a in refs for b in refs]
    task = ref_workflow.Task(row[1][:3], (row[2][:3],), ('bool',), Library(), 'exact', ref_workflow.Budget())
    state = ref_workflow.LearningState(task, task.language, ref_workflow.RunBudget(task.budget))
    search = ref.Search(state)
    return engine, requirement, candidates, search, reference_candidates


def trial(implementation, phase, profiler=None):
    engine, requirement, candidates, search, references = setup()
    count = 0
    if implementation == 'reference2':
        goal = search.state.goals[0]
        fitted = [search.value(candidate, 0) for candidate in references] if phase == 'verify' else None
        if profiler is not None:
            profiler.enable()
        start = process_time()
        for i, candidate in enumerate(references):
            if phase == 'fit':
                goal.requirement.matches(search.value(candidate, 0))
            else:
                assert search.score(goal, (candidate, fitted[i], True)) is not None
            count += 1
    else:
        if phase == 'verify':
            for candidate in candidates:
                list(engine.complete(Hypothesis(candidate, Context(0)), requirement))
        if profiler is not None:
            profiler.enable()
        start = process_time()
        for candidate in candidates:
            if phase == 'fit':
                discovery, = engine.complete(Hypothesis(candidate, Context(0)), requirement)
                requirement.loss(discovery.evidence[0].values)
            else:
                discovery = Discovery(modifications=(ProgramModification(Context(0), candidate, 'compose'),))
                assessment, = engine.verify(discovery)
                assert assessment.valid
            count += 1
    elapsed = process_time() - start
    if profiler is not None:
        profiler.disable()
    return dict(cpu=elapsed, candidates=count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--reference', action='store_true')
    args = parser.parse_args()
    folder = Path(__file__).parent
    results = {}
    for implementation in (('reference2', 'src') if args.reference else ('src',)):
        for phase in ('fit', 'verify'):
            trial(implementation, phase)  # Identical warmup, excluded from measurements.
            rows = [trial(implementation, phase) for _ in range(5)]
            key = f'{implementation}-{phase}'
            results[key] = rows
            print(key, f'{median(row["cpu"] for row in rows) * 1e6 / rows[0]["candidates"]:.2f} us/candidate', flush=True)
            if implementation == 'src':
                profiler = cProfile.Profile()
                trial(implementation, phase, profiler)
                profiler.dump_stats(str(folder / f'{args.label}-{phase}.prof'))
                with (folder / f'{args.label}-{phase}.txt').open('w') as output:
                    pstats.Stats(profiler, stream=output).strip_dirs().sort_stats('tottime').print_stats(45)
    (folder / f'{args.label}.json').write_text(json.dumps(results, indent=2) + '\n')
