"""Alternating same-process diagnostics against this round's source snapshot."""
import argparse
import cProfile
from dataclasses import replace
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import pstats
from statistics import median
import sys
from time import process_time
from types import ModuleType, SimpleNamespace

folder = Path(__file__).resolve().parent
before = ModuleType('rca_before')
before.__path__ = [str(folder / 'before/v9_py'), str(folder.parents[1])]
sys.modules[before.__name__] = before


def api(prefix):
    modules = [importlib.import_module(f'{prefix}.{name}') for name in
        ('src.representation', 'src.scheduler', 'src.workflow', 'tasks.__main__', 'tasks.protocol')]
    values = {key: value for module in modules for key, value in vars(module).items() if not key.startswith('_')}
    values['protocol'] = modules[-1]
    return SimpleNamespace(**values)


def row_for(a, case):
    suite = 'streams' if case == 'source_0' else 'standalone'
    seed, group, seconds, spec = next(a.protocol.groups('historical', suite, (401,)))
    row = next(row for row in a.protocol.data(suite, seed, group, spec, range(4)) if row[0] == case)
    return a.declare_task((row,), seconds)


def micro(a, phase, profiler=None):
    engine = a.RCA(replace(row_for(a, 'narrow_xor2'), budget=a.Budget(work=0)))
    engine.run()
    engine.budget.limits = a.Budget()
    engine.state.rank = engine._rank(engine.observe(engine.state.program, engine.task.verification.scope))
    requirement = engine.derive_requirement(a.Context(0), engine.task.fit.scope)
    source = a.Input(engine.task.input_type)
    read = next(d.name for d in engine.state.language.definitions() if d.name.endswith('.read'))
    columns = [a.Application(read, (source, a.Value(a.INTEGER, i)), a.INTEGER) for i in range(16)]
    comparisons = [a.Application('int.lt', (columns[i], columns[j]), 'bool') for i in range(8) for j in range(8, 16)]
    pairs = [(left, right) for left in comparisons for right in comparisons]
    candidates = ([a.Application('xor', pair, 'bool') for pair in pairs] if phase != 'fit_build' else None)
    if phase == 'verify':
        for candidate in candidates:
            list(engine.complete(a.Hypothesis(candidate, a.Context(0)), requirement))
    elif phase == 'evaluate':
        for candidate in candidates:
            engine.computation.validate(candidate)
    gc.collect()
    if profiler is not None:
        profiler.enable()
    start = process_time()
    if phase == 'fit_build':
        candidates = [a.Application('xor', pair, 'bool') for pair in pairs]
    cache = {}
    for candidate in candidates:
        if phase in ('fit', 'fit_build'):
            discovery, = engine.complete(a.Hypothesis(candidate, a.Context(0)), requirement)
            requirement.loss(discovery.evidence[0].values)
        elif phase == 'evaluate':
            engine.computation.evaluate(candidate, engine.task.fit, cache=cache)
        else:
            discovery = a.Discovery(modifications=(a.ProgramModification(a.Context(0), candidate, 'compose'),))
            assessment, = engine.verify(discovery)
            assert assessment.valid
    cpu = process_time() - start
    if profiler is not None:
        profiler.disable()
    return {'cpu': cpu, 'candidates': len(candidates)}


def fixed(a, case, profiler=None):
    class Recorded(a.RCA):
        def step(self, item):
            self.decisions.append((item.key, item.investigation.purpose, self.state.revision))
            super().step(item)
    engine = Recorded(replace(row_for(a, case), budget=a.Budget(work=650)))
    engine.decisions = []
    gc.collect()
    if profiler is not None:
        profiler.enable()
    start = process_time()
    state = engine.run()
    cpu = process_time() - start
    if profiler is not None:
        profiler.disable()
    key = engine.computation.structural_key
    signature = repr((key(state.program), tuple(state.frontier.terms), state.revision, len(state.evidence)))
    decisions = repr(engine.decisions)
    return dict(cpu=cpu, services=engine.budget.services,
        fingerprint=hashlib.sha256(signature.encode()).hexdigest(),
        decisions=hashlib.sha256(decisions.encode()).hexdigest(),
        expenditure=sum(item.expenditure for item in engine.agenda.entries.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--suite', choices=('micro', 'fixed'), default='micro')
    parser.add_argument('--pin', action='store_true', help='Keep both versions on the same allowed CPU')
    args = parser.parse_args()
    if args.pin:
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        (folder / f'{args.label}-environment.json').write_text(json.dumps({'cpu': cpu,
            'threads': {key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}) + '\n')
    versions = {'before': api('rca_before'), 'after': api('v9_py')}
    workloads = ('evaluate', 'fit', 'fit_build', 'verify') if args.suite == 'micro' else (
        'source_0', 'sequence', 'narrow_xor2', 'parity3', 'nested_arithmetic')
    execute = micro if args.suite == 'micro' else fixed
    rows = []
    for workload in workloads:
        for version in versions.values():
            execute(version, workload)
        for trial in range(5 if args.suite == 'micro' else 3):
            for label in (('before', 'after') if trial % 2 == 0 else ('after', 'before')):
                rows.append(dict(version=label, workload=workload, trial=trial,
                                 **execute(versions[label], workload)))
        print(workload, {v: round(median(r['cpu'] for r in rows if r['workload'] == workload and r['version'] == v)
                                  * (1e6 / 4096 if args.suite == 'micro' else 1000), 3) for v in versions}, flush=True)
        profiler = cProfile.Profile()
        execute(versions['after'], workload, profiler)
        profiler.dump_stats(str(folder / f'{args.label}-{workload}.prof'))
        with (folder / f'{args.label}-{workload}.txt').open('w') as output:
            pstats.Stats(profiler, stream=output).strip_dirs().sort_stats('tottime').print_stats(45)
    (folder / f'{args.label}.json').write_text(json.dumps(rows, indent=2) + '\n')
