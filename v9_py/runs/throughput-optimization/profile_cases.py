"""Attribute fixed-work representative runs without timing the profiler as speed."""
import cProfile
from dataclasses import replace
import json
from pathlib import Path
import pstats

from v9_py.src.scheduler import Budget
from v9_py.src.workflow import RCA
from v9_py.tasks import protocol
from v9_py.tasks.__main__ import declare_task

folder = Path(__file__).parent
rows = []
for case in ('source_0', 'sequence', 'narrow_xor2', 'parity3', 'nested_arithmetic'):
    suite = 'streams' if case == 'source_0' else 'standalone'
    seed, group, seconds, spec = next(protocol.groups('historical', suite, (401,)))
    row = next(row for row in protocol.data(suite, seed, group, spec, range(4)) if row[0] == case)
    engine = RCA(replace(declare_task((row,), seconds), budget=Budget(work=650)))
    profiler = cProfile.Profile()
    state = profiler.runcall(engine.run)
    profiler.dump_stats(str(folder / f'{case}.prof'))
    with (folder / f'{case}.txt').open('w') as output:
        stats = pstats.Stats(profiler, stream=output).strip_dirs().sort_stats('tottime')
        stats.print_stats(50)
    run = next(value[3] for key, value in stats.stats.items() if key[0] == 'workflow.py' and key[2] == 'run')
    readings = {}
    for file, function in [('workflow.py', 'observe'), ('workflow.py', 'verify'),
                           ('workflow.py', 'verify_abstraction'), ('workflow.py', 'abstract'),
                           ('workflow.py', 'applicable_evidence'), ('scheduler.py', 'refresh'),
                           ('policies.py', 'investigations'), ('computation.py', 'bind'),
                           ('computation.py', '_structural_key'), ('computation.py', '_validate')]:
        values = [value for key, value in stats.stats.items() if key[0] == file and key[2] == function]
        readings[f'{file}:{function}'] = dict(self=sum(v[2] for v in values)/run,
            cumulative=sum(v[3] for v in values)/run, calls=sum(v[1] for v in values))
    rows.append(dict(case=case, run=run, services=engine.budget.services, readings=readings,
        behavior_records=len(engine._behaviors), execution_entries=sum(len(entries) for scopes in engine._behaviors.execution.values()
                                                                  for entries in scopes.values())))
(folder / 'profiles.json').write_text(json.dumps(rows, indent=2) + '\n')
