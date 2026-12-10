"""Serial candidate-only measurements of the unchanged saved synthetic protocol."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
source = sorted(Path('v9_py/src').rglob('*.py')) + [Path('v9_py/tasks/__main__.py')]
hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source}
(root / 'source.json').write_text(json.dumps(hashes, indent=2) + '\n')
os.sched_setaffinity(0, {1})
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1', PYTHONHASHSEED='0')
for trial in range(1, 4):
    directory = root / f'trial-{trial}'
    directory.mkdir()
    started = time.perf_counter()
    with (directory / 'command.log').open('w') as log:
        result = subprocess.run([sys.executable, '-B', '-m', 'v9_py.tasks', '--panel', 'all',
                                 '--exact-suite', 'all', '--output', str(directory / 'all.jsonl')],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - started
    records = [json.loads(line) for line in (directory / 'all.jsonl').read_text().splitlines()]
    batches = {record['batch_id']: record for record in records}
    summary = {'trial': trial, 'exit_code': result.returncode, 'outputs': len(records),
        'exact': sum(record['all_partitions_exact'] for record in records), 'batches': len(batches),
        'learner_cpu': sum(record['cpu_seconds'] for record in batches.values()),
        'learner_wall': sum(record['wall_seconds'] for record in batches.values()),
        'command_wall': wall, 'services': sum(record['services'] for record in batches.values())}
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
assert hashes == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source}
