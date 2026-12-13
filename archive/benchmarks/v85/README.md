# RCA v8.5 experiments

Run from the repository root with the dependencies installed. Use fresh output paths to preserve frozen records. See the [research report](../../../docs/archive/V85.md) for the protocol, results and follow-ups.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m benchmarks.v85.coverage_prefix --output /tmp/rca85-prefix
python -m benchmarks.v85.coverage --output /tmp/rca85-coverage
python -m benchmarks.v85.interactions --output /tmp/rca85-interactions
python -m benchmarks.v85.continuation fixed --output /tmp/rca85-resume
python -m benchmarks.v85.continuation timed --output /tmp/rca85-development
python -m benchmarks.v85.acquisition --output /tmp/rca85-acquisition
python -m benchmarks.v85.consolidation --output /tmp/rca85-consolidation
python -m benchmarks.v85.mnist train --output /tmp/rca85-mnist
python -m benchmarks.v85.mnist evaluate --output /tmp/rca85-mnist
python -m benchmarks.v85.mnist train --ordinary-only --checkpoints 10 30 --output /tmp/rca85-ordinary
python -m benchmarks.v85.mnist evaluate --output /tmp/rca85-ordinary
```

The [coverage audit](../../../docs/archive/V85-COVERAGE.md) gives exact v8.2 reference replay commands. See the [v8.5 report](../../../docs/archive/V85.md) for recorded executables, source hashes, and evaluation files. The MNIST commands expect the four [MNIST IDX files](../../../v9_py/tasks/README.md#raw-mnist) in a local `data/` directory by default. The official test is opened by the retrospective command after it verifies the frozen artifact hashes.

Run the focused conditional replication with `python -m benchmarks.v85.acquisition --focus conditional --seeds 59 60 --output /tmp/rca85-acquisition-final`. The broader acquisition archive includes the exact intermediate source used for its primary measurements. The continuation command freezes the protected program at each requested time and writes a portable executable and a trusted local continuation state.

A Python process can append new fitting observations or resume the same partitions with the same seed, task, name, and options.

```python
from rca.approximate import LearningSession, learn_approx

session = LearningSession()
learn_approx(xs, ys, task="mse", seconds=120, cpu_seconds=15, session=session)
session.save("learning.pkl")

session = LearningSession.load("learning.pkl")
learn_approx(xs, ys, task="mse", seconds=120, cpu_seconds=15, session=session)
```

Here `xs` and `ys` are aligned tuples in fit, comparative, validation, and optional explicit promotion order. Each invocation receives an additional time budget. New fitting rows may be appended to the original first partition while the other arrays stay identical.
