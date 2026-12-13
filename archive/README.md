# Archived RCA

This directory contains the previous [learner](rca/README.md), benchmark harnesses, regression tests, examples, and Python dependencies. RCA v8.5 developed a typed executable program from data through structural search, analytical fitting, and abstraction.

- [RCA v8.5 architecture and experiments](../docs/archive/V85.md)
- [Construction audit and coverage](../docs/archive/V85-COVERAGE.md)
- [RCA v8.2 architecture and experiments](../docs/archive/V82.md)
- [RCA v8.1 integration and experiments](../docs/archive/V81.md)
- [RCA v8 architecture and experiments](../docs/archive/V8.md)
- [RCA v7 architecture and experiments](../docs/archive/V7.md)
- [RCA v6.5 architecture and experiments](../docs/archive/V65.md)
- [RCA v6.1 diagnostics and results](../docs/archive/V61.md)
- [RCA v6 research report](../docs/archive/V6.md)
- [MNIST and distillation commands](benchmarks/mnist/README.md)
- [Documentation and historical reports](../docs/README.md)

## Run the archived learner

Use Python 3.11 or later. Run these commands from this archive directory.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python -m rca predict examples/client.json examples/inputs.npy /tmp/rca-client.npy
```

The [v8.5 benchmarks](benchmarks/v85/README.md) cover construction, continuation, acquired language, consolidation, and longitudinal raw MNIST. The [MNIST tools](benchmarks/mnist/README.md) also provide the teacher-data and prediction interfaces.

For benchmark replays, copy the contents of this directory to a scratch directory. Copy in the [MNIST IDX files](../v9_py/tasks/README.md#raw-mnist) under `data/`. Some historical harnesses also require the original checkpoints, cost calibrations, or source snapshots under `results/`. Those inputs must be supplied separately for an exact replay.

## Exact synthesis

The exact learner accepts six NumPy arrays in one archive. Name them `x_fit`, `y_fit`, `x_score`, `y_score`, `x_validation`, and `y_validation`. Integer inputs use shape `(N, 16)`. Boolean and integer targets use shape `(N,)`, and sequence targets use shape `(N, 16)`.

```sh
python -m rca train task.npz learned.json --kind bool --task first_task
python -m rca train related.npz second.json --kind bool --task second_task --library learned.json
python -m rca predict second.json inputs.npy predictions.npy
```

## Approximate learning

The same archive format supports approximate tasks. Use `--kind categorical` with one-hot or soft targets of shape `(N, K)`, `--kind boolean` with Boolean targets, or `--kind mse` and `--kind mae` with scalar targets. Raw image batches use shape `(N, H, W)`. The structural split supplies disjoint comparative and promotion observations. Validation selects the returned program from predeclared protected checkpoints.

```sh
python -m rca train observations.npz learned.json --kind categorical --seconds 30
python -m rca predict learned.json inputs.npy probabilities.npy
```

## Code map

- [Representation](rca/representation.py) defines typed expressions and serialization.
- [Learner](rca/learner.py) constructs, fits, and verifies executable edits.
- [Frontier](rca/frontier.py) enumerates typed recipes with persistent cursors.
- [Session](rca/session.py) saves developing and protected programs, language and search progress.
- [Library](rca/library.py) retains reusable definitions.
- [Native executor](rca/native.py) prepares typed programs for CPU inference.
- [Benchmarks](benchmarks/README.md) provides held-out evaluation and profiling.
