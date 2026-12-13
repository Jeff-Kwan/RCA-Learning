# RCA Python learner

The Python learner constructs typed programs with `RCA(Task(...)).run()`. The engine runs construction, completion, verification, and commitment for both exact and approximate tasks.

## Set up and run

Use Linux and Python 3.14 for the tested environment. From the repository root, create a local environment and install the [pinned active dependency](requirements.txt).

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r v9_py/requirements.txt
```

Run the examples and fast tests from the repository root. They generate their own observations.

```sh
python -B -m v9_py.task.negation
python -B -m v9_py.task.squaring
python -B -m v9_py.task.reuse
python -B -m unittest discover -s v9_py/tests -v
```

The [task runner guide](tasks/README.md) covers synthetic and MNIST training, dataset inputs, outputs, and model loading.

## Use the Python API

A [task](src/workflow.py#L136) declares input and output types, fitting and verification observations, a language, an objective, a budget, costs, and an initial program. Use the bundled [squaring task](task/squaring.py) as a declaration example.

```python
from v9_py.src.telemetry import Telemetry
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task

telemetry = Telemetry(trace_limit=32)
state = RCA(squaring_task(), telemetry=telemetry).run()
program = state.program
report = telemetry.report()
```

Omit `telemetry` to run without a collector. `Telemetry()` keeps aggregates and milestones. A positive `trace_limit` also keeps a bounded service trace.

- `Budget(cache_bytes=...)` caps cached execution payloads across fitting and verification scopes. The default is 512 MiB.
- `LearningPolicies(observation_rows=N)` enables ordered fitting refinement and staged comparative verification. Row-subset reuse requires declared row-local execution.
- `LearningPolicies(capability_work=N)` sets the mathematical batch allowance. `service_width` bounds candidate events per service.
- Observation buffers, literal payloads, and semantic declarations must remain immutable during a run. Each `run()` starts with fresh cursors.

## Source map

| Location | Responsibility |
| --- | --- |
| [Workflow](src/workflow.py) | Task declaration, construction, resolution, verification, and commitment |
| [Representation](src/representation.py) and [plugins](src/plugins.py) | Terms, requirements, evidence, and capability declarations |
| [Computation](src/computation.py) | Binding, schema execution, scoped evaluation, and contextual requirements |
| [Frontier](src/frontier.py) | Typed operands and lazy construction |
| [Scheduler](src/scheduler.py) and [policies](src/policies.py) | Investigation availability, accounting, and allocation |
| [Language](src/language.py) and [memory](src/memory.py) | Definitions, inherited catalogs, and evidence storage |
| [Primitives](src/primitives/) and [objectives](src/objectives/) | Value semantics, mathematical operations, and objective ranks |
| [Diagnostics](diagnostics/) | Fixed-work traces and acceptance scripts |

See [documentation and reports](../docs/README.md) for implementation history and measured results. The [frozen Reference2 snapshot](reference2/README.md) has separate [CLI and checkpoint instructions](../docs/archive/rca-python-reference-usage.md).
