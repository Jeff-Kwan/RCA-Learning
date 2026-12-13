# RCA learner


The [frozen reference2 snapshot](reference2/README.md) and its [three-trial baseline](../docs/reports/rca-reference2-baseline.md) define the current benchmark standard.

The [saved run index](../docs/reports/rca-run-index.md) points to the latest synthetic and MNIST validation and their comparison data.

## Rebuild example

Run the minimal tasks in the new `src` learner from the directory containing `v9_py`.

```sh
python -B -m v9_py.task.negation
python -B -m v9_py.task.squaring
python -B -m v9_py.task.reuse
python -B -m unittest discover -s v9_py/tests -v
```

The negation and squaring tasks declare the input as incumbent, separate fit and verification partitions, the same structural costs, and two services for discovery and verification. RCA records fit evidence and evaluates the full substitution on the verification partition. A candidate commits when its verification objective rank strictly improves, including when residual error remains. The negation task also exercises incumbent preservation with a zero CPU budget.

The squaring task uses seed 59 with 64 rows per partition and additive Gaussian noise with standard deviation 0.02. Its objective uses verification MSE, structural costs to break ties, and a stopping target of 0.001 MSE. The same lifecycle evaluates the square with residual prediction error.

| Decision | Reference2 behavior used by the example |
| --- | --- |
| Construction | Enumerate typed operand bindings and try negation on the available Boolean operand. [Typed arguments](reference2/frontier.py#L370) · [Boolean negation probe](reference2/learner.py#L269) · [Primitive semantics](reference2/representation.py#L115) |
| Verification | Evaluate the complete program on separate observations. The Boolean objective ranks verified exactness first and uses the structural-unit charge from Reference2. The example has one verification partition and its declared execution charge is zero. [Whole-program scoring](reference2/learner.py#L172) |
| Development and termination | Keep the best verified improvement and increment the program revision on commitment. Offer one investigation phase at a time, check the budget before spending work, and stop on verified success. [Assessment and commitment](reference2/workflow.py#L241) · [Service accounting](reference2/workflow.py#L283) · [Exact offers and stopping](reference2/learner.py#L513) |

The rebuild now supports progressive typed composition, contextual replacement, declared parameter enumeration and fitting, Boolean complementary matching, reconstruction through the same completion path, and typed structural abstraction with verified witness bindings. Exact and approximate objectives use the same RCA lifecycle. No domain plugin is imported by the core.

Resolution can enumerate an unattached computation with no predictive requirement. An explicit operand demand can fit a parameterized template with closed operands through the usual completion callbacks. Its recipe cursor is separate from ordinary construction. Candidate ranking can reuse aligned row-local behavior and declared pullbacks. Scope-dependent contextual operations can instead score a term by substituting and executing it inside the enclosing program.

Acquired definitions remain in the semantic catalog. Task initialization selects a bounded active subset and gives dormant definitions another opportunity based on trial history. A validated witness binding can be offered in a retrieval trial and verified as a replacement at the matching program occurrence.

The reuse task continues development after objective satisfaction until an acquired definition is used. It learns a reusable square and then predicts the fourth power with zero fitting and verification MSE. The default policy still treats objective satisfaction as sufficient stopping evidence.

| Owner | Responsibility |
| --- | --- |
| `representation.py`, `plugins.py` | Terms, requirements, evidence and declared capabilities |
| `computation.py` | Structural identity, binding, schema execution, scoped evaluation and contextual requirements |
| `frontier.py` | Lazy Cartesian construction and retained structural operands |
| `scheduler.py`, `policies.py` | Opportunity availability/accounting and RCA allocation decisions |
| `workflow.py` | Shared construction, completion, acquisition, verification, commitment and admission |
| `telemetry.py` | Optional bounded run summaries, progress milestones and service traces |
| `language.py` | Stable definitions, inherited catalogs and construction availability |
| `primitives/`, `objectives/` | Value semantics, mathematical capabilities, losses and objective ranks |

See the [incremental implementation report](../docs/reports/rca-unified-incremental.md) for the initial implementation and the [correctness report](../docs/reports/rca-core-correctness.md) for subsequent corrections. Acquired schemas preserve lazy execution and routed row identities. Reconstruction requirements declare their local discrepancy ordering; final commitment still uses the whole-program verification objective. Abstraction utility subtracts the definition's storage charge once, using the cost model's `definition_description()` hook to avoid charging costs already included in executable descriptions.

The next increment adds pending operand demands, fixed/repeated/joint affine fitting, plugin-owned additive inversion, schema-derived completion, and validated coefficient-offset relationships. `LearningPolicies(observation_rows=N)` enables ordered fitting refinement and staged comparative verification; objective-owned nonnegative-loss bounds can reject early, while commitment still requires full verification. Cross-scope behavior reuse and staged verification require `Definition.row_local=True`: execution must commute with selecting and reordering observations. The default is false; acquired schemas derive this property from their bodies and actual arguments. Other computations retain full-scope execution and verification. Allocation combines verified productivity and waiting with alternating systematic-exploration service. See [the migration report](../docs/reports/rca-intelligence-migration.md) for measurements and limits.

Nonlinear parameter solving, general coupled operand demands, stochastic confidence policies, relational saved-model loading, and rebuilt MNIST capabilities remain outside the exercised implementation. Cursors are live-run state only; every `run()` starts fresh. Observations and semantic declarations must remain immutable during a run. Capability iterators cooperate with time limits; RCA bounds candidate attempts and additional evidence acquisition per service.

The [computational migration report](../docs/reports/rca-computational-migration.md) records the next increment: bounded capability batches, reusable plugin indexes, preparation, integer/sequence inversion, masked and conditional completion, pair joins, explicit acceptance constraints, and acquired retrieval. Its 105-test verification and small deterministic examples do not include synthetic protocols or MNIST benchmarks.

Optional telemetry observes the same lifecycle:

```python
from v9_py.src.telemetry import Telemetry
from v9_py.src.workflow import RCA

telemetry = Telemetry(trace_limit=32)  # Default 0 stores aggregates and milestones only.
state = RCA(task, telemetry=telemetry).run()
report = telemetry.report()
```

The report separates objective satisfaction, feasibility and the actual termination branch. It includes first-satisfactory-incumbent timing, elapsed search afterward, agenda work, observed acquisition/reuse, abstraction outcomes and final language use. Rank-only satisfaction checks occur at initialization and commitment so milestones stay accurate without retaining every revision. No additional evaluation or fitting occurs. Telemetry overhead remains inside the learning budget. See the [telemetry report](../docs/reports/rca-telemetry.md) for field meanings, tests and limitations.

The [computational optimization report](../docs/reports/rca-computational-optimizations.md) covers incremental witness indexing, run-local structural caches, direct behavior lookup, bounded vectorized/packed plugin kernels, and the interleaved XOR projection correction. `LearningPolicies(capability_work=64)` sets a mathematical batch allowance; the existing `service_width=1` still bounds candidate service. `Discovery.work` charges kernel work once, including unsuccessful probes. Construction order, scheduling priorities, acceptance and witness eligibility are unchanged. Observation values, literal payloads and semantic declarations must remain immutable during a run for these caches to be valid.

The active [raw MNIST runner](tasks/README.md#raw-mnist) uses the same RCA engine with image, score and categorical cross-entropy plugins. It reports the final verification-selected incumbent at a 30- or 60-process-CPU-second budget.

`Budget(cache_bytes=...)` limits recomputable execution payloads across fitting and verification scopes. The default is 512 MiB and views of a shared allocation count once. Published behavior order and indexes remain available after eviction through scoped references. History stores compact requirement summaries, and a historical behavior can reproduce its values against its original observations. Structure, active plugin work and the input observations have their own lifetimes outside the payload allowance.

Any batch proposer can declare `Definition.can_propose_batch` to check the input type, fitting objective's root requirement and typed path to the site. RCA caches the eligible providers and rotates among contextual sites under one agenda entry. Only an explicit `False` suppresses a provider. Use `Definition.pullback` to express the requirement on an operand and state the mathematical guarantee. A batch proposer can opt in to the objective's existing priority sample with `proposal_uses_pilot`. Unresolved hypotheses then use the fitting scope for completion. Whole-program verification governs commitment.

The sections below document the historical learner and benchmark protocol preserved in `reference2`; they do not describe the rebuilt `src` entry point. This incremental work does not claim full synthetic-suite or MNIST performance parity.

## Existing learner

Run the bundled synthetic protocol from the directory containing `v9_py`.

```sh
python -m v9_py.tasks --panel all --exact-suite all
```

Use `python -m v9_py train --help` for the training command. It reads fitting, scoring, and validation arrays named `x_fit`, `x_score`, `x_validation` and `y_fit`, `y_score`, `y_validation` from an NPZ file.

The Python adapters `learn` and `learn_approx` build the same task declaration. A direct task supplies one tuple of targets per output, in the same partition order as the observations.

```python
from v9_py import Budget, Task, train

result = train(Task(xs, (ys,), ("real",), library, "mse", Budget(wall=60., cpu=30.)))
```

### Approximate learner checkpoints

Each `learn_approx` call starts a fresh run. During a timed run, `on_checkpoint(record)` receives a JSON-ready record with the protected executable in `program`, the best executable so far by validation objective in `selected_program`, and their run measurements. Explicit `checkpoints` specify elapsed CPU seconds.

```python
import json
from pathlib import Path

from v9_py.learner import learn_approx
from v9_py.library import Library

library = Library()

def save_checkpoint(record):
    saved = dict(record)
    saved["definitions"] = library.snapshot()
    saved["abstractions"] = library.language.snapshot()
    Path(f"checkpoint-{record['scheduled']}.json").write_text(json.dumps(saved))

result = learn_approx(xs, ys, library, task="mse", seconds=30,
                      checkpoints=(2, 5, 10), on_checkpoint=save_checkpoint)
```

Use a saved checkpoint with `python -m v9_py predict` or pass its language to fresh CLI training with `--library`.
