# RCA implementation reference

This is the living reference for the current Replace–Compose–Abstract (RCA) code. It covers the executable language, the exact and statistical learners, training and deployment, and the benchmark scripts. The source inventory below includes each function and method, including private helpers, with its signature and source location. The [v8.5 report](archive/V85.md) holds the measured research results.

- [Running RCA and data contracts](#running-rca-and-data-contracts)
- [Executable programs](#executable-programs)
- [Statistical learning](#statistical-learning)
- [Exact synthesis](#exact-synthesis)
- [Module responsibilities](#module-responsibilities)
- [Benchmark scripts](#benchmark-scripts)
- [Maintaining this reference](#maintaining-this-reference)
- [Source inventory](#source-inventory)

## Running RCA and data contracts

From the repository root, install the [dependencies](../archive/requirements.txt) with Python 3.11 or later. The command-line tool lives in [`rca/__main__.py`](../archive/rca/__main__.py) and its `main()` function dispatches training and prediction.

```sh
python -m pip install -r requirements.txt
python -m rca train observations.npz learned.json --kind categorical --seconds 30
python -m rca predict learned.json inputs.npy probabilities.npy
```

The CLI training archive contains paired arrays named `x_fit`, `y_fit`, `x_score`, `y_score`, `x_validation`, and `y_validation`. Feature rows are integers. The native executor takes a batch of flat rows `(N, D)` or images `(N, H, W)`. It preserves `uint8` inputs and normalizes other supported integer inputs to signed `int32`. The exact learner constrains inputs to `(N, 16)`.

| CLI kind | Python entry point | Targets | Program output |
| --- | --- | --- | --- |
| `bool`, `int` | `rca.learner.learn` | `(N,)` | Boolean or integer values |
| `seq` | `rca.learner.learn` | `(N, 16)` | Integer sequences |
| `boolean` | `rca.approximate.learn_approx` | `(N,)`, converted to Boolean | Boolean values |
| `mse`, `mae` | `rca.approximate.learn_approx` | Finite scalar targets `(N,)` | Real values |
| `categorical` | `rca.approximate.learn_approx` | `(N, K)` nonnegative probability rows summing to one, with `K ≥ 2` | Score vectors internally and probability vectors through prediction |

An approximate Python call takes aligned tuples in the order **fit, comparative, validation, optional promotion**. With three splits, the learner divides the scoring set into comparative and promotion observations using a seeded permutation, with roughly two thirds assigned to comparison. With four splits, the caller supplies both explicitly. An external test split belongs to the benchmark or caller. The CLI flag `--library` loads transferable definitions and abstractions from JSON. Prediction loads the `program` field or an indexed entry selected with `--definition`.

### Python training and continuation

Each call receives its own wall and optional process-CPU allowance. The session retains cumulative time and search state. This example assumes `xs`, `ys`, and `new_inputs` are already prepared.

```python
from rca.approximate import LearningSession, learn_approx
from rca.native import compile_native

session = LearningSession()
options = dict(task="categorical", seed=59, name="digits", seconds=120, cpu_seconds=15)
result = learn_approx(xs, ys, session=session, **options)
probabilities = compile_native(result["program"]).predict(new_inputs)

session.save("learning.pkl")
restored = LearningSession.load("learning.pkl")
continued = learn_approx(xs, ys, session=restored, **options)
```

`result["program"]` is the selected `Expr`. `metrics["score"]` records its promotion-set metrics. The report includes validation metrics, checkpoint history, accepted edit records, candidate and coverage counters, timed phases, library and abstraction snapshots, and the termination condition. Checkpoint callbacks receive `(record, session)`. `checkpoints` specifies cumulative CPU times. Fixed-work replay uses `work_units` instead of timed checkpoints and assigns logical times to agenda services. For comparable timings, benchmarks can warm the shared kernels separately and pass an explicit `started=(wall_start, cpu_start)`.

## Executable programs

### Representation

[`representation.py`](../archive/rca/representation.py) defines the immutable `Expr(op, args)`. The constructor checks arity, expression and literal roles, widths, and operator-specific constraints. It derives `kind`, `width`, and `units`. Equality and hashing identify structural syntax. The same expression can appear in more than one position in a program. `subterms()` enumerates distinct nodes, while `replace()` rebuilds the ancestors of one path. `units` is a structural description measure and can include repeated occurrences and literals.

- Inputs include a sequence value, scalar reads and rectangular image sums. Images enter as pixel values, and `rect` sums the half-open region defined by its four integer coordinates.
- Arithmetic, Boolean operations, and reductions can supply operands. `key` turns ordered edges into bin indices, and `pair_key` combines two such indices. `lookup` maps the key to a scalar or vector row and carries a fallback value.
- `choose` uses a Boolean predicate to select between matching typed branches. `combine` adds two matching numeric or score-producing expressions. Within the scalar numerical family, `affine` stores an operand, slope and intercept.
- `to_data()` and `from_data()` convert between expressions and portable nested operator lists. JSON stores a tree, so it can repeat shared subexpressions.

```python
import numpy as np
from rca.representation import evaluate, from_data, term, to_data

pixel = term("at", 0)
gate = term("threshold", pixel, 127.0)
root = term("choose", gate, term("scores", (2.0, -2.0)), term("scores", (-2.0, 2.0)))

assert from_data(to_data(root)) == root
x = np.array([[30], [220]], dtype=np.uint8)
np.testing.assert_array_equal(evaluate(root, x), [[2.0, -2.0], [-2.0, 2.0]])
```

### Evaluation and native lowering

`evaluate()` is the NumPy reference evaluator. It can share cached subexpressions on aligned rows and route branch evaluation by mask. `forward()` implements the underlying operator semantics. `compile_program()` exposes the reference evaluation interface, and `inputs()` normalizes and validates batches for the exact sequence learner.

[`native.py`](../archive/rca/native.py) lowers an `Expr` through `compile_native()` and the `Lower` builder. A plan has integer instructions, register widths, a shared numerical constant pool, one result register, and input bounds. Structurally equal subexpressions can share a register. `Lower.conditional()` emits jumps and merges branch availability so a value computed only on one branch is not assumed to exist on the other. The Numba `_execute()` loop executes a plan per observation and takes the selected branch. Multiple programs reuse the compiled executor.

- `NativeProgram.run(x)` returns raw typed outputs, including logits from a score program.
- `run(x, profile=True)` adds a calibrated mean inference-cost estimate. Use elapsed timing to measure latency.
- `NativeProgram.predict(x)` applies native softmax to a score-producing root.
- `NativeProgram.size_bytes` counts instruction, constant-pool and width arrays plus fixed plan metadata. JSON file size and `Expr.units` measure different things.
- `warmup()` prepares generic executor signatures. `set_operation_costs()` installs the cost calibration. Profiled cache entries are sensitive to calibration.

## Statistical learning

### What Replace, Compose and Abstract do

| Operation | Implementation |
| --- | --- |
| Replace | Fit a constant, replace a subtree or lookup key, refit an existing table, or fit a smaller reconstruction. The candidate must preserve the site's executable type and width. |
| Compose | Bind independently typed operands. Add a fitted correction, form a paired lookup key, construct an affine product or a conditional with separately fitted branches. |
| Abstract | Observe selected computations and infer reusable templates with typed holes and relationships such as repeated literals or column offsets. Future construction can instantiate the templates. |

`learn_approx()` validates the data and options, then creates or restores an `ApproximateSearch`. `run()` drives one developing program. The search evaluates one local edit at a time, and it keeps the promotion-protected program and the validation-selected result as separate state. The `population` argument is a legacy compatibility parameter. The current path supports `development="greedy"` and performs no population search.

```mermaid
flowchart TD
    A["learn_approx: validate data, create or rebind session"] --> B["run: initialize or restore revisions"]
    B --> C["refresh opportunities and select an agenda service"]
    C --> D["choose site and bind candidate moves"]
    D --> E["fit and deduplicate candidates on pilot rows"]
    E --> F["refine shortlisted candidates"]
    F --> G["compare frozen edited roots against current root"]
    G --> H["best improving edit becomes developing revision"]
    H --> I["queued native promotion on separate observations"]
    I --> J["checkpoint selects among protected roots by validation"]
    H --> K["observe witnesses and consolidate structure"]
    G --> C
    K --> C
    J --> C
```

### 1. Allocate work and choose a requirement

`ApproximateSearch.refresh()` keeps ordinary construction active, enables priority construction where configured, and discovers consolidation opportunities when the developing root changes. `Agenda.choose()` scores pending opportunities by smoothed gain per CPU time and time spent waiting. The run loop reserves one ordinary selection in every four ticks when the ordinary entry is present. Within ordinary services, three out of each four start at the root. Other development services can call `site()`, which samples eligible locations by routed pilot loss, location weight and prior attempts. Branch edits and predicate edits use the same evolving program context.

A `Site` names a path and its role, such as prediction, additive contribution, conditional predicate, lookup key, or operand. A `Move` combines a fitting method with proposed source expressions, an optional guard or bin count, and an optional consolidation plan. `LocalRequirement` determines which fitting rows reach the site and what the rest of the program contributes. At an addend it can subtract the surrounding contribution. At a gate it computes per-row losses for both branches. At a lookup key it evaluates replacement keys against the current table and its fallback.

### 2. Generate ordinary and priority candidates

`Frontier.moves()` selects typed forms for the site and emits a bounded batch. `cartesian_at()` resolves a rank into operand indices by expanding the maximum-coordinate shell of a Cartesian product. Stable cursors make this work reusable across services. `expression()` decodes rank-indexed atoms or nested expressions. `_next()` interleaves the grammar stream with a stream for named expressions and templates. A named symbol retains a separate binding position. Invalid or exhausted recipe slots still account for work, so a service cannot stall while waiting for a legal candidate. `take_gates()` advances its own cursor over learned-operand comparisons alongside primitive gate forms. Fitted tables and score vectors enter through contextual fitting rather than unconstrained enumeration of real-valued constants.

Priority construction can propose raw reads, image rectangles, direct fits, and indexed library activations. Where enabled for flat input, it also invokes docking. `docking.match()` ranks the observed behavior of possible operands given a known argument, using an operator pullback where useful and forward evaluation otherwise. Conditional docking can assess different sources for the true and false branches by fitting their sufficient statistics under the same gate. `ordinary_only=True` removes the priority service, while preserving ordinary forms, fitters, and verification.

The ordinary frontier and the bounded heuristic operand views serve different purposes. A missed priority nomination can still be reached by continued ordinary construction. A short budget can end long before a useful pair is tried. A template's registration also does not imply that every combination of template instances is materialized immediately.

### 3. Fit on aligned observations

`WorkingSample` supplies seeded prefixes of fitting rows and periodically rotates them. A `Partition` owns the observations and the bounded cache of expression values for those observations. A `SemanticSignature` combines structural identity, an ordered observation scope and observed values. The same fingerprint in one pilot context supports local shortlist deduplication. Each comparison block maintains its own cache so reuse does not align observations by length alone. It establishes no equality on unseen observations.

`screen()` fits moves on up to 512 rows and keeps up to three candidates ranked by local quality plus a small structural penalty. The best representative of a pilot behavior can take the shortlist slot. `refine()` may refit on up to 2,048 and 8,192 observations, using larger prefixes only when warranted. It can reuse affine moments across nested samples and stops when the fitted output stabilizes or the budget runs low. The full-fitting option can instead request all fitting rows at refinement. The fitted expression is frozen before comparative evaluation.

| Candidate form | Main fitting behavior |
| --- | --- |
| Constant or `split` | Fit a task constant, optionally on each side of a learned predicate. This yields a mean for MSE, a median for MAE, a Boolean majority, or a log class prior. |
| `table`, `extend`, `refit`, `key` | Build quantile keys or join two keys. Estimate grouped class distributions, fit numeric rows, or add a grouped correction. Existing key replacements must fit the lookup's table capacity. |
| `predicate`, `specialize`, `conditional` | Use branch-specific losses or statistical targets to fit a gate. For conditional corrections, fit gated tables using a shared source or independently bound sources. |
| `affine`, `affine_extend`, `affine_joint` | Fit a slope and intercept, a residual correction, or a small joint least-squares problem. |
| `affine_product`, `affine_gate`, `affine_branches` | Fit a multiplication with an affine operand or estimate branch-local affine models against the relevant scalar requirement. |
| `consolidate` | Apply a structural rewrite or fit a replacement to a group of computations while preserving the enclosing program context. |

For categorical corrections, grouped kernels accumulate `q - p` and a diagonal curvature term based on current probabilities. A damped grouped Newton update yields a candidate vector for each sufficiently supported group. The complete program still has to pass paired comparison. The executable carries fitted values in score vectors and lookup tables.

### 4. Compare, promote and select

The deployed objective is

```text
mean predictive loss + 0.02 * deployed_bytes / 65,536 + 0.002 * estimated_inference_us
```

`compare()` replaces the target subtree, lowers or reuses native plans, and gives `paired_compare()` candidate-minus-current predictive loss on the same observations, with cost differences added. Negative differences favor the candidate. For a patch that changes predictions only on rows selected by a predicate, the predictive term is the mean of the masked per-row loss differences. RCA uses the same paired comparison for arbitrary substitutions, including changes to a gate or lookup key. It measures cost on the whole candidate program, where conditional routing and shared operands can change how much work executes. The default reject-only policy can reject clearly worse edits at intermediate looks and reads the full pool for edits that survive comparison. `full` and `two_sided` are alternate comparative policies. The separate `promote()` service still runs full native measurement on the independent promotion split and requires an objective improvement over the previous protected program. Validation selects from protected checkpoints.

`Partition.measure()` can replay eligible static paths in AST operation order, reuse the native baseline, and estimate static cost directly. Dynamic paths, unsupported inputs and inconclusive cost plans fall back to native execution. `Partition.changed()` also exposes an algebraic update used in diagnostics. Accepted roots reset pilot predictions in their actual operation order so floating-point reassociation in the algebraic delta does not change their cached predictions.

### 5. Consolidate, abstract and save

`consolidation.opportunities()` inspects additive islands and can identify same-guard, same-key or shared-dependency groups. `plans()` proposes exact forms such as guard factoring and lookup merging and approximate behavioral reconstruction. `semantic_plans()` can find complementary numeric operands. The proposal goes through the normal fit and comparison path. Deployed size improves only when the new plan actually verifies and is selected.

`observe()` records accepted edits and their source provenance. `generalize()` sends bounded witness batches to `Vocabulary.observe()`. The vocabulary groups related witnesses, attempts typed structural and relational generalizations, and retains a bounded set of templates. `Template` preserves a prototype, hole locations, witness support and formulas for parameter relations. `TemplateBinding` builds a partial binding and lowers a complete one. The library indexes bound programs, subexpressions and templates. Selection proposes compatible resources, completion supplies operands, and feedback credits evaluated or successful uses.

`LearningSession.save()` atomically replaces a local pickle with a versioned checkpoint. It retains revisions, library, sampler and random state, agenda entries, ordinary cursors, pending work and bookkeeping. It omits input arrays and disposable execution caches. `load()` accepts trusted local checkpoints. To resume, call `learn_approx()` again with the same configuration and observation content. The fitting split can append rows to the exact previous prefix. Other partitions must remain identical. `rebind()` rebuilds caches, and an append refreshes fitting and validation-selection state while retaining the frontier and protected program. `rollback()` restores the protected executable as the developing root.

## Exact synthesis

[`learner.py`](../archive/rca/learner.py) implements a separate algorithm for exact Boolean, integer and sequence tasks. It shares expression semantics and transfer storage with statistical RCA. Its Python API is `learn(x, targets, kinds, library, config=...)`. `targets` contains one three-split tuple per goal, and concurrent goals must share an output type. It returns per-goal records and a run-cost record.

1. `Search.run()` reevaluates compatible library terms, initializes primitive atoms, and populates a bounded `Bank` indexed by observed behavior. Booleans use packed bit signatures. Integer and sequence arrays use byte signatures.
2. `exact_goal()` uses direct signatures and operator-local requirements to find partners. `grid()` generates batches of simple expressions. `masked()` considers routed requirements, and `pairs()` explores additional compositions. `packed_pairs()` accelerates supported Boolean matching. `Config` controls the deadline, bank size, semantic representatives and expression limits.
3. `verify()` first checks the fitting match and evaluates structural-scoring and validation splits. A verified exact solution agrees on all three. `fallback()` considers approximate candidates within the bounded exact search when a goal remains open.
4. `Search.run()` retains verified exact discoveries for transfer when a task name was provided. `learn_approx()` in this module is a lazy forwarding wrapper to the statistical learner.

## Module responsibilities

### Search and hypothesis formation

| Script | Main functions and classes |
| --- | --- |
| [`rca/__init__.py`](../archive/rca/__init__.py) | Declares the package. The callable entry points live in their respective modules. |
| [`rca/__main__.py`](../archive/rca/__main__.py) | `main()` parses commands, reads NumPy arrays and optional transfer JSON, selects the learner, writes its report, and dispatches native prediction. |
| [`rca/learner.py`](../archive/rca/learner.py) | `learn()` creates a bounded `Search` for exact goals. `Bank.add()` manages representation aliases and memory. `Search.atoms()`, `grid()`, `exact_goal()`, `masked()`, `packed_pairs()`, and `pairs()` generate or find candidates. `verify()` and `fallback()` determine which candidates can return. |
| [`rca/approximate.py`](../archive/rca/approximate.py) | `learn_approx()` validates, starts and resumes training. `SearchBudget` supervises CPU, wall time and peak RSS. `ApproximateSearch` handles candidate scheduling, fit and comparison, protected promotion, consolidation, abstraction, checkpoints and reporting. `objective()`, `metrics()`, and `measured_metrics()` centralize scoring. |
| [`rca/agenda.py`](../archive/rca/agenda.py) | `Opportunity` stores a keyed service and its revision, gain, cost and wait state. `Agenda.add()` maintains service identity, `choose()` ranks eligible work, `finish()` records its result, and `summary()` exports the trace. |
| [`rca/frontier.py`](../archive/rca/frontier.py) | `cartesian_at()` un-ranks finite or open operand domains. `Recipe.build()` constructs a compatible node and `Form.move()` instantiates an edit recipe. `Frontier.expression()`, `moves()`, and `take_gates()` serve ordinary work. `remember()` and `add_template()` extend the symbol space. |
| [`rca/construction.py`](../archive/rca/construction.py) | `Argument.accepts()` checks a slot. `Hypothesis.start()`, `bind()`, `move()`, and `complete()` describe typed completion against a requirement. `informative_pullback()` tests whether backward fitting simplifies the problem. `Construction.record()` and `mathematical_arguments()` account for family activity and fitted arguments. |
| [`rca/operands.py`](../archive/rca/operands.py) | `Operands.remember()` stores executable operands and optional origins in a bounded pool. `sample()` offers rotated and optionally ranked candidates. `provenance()` traces an expression's stored sources. |
| [`rca/docking.py`](../archive/rca/docking.py) | `match()` ranks candidates against one bound operator input. `moves()` dispatches numerical, Boolean, lookup-key and conditional completions. `State.advance()` preserves the visit count per family. The helper kernels form branch masks and assess candidate sources using affine statistics. |

### Context, fitting, evidence and execution

| Script | Main functions and classes |
| --- | --- |
| [`rca/context.py`](../archive/rca/context.py) | `Site` and `Move` describe an edit. `LocalRequirement` builds the routed target and evaluates a substitution in context. `predicate()` and `key()` bind gates and binning. `correction()`, `fit_rows()`, `specialize()`, the affine methods and `fit()` produce executable candidates. `loss_values()` and `fit_constant()` dispatch by task. |
| [`rca/requirements.py`](../archive/rca/requirements.py) | Exact, scalar, Boolean, key, comparison, threshold and routed requirements expose per-observation losses or solving operations. `pullback()` dispatches through the operator registry. `affine_fit()` solves weighted linear fitting, `affine_product_fit()` handles a known multiplier, and `exact_numeric_probes()` and `xor_partner()` support exact search. |
| [`rca/fitting.py`](../archive/rca/fitting.py) | `softmax()` and `categorical_loss()` provide stable score-space calculations. `thresholds()` and `split_threshold()` scan boundaries, `fit_bins()` builds keys, and `frequency()` and `numeric()` fit grouped values. `grouped_newton()`, `grouped_sums()`, `newton_step()`, and `compiled_correction()` handle fast grouped fitting. |
| [`rca/evidence.py`](../archive/rca/evidence.py) | `WorkingSample` manages the fitting prefix and its generation identity. `AffineMoments` and `GroupedMoments` merge sufficient statistics. `paired_compare()` performs staged empirical comparison. `controlled_compare()` provides a separate bounded-loss test for predeclared looks and its stated sampling assumptions. |
| [`rca/incremental.py`](../archive/rca/incremental.py) | `ObservationScope` and `SemanticSignature` track row alignment and observed behavior. `Partition` caches current and subexpression values, supports routed row views, and profiles reference and candidate programs. `measure()` chooses static replay or native fallback. `report()` exposes cache and fallback counters. |
| [`rca/representation.py`](../archive/rca/representation.py) | `Expr` validates syntax. `term()`, `replace()`, `bind()`, and `subterms()` build and traverse programs. `to_data()` and `from_data()` serialize them. `forward()` and `evaluate()` give the reference semantics, including routed conditionals. |
| [`rca/native.py`](../archive/rca/native.py) | `compile_native()` lowers expressions through `Lower`. `_execute()` interprets the register plan with Numba. `NativeProgram.run()` and `predict()` expose native values and probabilities. `set_operation_costs()` and `warmup()` handle timing calibration and shared kernel setup. |

### Reuse, organization and continuation

| Script | Main functions and classes |
| --- | --- |
| [`rca/consolidation.py`](../archive/rca/consolidation.py) | `opportunities()` identifies scoped groups. `normalize()` simplifies exact identities. `plans()` and `semantic_plans()` propose factoring, merging or behavior-matched reconstruction. `fit()` installs a candidate into the appropriate group slots. `proposals()` is a helper for diagnostics and direct experiments. |
| [`rca/abstraction.py`](../archive/rca/abstraction.py) | `canonical()`, `normalize_witness()`, `shape()`, and `literal_slots()` describe term structure. `generalize()` infers supported argument relations from evidence. `Template.instantiate()` and `TemplateBinding.lower()` construct executable terms. `Vocabulary.observe()` groups witnesses and `add()` accepts or updates a bounded template. |
| [`rca/library.py`](../archive/rca/library.py) | `Library.retain()` records executable programs and their parts. `select()` applies structural compatibility and retrieves indexed candidates. `complete()` supplies bindings, pilot-scores possible activations, and records origins. `feedback()` updates contextual experience. `snapshot()` and `restore()` move the transferable language between runs. |
| [`rca/session.py`](../archive/rca/session.py) | `partition_keys()` fingerprints shape, dtype and content. `LearningSession.save()` and `load()` preserve or restore search state. `rollback()` delegates to the search's protected-revision rollback. |

## Benchmark scripts

Benchmark code supplies observations, exercise modes, and reproducible evidence around the engine. The active v8.5 benchmark runners cover the following.

| Script | Purpose |
| --- | --- |
| [`benchmarks/v85/coverage_prefix.py`](../archive/benchmarks/v85/coverage_prefix.py) | Compares lazy enumeration with independent finite typed prefixes. |
| [`benchmarks/v85/coverage.py`](../archive/benchmarks/v85/coverage.py) | Replays a late-gate construction case and compares finite interaction coverage under different orderings. |
| [`benchmarks/v85/reference.py`](../archive/benchmarks/v85/reference.py) | Reduces archived and replayed v8.2 measurements to comparable coverage records. |
| [`benchmarks/v85/interactions.py`](../archive/benchmarks/v85/interactions.py) | Tests the complete approximate learner on wider pure-interaction inputs. |
| [`benchmarks/v85/acquisition.py`](../archive/benchmarks/v85/acquisition.py) | Trains acquisition and transfer arms, freezes artifacts, evaluates them, and records where useful compositions progress or fail. |
| [`benchmarks/v85/acquisition_curves.py`](../archive/benchmarks/v85/acquisition_curves.py) | Plots frozen validation curves for transfer arms. |
| [`benchmarks/v85/consolidation.py`](../archive/benchmarks/v85/consolidation.py) | Repeats the shared-guard comparison and reconstructs intermediate accepted rewrites for retrospective metrics. |
| [`benchmarks/v85/continuation.py`](../archive/benchmarks/v85/continuation.py) | Runs chronological CPU checkpoints, compares split and uninterrupted fixed-work execution across processes, and tests fitting-row append. |
| [`benchmarks/v85/mnist.py`](../archive/benchmarks/v85/mnist.py) | Trains one continuous raw MNIST trajectory, writes checkpoint executables, languages, sessions and checksums, then runs official test scoring and plots after freeze. |

[`benchmarks/records.py`](../archive/benchmarks/records.py) handles atomic JSON writes, checksum and gzip-aware reads, and environment metadata. [The shared MNIST tools](../archive/benchmarks/mnist/README.md) implement IDX decoding and independent splits in `data.py`, metrics and latency in `evaluate.py`, cooperative limits in `runtime.py`, and the distillation-only MLP in `teacher.py`. The MLP appears in historical teacher-supervised experiments. The direct learner sees raw inputs and labels. [The shared synthetic tools](../archive/benchmarks/README.md) define tasks and splits in `protocol.py`, freeze and score runs in `bench.py`, and provide profiling, transfer and analysis commands in `diagnostics.py`, `transfer.py`, and `analyze.py`.

The older experiment folders document particular research versions. Some of their harnesses require their frozen source snapshots. The current [benchmark commands](../archive/benchmarks/v85/README.md) and [historical documentation index](README.md) explain which version to use. The inventory includes those scripts for source navigation. The [synthetic reproduction wrapper](../archive/benchmarks/reproduce.sh) runs historical panels, an `ablation()` helper, transfer and diagnostic profiles. The [MNIST reproduction wrapper](../archive/benchmarks/mnist/reproduce.sh) runs the older training stages, retrospective evaluation and plotting in sequence.

## Maintaining this reference

Update the architecture prose when behavior or contracts change. From the workspace root, refresh the source inventory after changing the archived code. The updater parses Python source without importing or running the learner or the benchmarks. It records signatures, line locations, source docstrings, and per-file fingerprints. The checker detects code changes even when signatures stay the same. Explanatory prose still needs a human review after a behavior change.

```sh
python docs/update_implementation_reference.py
python docs/update_implementation_reference.py --check
```

## Source inventory

Generated from the working tree. Expand the benchmark groups to inspect their complete function and method lists. The code links point to the archived source tree.

<!-- BEGIN GENERATED SOURCE INVENTORY -->

### Learner, execution and language

#### [`archive/rca/__init__.py`](../archive/rca/__init__.py)

Source fingerprint `4051ce2ac000`.

CPU-native learning of typed executable programs.

This module declares no functions or classes.

#### [`archive/rca/__main__.py`](../archive/rca/__main__.py)

Source fingerprint `262a64c51b81`.

Train the standalone RCA engine or execute its JSON output.

| Declaration | Source | Summary |
| --- | --- | --- |
| `main()` | [L14](../archive/rca/__main__.py#L14) |  |

#### [`archive/rca/abstraction.py`](../archive/rca/abstraction.py)

Source fingerprint `38405177a8a5`.

Typed structural and relational templates derived from verified discoveries.

| Declaration | Source | Summary |
| --- | --- | --- |
| `roles(node)` | [L15](../archive/rca/abstraction.py#L15) |  |
| `_key(node)` | [L19](../archive/rca/abstraction.py#L19) |  |
| `canonical(node)` | [L24](../archive/rca/abstraction.py#L24) | Order operands only for established commutative integer and Boolean operations. |
| `normalize_witness(node)` | [L33](../archive/rca/abstraction.py#L33) | Use exact aliases under RCA's signed-int32 and float64 semantics. |
| `literal_role(node, position)` | [L46](../archive/rca/abstraction.py#L46) |  |
| `shape(node, holes=(), path=())` | [L52](../archive/rca/abstraction.py#L52) | Return a typed skeleton while leaving fitted statistical objects opaque. |
| `literal_slots(node, holes=(), path=())` | [L72](../archive/rca/abstraction.py#L72) |  |
| `literals(node)` | [L81](../archive/rca/abstraction.py#L81) |  |
| `operation_count(node, holes=(), path=())` | [L85](../archive/rca/abstraction.py#L85) |  |
| `_at_path(node, path)` | [L92](../archive/rca/abstraction.py#L92) |  |
| `_encode_support(row)` | [L98](../archive/rca/abstraction.py#L98) |  |
| `_decode_support(row)` | [L102](../archive/rca/abstraction.py#L102) |  |
| `class Template` | [L107](../archive/rca/abstraction.py#L107) |  |
| `@property Template.identity(self)` | [L123](../archive/rca/abstraction.py#L123) |  |
| `@property Template.literal_dimensions(self)` | [L128](../archive/rca/abstraction.py#L128) |  |
| `@property Template.dimensions(self)` | [L132](../archive/rca/abstraction.py#L132) |  |
| `@property Template.hole_slots(self)` | [L136](../archive/rca/abstraction.py#L136) |  |
| `@property Template.parameter_types(self)` | [L140](../archive/rca/abstraction.py#L140) |  |
| `@property Template.independent_literals(self)` | [L152](../archive/rca/abstraction.py#L152) |  |
| `@property Template.arguments_eliminated(self)` | [L156](../archive/rca/abstraction.py#L156) |  |
| `Template.arguments(self, example)` | [L159](../archive/rca/abstraction.py#L159) |  |
| `Template.instantiate(self, arguments)` | [L166](../archive/rca/abstraction.py#L166) |  |
| `Template.instantiate.build(node, path)` | [L173](../archive/rca/abstraction.py#L173) |  |
| `Template.bind(self, arguments=())` | [L196](../archive/rca/abstraction.py#L196) | Bind first-order arguments by slot, leaving other typed slots unresolved. |
| `Template.record(self)` | [L200](../archive/rca/abstraction.py#L200) |  |
| `@classmethod Template.restore(cls, record)` | [L215](../archive/rca/abstraction.py#L215) |  |
| `class TemplateBinding` | [L226](../archive/rca/abstraction.py#L226) |  |
| `@property TemplateBinding.unresolved(self)` | [L231](../archive/rca/abstraction.py#L231) |  |
| `TemplateBinding.bind(self, arguments)` | [L236](../archive/rca/abstraction.py#L236) |  |
| `TemplateBinding.lower(self)` | [L255](../archive/rca/abstraction.py#L255) |  |
| `generalize(examples, origins, *, holes=(), sources=())` | [L261](../archive/rca/abstraction.py#L261) | Anti-unify typed syntax and infer integer equality or constant offsets. |
| `class Witness` | [L322](../archive/rca/abstraction.py#L322) |  |
| `Witness.record(self)` | [L329](../archive/rca/abstraction.py#L329) |  |
| `_independent(nodes, group)` | [L334](../archive/rca/abstraction.py#L334) |  |
| `_relation_groups(examples, holes)` | [L341](../archive/rca/abstraction.py#L341) | Index exact literal relations present in a small witness neighborhood. |
| `_repeated_holes(node)` | [L357](../archive/rca/abstraction.py#L357) |  |
| `class Vocabulary` | [L371](../archive/rca/abstraction.py#L371) | Bounded witness groups and provisionally useful construction templates. |
| `Vocabulary.__init__(self, capacity=12, *, subgroup=True, normalize=True)` | [L374](../archive/rca/abstraction.py#L374) |  |
| `Vocabulary.add(self, template)` | [L384](../archive/rca/abstraction.py#L384) |  |
| `Vocabulary.observe(self, nodes, task, *, source='accepted', investigation=None, lineage=None)` | [L419](../archive/rca/abstraction.py#L419) |  |
| `Vocabulary._observe(self, node, witness, holes)` | [L452](../archive/rca/abstraction.py#L452) |  |
| `Vocabulary.snapshot(self)` | [L497](../archive/rca/abstraction.py#L497) |  |
| `Vocabulary.restore(self, records)` | [L500](../archive/rca/abstraction.py#L500) |  |

#### [`archive/rca/agenda.py`](../archive/rca/agenda.py)

Source fingerprint `d916dbabf674`.

One process-CPU priority queue for bounded developmental investigations.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Opportunity` | [L9](../archive/rca/agenda.py#L9) |  |
| `class Agenda` | [L22](../archive/rca/agenda.py#L22) | Stable keys retain service history independently of contextual revisions. |
| `Agenda.__init__(self, capacity=48)` | [L25](../archive/rca/agenda.py#L25) |  |
| `Agenda.add(self, key, kind, target, now, *, revision=None, expected=None)` | [L35](../archive/rca/agenda.py#L35) |  |
| `Agenda.remove(self, key)` | [L57](../archive/rca/agenda.py#L57) |  |
| `Agenda.choose(self, now)` | [L63](../archive/rca/agenda.py#L63) |  |
| `Agenda.choose.priority(item)` | [L70](../archive/rca/agenda.py#L70) |  |
| `Agenda.finish(self, item, started, ended, gain=0.0, status='promising', *, credit=0.0)` | [L76](../archive/rca/agenda.py#L76) |  |
| `Agenda.credit(self, key, gain)` | [L101](../archive/rca/agenda.py#L101) |  |
| `Agenda.summary(self)` | [L106](../archive/rca/agenda.py#L106) |  |

#### [`archive/rca/approximate.py`](../archive/rca/approximate.py)

Source fingerprint `46f8a4bb7a50`.

Objective-verified local optimization of executable programs.

| Declaration | Source | Summary |
| --- | --- | --- |
| `warmup()` | [L33](../archive/rca/approximate.py#L33) | Compile task-independent kernels before starting a timed experiment. |
| `peak_rss()` | [L45](../archive/rca/approximate.py#L45) |  |
| `objective(loss, size_bytes, estimated_us)` | [L49](../archive/rca/approximate.py#L49) |  |
| `metrics(program, x, y, task)` | [L53](../archive/rca/approximate.py#L53) |  |
| `measured_metrics(outputs, y, task, size_bytes, estimated_us)` | [L59](../archive/rca/approximate.py#L59) |  |
| `class SearchBudget` | [L72](../archive/rca/approximate.py#L72) |  |
| `SearchBudget.__init__(self, seconds, started=None, cpu_seconds=None)` | [L73](../archive/rca/approximate.py#L73) |  |
| `SearchBudget.elapsed(self)` | [L78](../archive/rca/approximate.py#L78) |  |
| `SearchBudget.cpu_elapsed(self)` | [L81](../archive/rca/approximate.py#L81) |  |
| `@property SearchBudget.fraction(self)` | [L85](../archive/rca/approximate.py#L85) |  |
| `SearchBudget.available(self, reserve=0.06)` | [L88](../archive/rca/approximate.py#L88) |  |
| `@property SearchBudget.termination(self)` | [L93](../archive/rca/approximate.py#L93) |  |
| `SearchBudget.phase(self, name)` | [L100](../archive/rca/approximate.py#L100) |  |
| `class Proposal` | [L110](../archive/rca/approximate.py#L110) |  |
| `class Revision` | [L120](../archive/rca/approximate.py#L120) |  |
| `class ApproximateSearch` | [L126](../archive/rca/approximate.py#L126) |  |
| `ApproximateSearch.__init__(self, x, y, library, task, seed, budget, name, *, conditional=True, abstract=True, compiled=True, consolidation_enabled=True, inversion=True, retrieval='selective', initial_program=None, consolidation_only=False, verification='reject', fit_full=False, consolidation_scope='global', docking=True, reuse_evidence=True, ordinary_only=False, deterministic=False)` | [L127](../archive/rca/approximate.py#L127) |  |
| `ApproximateSearch.__getstate__(self)` | [L184](../archive/rca/approximate.py#L184) |  |
| `ApproximateSearch.rebind(self, x, y, budget, *, appended)` | [L192](../archive/rca/approximate.py#L192) |  |
| `ApproximateSearch.assign_scoring(self, order)` | [L214](../archive/rca/approximate.py#L214) |  |
| `ApproximateSearch.clock(self)` | [L229](../archive/rca/approximate.py#L229) |  |
| `ApproximateSearch.cpu(self)` | [L232](../archive/rca/approximate.py#L232) |  |
| `ApproximateSearch.wall(self)` | [L235](../archive/rca/approximate.py#L235) |  |
| `ApproximateSearch.read(self)` | [L238](../archive/rca/approximate.py#L238) |  |
| `ApproximateSearch.rectangle(self, parent=None)` | [L246](../archive/rca/approximate.py#L246) |  |
| `ApproximateSearch.sync_language(self)` | [L259](../archive/rca/approximate.py#L259) |  |
| `@staticmethod ApproximateSearch.move_operands(move)` | [L275](../archive/rca/approximate.py#L275) |  |
| `ApproximateSearch.feedback(self, context, move, stage, gain=0.0, cpu=0.0)` | [L279](../archive/rca/approximate.py#L279) |  |
| `ApproximateSearch.materialize(self, context)` | [L284](../archive/rca/approximate.py#L284) |  |
| `ApproximateSearch.priority(self, site, context, limit)` | [L310](../archive/rca/approximate.py#L310) | Investigate compact semantic shortcuts alongside ordinary construction. |
| `ApproximateSearch.site(self, root)` | [L371](../archive/rca/approximate.py#L371) |  |
| `ApproximateSearch.fit_partition(self, size)` | [L404](../archive/rca/approximate.py#L404) |  |
| `ApproximateSearch.rotate(self)` | [L415](../archive/rca/approximate.py#L415) |  |
| `ApproximateSearch.context(self, site, root, size)` | [L424](../archive/rca/approximate.py#L424) |  |
| `ApproximateSearch.screen(self, member, site, item)` | [L440](../archive/rca/approximate.py#L440) |  |
| `ApproximateSearch.refine(self, context, move, expression, *, promising)` | [L525](../archive/rca/approximate.py#L525) |  |
| `ApproximateSearch.comparison_partition(self, block)` | [L574](../archive/rca/approximate.py#L574) |  |
| `ApproximateSearch.compare(self, member, site, move, expression)` | [L580](../archive/rca/approximate.py#L580) |  |
| `ApproximateSearch.compare.block_values(block)` | [L592](../archive/rca/approximate.py#L592) |  |
| `ApproximateSearch.plan(self, root)` | [L634](../archive/rca/approximate.py#L634) |  |
| `ApproximateSearch.complete(self, root, split)` | [L646](../archive/rca/approximate.py#L646) |  |
| `ApproximateSearch.promotion_metrics(self, root)` | [L652](../archive/rca/approximate.py#L652) |  |
| `ApproximateSearch.refresh(self, now)` | [L661](../archive/rca/approximate.py#L661) |  |
| `ApproximateSearch.reconstructions(self, site, context)` | [L682](../archive/rca/approximate.py#L682) |  |
| `ApproximateSearch.queue_promotion(self)` | [L706](../archive/rca/approximate.py#L706) |  |
| `ApproximateSearch.promote(self)` | [L711](../archive/rca/approximate.py#L711) |  |
| `ApproximateSearch.observe(self, member, child, site, proposal, item)` | [L734](../archive/rca/approximate.py#L734) |  |
| `ApproximateSearch.generalize(self)` | [L792](../archive/rca/approximate.py#L792) |  |
| `ApproximateSearch.rollback(self)` | [L800](../archive/rca/approximate.py#L800) |  |
| `ApproximateSearch.coverage(self)` | [L806](../archive/rca/approximate.py#L806) |  |
| `ApproximateSearch.checkpoint(self, scheduled, on_checkpoint=None, *, emit=True)` | [L813](../archive/rca/approximate.py#L813) |  |
| `ApproximateSearch.timings(self)` | [L838](../archive/rca/approximate.py#L838) |  |
| `ApproximateSearch.develop(self, member, site, item)` | [L843](../archive/rca/approximate.py#L843) |  |
| `ApproximateSearch.investigate(self, item)` | [L875](../archive/rca/approximate.py#L875) |  |
| `ApproximateSearch.knowledge_report(self, returned)` | [L905](../archive/rca/approximate.py#L905) |  |
| `ApproximateSearch.run(self, *, work_units=None, checkpoints=(), callback=None)` | [L918](../archive/rca/approximate.py#L918) |  |
| `learn_approx(x_splits, y_splits, library=None, *, task='categorical', seconds=30.0, cpu_seconds=None, seed=59, started=None, name=None, conditional=True, abstract=True, compiled=True, consolidation=True, inversion=True, retrieval='selective', initial_program=None, consolidation_only=False, population=4, development='greedy', verification='reject', evidence_policy=None, consolidation_scope='global', docking=True, reuse_evidence=True, ordinary_only=False, session=None, work_units=None, checkpoints=(), on_checkpoint=None)` | [L994](../archive/rca/approximate.py#L994) | Learn on fit, score, validation and optionally explicit promotion arrays. |

#### [`archive/rca/consolidation.py`](../archive/rca/consolidation.py)

Source fingerprint `ac77d9fe8d0f`.

Bounded, requirement-directed rewrites of executable additive regions.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Opportunity` | [L15](../archive/rca/consolidation.py#L15) |  |
| `class Plan` | [L27](../archive/rca/consolidation.py#L27) |  |
| `class Rewrite` | [L35](../archive/rca/consolidation.py#L35) |  |
| `normalize(node)` | [L41](../archive/rca/consolidation.py#L41) | Remove exact local identities, with the input domain held fixed. |
| `_combine(left, right)` | [L64](../archive/rca/consolidation.py#L64) |  |
| `_remap(node, edits, extract=False)` | [L72](../archive/rca/consolidation.py#L72) | Update selected leaf occurrences without visiting unrelated branches. |
| `_leaf_occurrences(node)` | [L85](../archive/rca/consolidation.py#L85) |  |
| `_eligible_dependency(node)` | [L98](../archive/rca/consolidation.py#L98) |  |
| `_bounds(group)` | [L109](../archive/rca/consolidation.py#L109) |  |
| `_base_guard(guard)` | [L113](../archive/rca/consolidation.py#L113) |  |
| `_choice(nodes)` | [L117](../archive/rca/consolidation.py#L117) |  |
| `_priority(op)` | [L128](../archive/rca/consolidation.py#L128) |  |
| `opportunities(root, limit=8, *, scope='global', stats=None)` | [L133](../archive/rca/consolidation.py#L133) | Index complete additive islands within their original routing scope. |
| `_at(node, path)` | [L196](../archive/rca/consolidation.py#L196) |  |
| `_prefix(paths)` | [L202](../archive/rca/consolidation.py#L202) |  |
| `_factor(group, branch)` | [L209](../archive/rca/consolidation.py#L209) |  |
| `_sum(a, b)` | [L215](../archive/rca/consolidation.py#L215) |  |
| `_merge(group)` | [L221](../archive/rca/consolidation.py#L221) |  |
| `_numerical_sources(group, sources)` | [L241](../archive/rca/consolidation.py#L241) |  |
| `plans(opportunity, sources=())` | [L254](../archive/rca/consolidation.py#L254) | Enumerate a bounded set of repeatable fits for one selected requirement. |
| `semantic_plans(opportunity, context, sources, *, directed=True, counters=None)` | [L286](../archive/rca/consolidation.py#L286) | Nominate compact group reconstructions using the same typed matcher. |
| `semantic_plans.calibrated(node)` | [L308](../archive/rca/consolidation.py#L308) |  |
| `_fit_behavior(context, target, source, mask=None, *, small=False)` | [L322](../archive/rca/consolidation.py#L322) |  |
| `_affine(context, source, target, rows=slice(None))` | [L349](../archive/rca/consolidation.py#L349) |  |
| `_prediction_loss(context, predicted)` | [L364](../archive/rca/consolidation.py#L364) |  |
| `_fit_gate(context, plan, target, remainder)` | [L371](../archive/rca/consolidation.py#L371) |  |
| `_fit_gate.branches(guard)` | [L374](../archive/rca/consolidation.py#L374) |  |
| `fit(opportunity, plan, context)` | [L403](../archive/rca/consolidation.py#L403) | Fit a group substitution inside the existing routed requirement. |
| `proposals(opportunity, context, sources=())` | [L436](../archive/rca/consolidation.py#L436) | Fit the small candidate batch and label the equivalence guarantee. |

#### [`archive/rca/construction.py`](../archive/rca/construction.py)

Source fingerprint `9d8c559d09d6`.

Typed hypothesis binding and mathematical completion accounting.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Argument` | [L39](../archive/rca/construction.py#L39) |  |
| `Argument.accepts(self, value)` | [L44](../archive/rca/construction.py#L44) |  |
| `class Hypothesis` | [L54](../archive/rca/construction.py#L54) | One executable form with typed structural slots and a local fitting rule. |
| `@property Hypothesis.unresolved(self)` | [L64](../archive/rca/construction.py#L64) |  |
| `@property Hypothesis.mathematical(self)` | [L69](../archive/rca/construction.py#L69) |  |
| `@classmethod Hypothesis.start(cls, method, requirement, *, arity=1)` | [L73](../archive/rca/construction.py#L73) |  |
| `Hypothesis.bind(self, **values)` | [L92](../archive/rca/construction.py#L92) |  |
| `Hypothesis.move(self, **settings)` | [L106](../archive/rca/construction.py#L106) |  |
| `Hypothesis.complete(self, **settings)` | [L114](../archive/rca/construction.py#L114) |  |
| `family(move)` | [L122](../archive/rca/construction.py#L122) |  |
| `mathematical_arguments(move, result)` | [L126](../archive/rca/construction.py#L126) | Count fitted values in fresh output; fixed reused operands are excluded. |
| `informative_pullback(op, requirement, known, counts, *, operand=0, kind=None)` | [L152](../archive/rca/construction.py#L152) | Request a pullback only if it can turn a structural choice into a smaller fit. |
| `class Construction` | [L169](../archive/rca/construction.py#L169) | Aggregate fitting and verification by typed completion family. |
| `Construction.__init__(self)` | [L172](../archive/rca/construction.py#L172) |  |
| `Construction.record(self, context, move, stage, amount=1)` | [L175](../archive/rca/construction.py#L175) |  |
| `Construction.snapshot(self)` | [L181](../archive/rca/construction.py#L181) |  |

#### [`archive/rca/context.py`](../archive/rca/context.py)

Source fingerprint `83540c72cb9c`.

Local requirements shared by all approximate expression substitutions.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Site` | [L17](../archive/rca/context.py#L17) |  |
| `class Move` | [L28](../archive/rca/context.py#L28) |  |
| `@property Move.transformation(self)` | [L38](../archive/rca/context.py#L38) |  |
| `@property Move.structural(self)` | [L42](../archive/rca/context.py#L42) |  |
| `child_at(node, path)` | [L46](../archive/rca/context.py#L46) |  |
| `loss_values(task, targets, outputs)` | [L52](../archive/rca/context.py#L52) |  |
| `expression_table(key, rows, fallback)` | [L62](../archive/rca/context.py#L62) |  |
| `zero(task, y)` | [L68](../archive/rca/context.py#L68) |  |
| `fit_constant(task, y)` | [L72](../archive/rca/context.py#L72) |  |
| `class LocalRequirement` | [L80](../archive/rca/context.py#L80) |  |
| `LocalRequirement.__init__(self, site, root, x, y, current, task, partition=None, *, exhaustive=False, compiled=True, updates=3)` | [L81](../archive/rca/context.py#L81) |  |
| `@property LocalRequirement.baseline(self)` | [L114](../archive/rca/context.py#L114) |  |
| `@property LocalRequirement.role(self)` | [L120](../archive/rca/context.py#L120) |  |
| `LocalRequirement.scalar_target(self, *, residual=False)` | [L125](../archive/rca/context.py#L125) |  |
| `@property LocalRequirement.probabilities(self)` | [L133](../archive/rca/context.py#L133) |  |
| `LocalRequirement.value(self, node)` | [L138](../archive/rca/context.py#L138) |  |
| `LocalRequirement.signature(self, node)` | [L141](../archive/rca/context.py#L141) |  |
| `LocalRequirement.loss(self, outputs)` | [L144](../archive/rca/context.py#L144) |  |
| `LocalRequirement.quality(self, node)` | [L149](../archive/rca/context.py#L149) |  |
| `LocalRequirement.relevance(self, node, outputs)` | [L166](../archive/rca/context.py#L166) | Cheap pilot evidence for retaining a retrieved executable resource. |
| `LocalRequirement.predicate(self, source, codes=None, invert=False)` | [L190](../archive/rca/context.py#L190) |  |
| `LocalRequirement.key(self, source, bins)` | [L210](../archive/rca/context.py#L210) |  |
| `LocalRequirement.key.compute()` | [L213](../archive/rca/context.py#L213) |  |
| `@staticmethod LocalRequirement.table_values(codes, table, fallback)` | [L233](../archive/rca/context.py#L233) |  |
| `LocalRequirement.add_grouped(self, codes, size, guard=None)` | [L240](../archive/rca/context.py#L240) | Statistics tied to this context and incumbent; cache only small groups. |
| `LocalRequirement.group_mean(self, values, codes, size, gate)` | [L262](../archive/rca/context.py#L262) |  |
| `LocalRequirement.correction(self, table, guard=None)` | [L269](../archive/rca/context.py#L269) |  |
| `LocalRequirement.initial_rows(self, key, codes, size, guard=None, origin=None)` | [L292](../archive/rca/context.py#L292) | Initialize a replacement at the incumbent's fitted behavior. |
| `LocalRequirement.fit_rows(self, key, codes, size, initial, fallback, mask=None)` | [L310](../archive/rca/context.py#L310) | Refine a table against the complete routed prediction. |
| `LocalRequirement.specialize(self, move)` | [L339](../archive/rca/context.py#L339) |  |
| `LocalRequirement.affine(self, source, *, residual=False, mask=slice(None))` | [L356](../archive/rca/context.py#L356) |  |
| `LocalRequirement.joint_affine(self, sources, target=None)` | [L361](../archive/rca/context.py#L361) |  |
| `LocalRequirement.affine_gate(self, source, guard)` | [L372](../archive/rca/context.py#L372) |  |
| `LocalRequirement.fit(self, move)` | [L404](../archive/rca/context.py#L404) |  |

#### [`archive/rca/docking.py`](../archive/rca/docking.py)

Source fingerprint `f962d46449bb`.

Resolve typed operands from cached behavior under a local requirement.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Match` | [L15](../archive/rca/docking.py#L15) |  |
| `_forward(op, known, values, operand, kind)` | [L21](../archive/rca/docking.py#L21) |  |
| `_inverse(op, requirement, known, operand, kind, counts)` | [L43](../archive/rca/docking.py#L43) |  |
| `match(op, requirement, known, operands, value, *, operand=0, kind=None, directed=True, limit=None, top=1, affine=False, counters=None)` | [L61](../archive/rca/docking.py#L61) | Rank aligned behavior before forming operator expressions. |
| `class State` | [L106](../archive/rca/docking.py#L106) | Bounded enumeration progress. No contextual arrays survive service. |
| `State.advance(self, family)` | [L111](../archive/rca/docking.py#L111) |  |
| `_value(context, node)` | [L117](../archive/rca/docking.py#L117) |  |
| `_predict_sse(xsum, xsquare, cross, mass, ysum, ysquare)` | [L122](../archive/rca/docking.py#L122) |  |
| `_mask_costs(masks, features, target)` | [L129](../archive/rca/docking.py#L129) | Least-squares branch loss for each gate/feature using batched moments. |
| `_mask_costs.score(moment, rows)` | [L140](../archive/rca/docking.py#L140) |  |
| `_numeric_gates(nodes, visit)` | [L149](../archive/rca/docking.py#L149) |  |
| `_conditional(context, nodes, visit, directed, budget, counts, *, candidates=None)` | [L183](../archive/rca/docking.py#L183) |  |
| `_arithmetic(context, nodes, visit, directed, budget, counts)` | [L241](../archive/rca/docking.py#L241) |  |
| `_binary(context, nodes, visit, directed, budget, counts)` | [L268](../archive/rca/docking.py#L268) |  |
| `_keys(context, nodes, directed, budget, counts)` | [L311](../archive/rca/docking.py#L311) |  |
| `moves(context, operands, state, *, directed, budget, counters, family='conditional')` | [L327](../archive/rca/docking.py#L327) | Develop one bounded work unit, returning only complete local edits. |

#### [`archive/rca/evidence.py`](../archive/rca/evidence.py)

Source fingerprint `0f371af141bb`.

Bounded observation schedules, sufficient statistics and paired comparisons.

| Declaration | Source | Summary |
| --- | --- | --- |
| `_looks(size, looks, full=False)` | [L13](../archive/rca/evidence.py#L13) |  |
| `fit_looks(size, full=False)` | [L19](../archive/rca/evidence.py#L19) | Cumulative fitting choices, including a complete fit if needed. |
| `class WorkingSample` | [L24](../archive/rca/evidence.py#L24) | Representative prefixes with a stable cache identity between rotations. |
| `WorkingSample.__init__(self, size, rng, capacity=2048, rotation=8)` | [L27](../archive/rca/evidence.py#L27) |  |
| `@property WorkingSample.rows(self)` | [L39](../archive/rca/evidence.py#L39) |  |
| `WorkingSample.prefix(self, n)` | [L42](../archive/rca/evidence.py#L42) |  |
| `WorkingSample.advance(self)` | [L47](../archive/rca/evidence.py#L47) | Return whether an investigation invalidated cached row subsets. |
| `class AffineMoments` | [L65](../archive/rca/evidence.py#L65) | Merge centered weighted moments for one immutable routed requirement. |
| `AffineMoments.add(self, values, target, weights=None)` | [L75](../archive/rca/evidence.py#L75) |  |
| `AffineMoments.fit(self)` | [L109](../archive/rca/evidence.py#L109) |  |
| `class GroupedMoments` | [L114](../archive/rca/evidence.py#L114) | Additive statistics for groups or routes frozen before fitting begins. |
| `GroupedMoments.__init__(self, size)` | [L117](../archive/rca/evidence.py#L117) |  |
| `GroupedMoments.add(self, keys, target)` | [L124](../archive/rca/evidence.py#L124) |  |
| `GroupedMoments.mean(self, fallback=0.0)` | [L137](../archive/rca/evidence.py#L137) |  |
| `class Comparison` | [L142](../archive/rca/evidence.py#L142) |  |
| `Comparison.as_dict(self)` | [L151](../archive/rca/evidence.py#L151) |  |
| `_compare(evaluate_block, size, checks, *, offset, threshold, tolerance, min_changes, stop, controlled=None, finite=False, reject_threshold=None, reject_only=False)` | [L155](../archive/rca/evidence.py#L155) |  |
| `paired_compare(evaluate_block, size, *, offset=0.0, full=False, policy='two_sided', looks=COMPARATIVE_LOOKS, tolerance=1e-08, min_changes=12, threshold=0.0, reject_threshold=None, stop=None)` | [L205](../archive/rca/evidence.py#L205) | Screen frozen hypotheses empirically on a fixed representative ordering. |
| `controlled_compare(evaluate_block, size, *, lower, upper, alpha=0.05, offset=0.0, threshold=0.0, looks=COMPARATIVE_LOOKS, finite=False)` | [L227](../archive/rca/evidence.py#L227) | Predeclared-look Hoeffding decision for a frozen bounded loss difference. |

#### [`archive/rca/fitting.py`](../archive/rca/fitting.py)

Source fingerprint `7084483b8730`.

Native approximate fitting rules for RCA expressions and statistical tables.

| Declaration | Source | Summary |
| --- | --- | --- |
| `softmax(scores)` | [L15](../archive/rca/fitting.py#L15) |  |
| `categorical_loss(q, scores)` | [L21](../archive/rca/fitting.py#L21) | Per-observation cross-entropy, including for fractional target mass. |
| `boolean_target(loss0, loss1)` | [L30](../archive/rca/fitting.py#L30) | The Boolean counterfactual preference and its nonnegative importance. |
| `weighted_boolean(prediction, loss0, loss1)` | [L36](../archive/rca/fitting.py#L36) | Mean counterfactual loss of a fixed Boolean expression. |
| `_cut(left, right)` | [L41](../archive/rca/fitting.py#L41) |  |
| `thresholds(values, loss0, loss1)` | [L46](../archive/rca/fitting.py#L46) | Optimal cut for value <= cut under two per-row losses. |
| `fit_bins(values, bins)` | [L66](../archive/rca/fitting.py#L66) | Fitting-only quantile edges and their right-inclusive key codes. |
| `_groups(codes, size, n)` | [L85](../archive/rca/fitting.py#L85) |  |
| `_class_sums(values, keys, size)` | [L102](../archive/rca/fitting.py#L102) |  |
| `frequency(q, codes=None, size=None)` | [L107](../archive/rca/fitting.py#L107) | Fit smoothed categorical log-probabilities and the global fallback. |
| `numeric(y, codes=None, size=None, loss='mse')` | [L125](../archive/rca/fitting.py#L125) | Fit lookup rows by means for squared error and medians for absolute error. |
| `correction(q, p, codes, size)` | [L146](../archive/rca/fitting.py#L146) | Fit centered, damped diagonal Newton score corrections per lookup key. |
| `split_threshold(values, targets, task, loss='mse', *, min_support=2)` | [L161](../archive/rca/fitting.py#L161) | Propose a cut whose independently fitted constant branches improve the fit. |
| `grouped_newton(q, p, codes, size, gate)` | [L220](../archive/rca/fitting.py#L220) |  |
| `grouped_sums(values, codes, size, gate)` | [L249](../archive/rca/fitting.py#L249) |  |
| `newton_step(g, h)` | [L278](../archive/rca/fitting.py#L278) |  |
| `quadratic_gain(g, h, update)` | [L283](../archive/rca/fitting.py#L283) |  |
| `compiled_correction(q, p, codes, size)` | [L287](../archive/rca/fitting.py#L287) |  |
| `warmup()` | [L292](../archive/rca/fitting.py#L292) |  |

#### [`archive/rca/frontier.py`](../archive/rca/frontier.py)

Source fingerprint `58f2306e04ab`.

Replayable typed construction from ranked Cartesian recipes.

| Declaration | Source | Summary |
| --- | --- | --- |
| `cartesian_at(rank, limits)` | [L14](../archive/rca/frontier.py#L14) | Unrank a product in increasing maximum-coordinate shells. |
| `cartesian_at.size(edge)` | [L33](../archive/rca/frontier.py#L33) |  |
| `class Recipe` | [L67](../archive/rca/frontier.py#L67) | One typed expression constructor and independent argument domains. |
| `Recipe.build(self, values)` | [L74](../archive/rca/frontier.py#L74) |  |
| `_operators()` | [L84](../archive/rca/frontier.py#L84) |  |
| `_signed(rank)` | [L129](../archive/rca/frontier.py#L129) |  |
| `_dyadic(rank)` | [L133](../archive/rca/frontier.py#L133) |  |
| `class Form` | [L142](../archive/rca/frontier.py#L142) |  |
| `Form.move(self, values)` | [L148](../archive/rca/frontier.py#L148) |  |
| `_forms(task, kind, role, conditional, image)` | [L167](../archive/rca/frontier.py#L167) |  |
| `_variants(forms, kind)` | [L196](../archive/rca/frontier.py#L196) |  |
| `class Frontier` | [L221](../archive/rca/frontier.py#L221) | Ordinary construction with bounded services and replayable positions. |
| `Frontier.__init__(self, shape, columns=None)` | [L230](../archive/rca/frontier.py#L230) |  |
| `Frontier.__getstate__(self)` | [L247](../archive/rca/frontier.py#L247) |  |
| `Frontier.remember(self, node)` | [L252](../archive/rca/frontier.py#L252) |  |
| `Frontier.extend(self, nodes)` | [L257](../archive/rca/frontier.py#L257) |  |
| `Frontier.add_template(self, template)` | [L260](../archive/rca/frontier.py#L260) |  |
| `Frontier._register(self, identity, symbol)` | [L266](../archive/rca/frontier.py#L266) |  |
| `Frontier._literal_count(self, role)` | [L278](../archive/rca/frontier.py#L278) |  |
| `Frontier._value(self, role, rank)` | [L296](../archive/rca/frontier.py#L296) |  |
| `Frontier._atom(self, kind, rank)` | [L331](../archive/rca/frontier.py#L331) |  |
| `Frontier.expression(self, kind, rank)` | [L351](../archive/rca/frontier.py#L351) | Decode a stable typed structure rank independent of the program root. |
| `Frontier._constructed(self, kind, rank, *, surface=False)` | [L368](../archive/rca/frontier.py#L368) |  |
| `Frontier._ordinary_arguments(self, roles, rank, op=None)` | [L387](../archive/rca/frontier.py#L387) |  |
| `Frontier._template_domains(self, item)` | [L396](../archive/rca/frontier.py#L396) |  |
| `Frontier._template_args(self, item, indices, domains)` | [L412](../archive/rca/frontier.py#L412) |  |
| `Frontier._mixed(self, role, rank)` | [L425](../archive/rca/frontier.py#L425) |  |
| `Frontier._addition_arguments(self, item, roles, slot, rank)` | [L437](../archive/rca/frontier.py#L437) |  |
| `Frontier.template_origin(self, node)` | [L470](../archive/rca/frontier.py#L470) |  |
| `Frontier._next(self, channel, forms, extra)` | [L473](../archive/rca/frontier.py#L473) |  |
| `Frontier._take(self, channel, forms, limit)` | [L502](../archive/rca/frontier.py#L502) |  |
| `Frontier.moves(self, site, task, *, conditional=True, limit=16, channel='root')` | [L516](../archive/rca/frontier.py#L516) |  |
| `Frontier.take_gates(self, limit, channel='gate')` | [L535](../archive/rca/frontier.py#L535) | Service learned-operand comparisons and primitive gate forms. |
| `Frontier.snapshot(self)` | [L557](../archive/rca/frontier.py#L557) |  |
| `_interval(rank)` | [L562](../archive/rca/frontier.py#L562) |  |

#### [`archive/rca/incremental.py`](../archive/rca/incremental.py)

Source fingerprint `b57f48dc4b04`.

Aligned semantic signatures and bounded reuse of partition-local behavior.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class ObservationScope` | [L14](../archive/rca/incremental.py#L14) | A fixed input domain and the ordered row identities in a particular route. |
| `class SemanticSignature` | [L23](../archive/rca/incremental.py#L23) | A structural identity and its aligned finite behavior, with no array copy. |
| `SemanticSignature.same_observations(self, other)` | [L30](../archive/rca/incremental.py#L30) |  |
| `SemanticSignature.aligned(self, other)` | [L33](../archive/rca/incremental.py#L33) |  |
| `SemanticSignature.observationally_equal(self, other)` | [L38](../archive/rca/incremental.py#L38) |  |
| `SemanticSignature.fingerprint(self)` | [L42](../archive/rca/incremental.py#L42) |  |
| `class _Profile` | [L49](../archive/rca/incremental.py#L49) |  |
| `class _Scope` | [L55](../archive/rca/incremental.py#L55) | A routed view over a Partition, backed by its one shared LRU. |
| `_Scope.__init__(self, parent, rows)` | [L58](../archive/rca/incremental.py#L58) |  |
| `@property _Scope.x(self)` | [L64](../archive/rca/incremental.py#L64) |  |
| `_Scope.key(self, key)` | [L67](../archive/rca/incremental.py#L67) |  |
| `_Scope.get(self, node)` | [L70](../archive/rca/incremental.py#L70) |  |
| `_Scope.__setitem__(self, node, result)` | [L77](../archive/rca/incremental.py#L77) |  |
| `_Scope.scope(self, selector)` | [L81](../archive/rca/incremental.py#L81) |  |
| `_Scope.memo(self, key, compute)` | [L85](../archive/rca/incremental.py#L85) |  |
| `_Scope.memo.with_scope()` | [L86](../archive/rca/incremental.py#L86) |  |
| `_Scope.value(self, node, *, native_subtrees=True)` | [L92](../archive/rca/incremental.py#L92) |  |
| `_Scope.signature(self, node)` | [L104](../archive/rca/incremental.py#L104) |  |
| `class Partition` | [L110](../archive/rca/incremental.py#L110) | One fixed observation array, with immutable expression cache keys. |
| `Partition.__init__(self, x, capacity=12 * 1024 ** 2)` | [L113](../archive/rca/incremental.py#L113) |  |
| `Partition._cached(self, key)` | [L130](../archive/rca/incremental.py#L130) |  |
| `Partition._store(self, key, result, payload)` | [L139](../archive/rca/incremental.py#L139) |  |
| `Partition.memo(self, key, compute)` | [L152](../archive/rca/incremental.py#L152) |  |
| `Partition.scope(self, rows)` | [L160](../archive/rca/incremental.py#L160) |  |
| `Partition.value(self, node, rows=None)` | [L168](../archive/rca/incremental.py#L168) |  |
| `Partition.signature(self, node, rows=None)` | [L171](../archive/rca/incremental.py#L171) |  |
| `Partition.record_payload(self)` | [L174](../archive/rca/incremental.py#L174) |  |
| `Partition.reset(self, node, output=None)` | [L177](../archive/rca/incremental.py#L177) |  |
| `Partition._profile(self, node, plan, reuse, calibration=None)` | [L190](../archive/rca/incremental.py#L190) |  |
| `Partition.reference(self, node, *, plan, reuse=True)` | [L205](../archive/rca/incremental.py#L205) | Select an exact native anchor for the current ordered observation block. |
| `Partition.path_rows(self, node, path)` | [L216](../archive/rca/incremental.py#L216) | Return a local row index, or None for the complete partition. |
| `Partition.changed(self, root, path, replacement)` | [L227](../archive/rca/incremental.py#L227) | Return the proposed root output, or None for an unsupported context. |
| `Partition.update(self, values, rows, additive)` | [L256](../archive/rca/incremental.py#L256) |  |
| `Partition.reroute(self, node, replacement, rows, additive)` | [L263](../archive/rca/incremental.py#L263) |  |
| `Partition.comparisons(self, node)` | [L279](../archive/rca/incremental.py#L279) |  |
| `Partition.estimated_cost(self, node, plan)` | [L298](../archive/rca/incremental.py#L298) | Exact work charges for a static plan. Dynamic instructions use native profiling. |
| `Partition._static_path(self, root, path)` | [L316](../archive/rca/incremental.py#L316) |  |
| `Partition.measure(self, root, path, replacement, candidate, *, plan=None, report_reference=False, reuse=True, consequential=False)` | [L323](../archive/rca/incremental.py#L323) | Measure the frozen candidate using its prepared plan when supplied. |
| `Partition.report(self)` | [L349](../archive/rca/incremental.py#L349) |  |

#### [`archive/rca/learner.py`](../archive/rca/learner.py)

Source fingerprint `4003546ab2b5`.

Directed semantic learning over one context-local bank of typed expressions.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Config` | [L17](../archive/rca/learner.py#L17) |  |
| `Config.__post_init__(self)` | [L27](../archive/rca/learner.py#L27) |  |
| `pack(values)` | [L36](../archive/rca/learner.py#L36) |  |
| `signature(values, kind)` | [L40](../archive/rca/learner.py#L40) |  |
| `class Entry` | [L45](../archive/rca/learner.py#L45) |  |
| `class Bank` | [L52](../archive/rca/learner.py#L52) |  |
| `Bank.__init__(self, config)` | [L53](../archive/rca/learner.py#L53) |  |
| `Bank.entries(self, kind)` | [L60](../archive/rca/learner.py#L60) |  |
| `Bank.add(self, entry)` | [L63](../archive/rca/learner.py#L63) |  |
| `class Goal` | [L96](../archive/rca/learner.py#L96) |  |
| `Goal.__post_init__(self)` | [L105](../archive/rca/learner.py#L105) |  |
| `plus(a, b)` | [L118](../archive/rca/learner.py#L118) |  |
| `minus(a, b)` | [L122](../archive/rca/learner.py#L122) |  |
| `class Search` | [L126](../archive/rca/learner.py#L126) |  |
| `Search.__init__(self, x, targets, kinds, config, seconds, wall_seconds=None)` | [L127](../archive/rca/learner.py#L127) |  |
| `Search.phase(self, name)` | [L145](../archive/rca/learner.py#L145) |  |
| `Search.expired(self)` | [L152](../archive/rca/learner.py#L152) |  |
| `Search.open(self, kind=None)` | [L156](../archive/rca/learner.py#L156) |  |
| `Search.value(self, node, split)` | [L159](../archive/rca/learner.py#L159) |  |
| `Search.verify(self, goal, node, fitted=None, *, approximate=False)` | [L163](../archive/rca/learner.py#L163) |  |
| `Search.admit(self, node, values, key=None, goals=None)` | [L188](../archive/rca/learner.py#L188) |  |
| `Search.emit(self, op, operands, values, keys=None)` | [L202](../archive/rca/learner.py#L202) |  |
| `Search.atoms(self, need)` | [L212](../archive/rca/learner.py#L212) |  |
| `Search.grid(self, kinds, operations)` | [L231](../archive/rca/learner.py#L231) |  |
| `Search.exact_goal(self, goal, entries=None)` | [L244](../archive/rca/learner.py#L244) |  |
| `Search.masked(self, goal)` | [L275](../archive/rca/learner.py#L275) |  |
| `Search.packed_pairs(self, bank, goals)` | [L330](../archive/rca/learner.py#L330) | Bulk XOR lookup for large dictionaries of up to 128 observations. |
| `Search.packed_pairs.recipe(i)` | [L351](../archive/rca/learner.py#L351) |  |
| `Search.pairs(self, kind)` | [L373](../archive/rca/learner.py#L373) |  |
| `Search.pairs.code(a)` | [L390](../archive/rca/learner.py#L390) |  |
| `Search.pairs.base(recipe)` | [L404](../archive/rca/learner.py#L404) |  |
| `Search.pairs.visit(key, recipe)` | [L408](../archive/rca/learner.py#L408) |  |
| `Search.fallback(self, goal)` | [L459](../archive/rca/learner.py#L459) |  |
| `Search.fallback.shortlist(entry)` | [L463](../archive/rca/learner.py#L463) |  |
| `Search.run(self, library, task)` | [L469](../archive/rca/learner.py#L469) |  |
| `error(a, b)` | [L540](../archive/rca/learner.py#L540) |  |
| `learn(x, targets, kinds, library, config=Config(), *, seconds=None, wall_seconds=None, task=None)` | [L546](../archive/rca/learner.py#L546) | Learn from three training-side splits, with a shared index for concurrent roots. |
| `learn_approx(*args, **kwargs)` | [L557](../archive/rca/learner.py#L557) | Fit a statistical requirement with the shared expression and library substrate. |

#### [`archive/rca/library.py`](../archive/rca/library.py)

Source fingerprint `701329b93153`.

Indexed acquired definitions, context-local activation, and generation experience.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Definition` | [L29](../archive/rca/library.py#L29) |  |
| `class ResourceRef` | [L37](../archive/rca/library.py#L37) |  |
| `@property ResourceRef.entry(self)` | [L49](../archive/rca/library.py#L49) |  |
| `class Activation` | [L54](../archive/rca/library.py#L54) |  |
| `class Selection` | [L61](../archive/rca/library.py#L61) |  |
| `_structure(node)` | [L69](../archive/rca/library.py#L69) |  |
| `_pattern_parts(node, holes, path=())` | [L74](../archive/rca/library.py#L74) |  |
| `_resource(node, definition=None, template=None)` | [L82](../archive/rca/library.py#L82) |  |
| `_structurally_compatible(ref, input_shape, width, allow_fitted)` | [L102](../archive/rca/library.py#L102) |  |
| `_node_compatible(node, input_shape)` | [L113](../archive/rca/library.py#L113) |  |
| `_literal_domain(node, position, input_shape)` | [L126](../archive/rca/library.py#L126) |  |
| `_bindings(template, input_shape, operands, rng, limit, bound=(), visited=None)` | [L144](../archive/rca/library.py#L144) |  |
| `class Library` | [L208](../archive/rca/library.py#L208) |  |
| `Library.__init__(self, capacity=48, *, template_capacity=12)` | [L209](../archive/rca/library.py#L209) |  |
| `Library.__len__(self)` | [L224](../archive/rca/library.py#L224) |  |
| `Library.items(self)` | [L227](../archive/rca/library.py#L227) |  |
| `Library._keys(self, ref)` | [L231](../archive/rca/library.py#L231) |  |
| `Library._index_ref(self, ref, *, add=True)` | [L241](../archive/rca/library.py#L241) |  |
| `Library._removal(self, node)` | [L252](../archive/rca/library.py#L252) |  |
| `Library._add_bound(self, node, definition)` | [L257](../archive/rca/library.py#L257) |  |
| `Library._restore_priority(self, ref)` | [L263](../archive/rca/library.py#L263) |  |
| `Library._prefer(self, ref, context)` | [L268](../archive/rca/library.py#L268) |  |
| `Library._forget_priority(self, ref)` | [L275](../archive/rca/library.py#L275) |  |
| `Library._sync_templates(self)` | [L284](../archive/rca/library.py#L284) |  |
| `Library.resources_revision(self)` | [L300](../archive/rca/library.py#L300) |  |
| `Library.contains(self, ref)` | [L304](../archive/rca/library.py#L304) |  |
| `Library.retain(self, program, task)` | [L308](../archive/rca/library.py#L308) |  |
| `Library._new_definition(self, node, task)` | [L343](../archive/rca/library.py#L343) |  |
| `@staticmethod Library._utility(ref, context, experience)` | [L351](../archive/rca/library.py#L351) |  |
| `Library.feedback(self, refs, context, *, stage='accepted', gain=0.0, cpu=0.0)` | [L357](../archive/rca/library.py#L357) | Record distinct origins at a construction stage in a loss/role context. |
| `Library._candidates(self, kinds, context, families, preferred, quota, mode, experience)` | [L384](../archive/rca/library.py#L384) |  |
| `Library.select(self, kinds, input_shape, *, context=('mse', 'prediction'), families=(), preferred=None, max_active=8, backoff=0, mode='selective', experience=True, allow_fitted=False, width=None)` | [L421](../archive/rca/library.py#L421) | Select typed definitions without evaluating or instantiating their arguments. |
| `Library.complete(self, selection, input_shape, *, evaluate=None, score=None, max_proposals=16, rng=None, operands=(), exclude=(), bindings=None, visited=None)` | [L453](../archive/rca/library.py#L453) | Pilot a bounded portion of a previously selected structural pool. |
| `Library.activate(self, kinds, input_shape, *, evaluate=None, score=None, context=('mse', 'prediction'), families=(), preferred=None, max_active=8, max_proposals=16, backoff=0, mode='selective', experience=True, rng=None, allow_fitted=False, operands=(), exclude=(), width=None)` | [L543](../archive/rca/library.py#L543) |  |
| `@staticmethod Library._instances(template, input_shape, operands, rng, limit, stats, *, bound=(), visited=None)` | [L554](../archive/rca/library.py#L554) |  |
| `Library.snapshot(self)` | [L566](../archive/rca/library.py#L566) |  |
| `@classmethod Library.restore(cls, definitions, capacity=48, *, abstractions=(), template_capacity=12)` | [L575](../archive/rca/library.py#L575) |  |

#### [`archive/rca/native.py`](../archive/rca/native.py)

Source fingerprint `5dffeee8ebb6`.

A generic native register machine for immutable RCA expressions.

| Declaration | Source | Summary |
| --- | --- | --- |
| `_execute(x, image_width, instructions, pool, widths, result, working_width, costs, profile, probabilities)` | [L40](../archive/rca/native.py#L40) |  |
| `class NativeProgram` | [L199](../archive/rca/native.py#L199) | Lowered reusable plan. Preparing one plan does not invoke JIT compilation. |
| `@property NativeProgram.size_bytes(self)` | [L213](../archive/rca/native.py#L213) |  |
| `NativeProgram._call(self, observations, profile, probabilities)` | [L217](../archive/rca/native.py#L217) |  |
| `NativeProgram.run(self, x, profile=False)` | [L253](../archive/rca/native.py#L253) | Compute scores or typed values and optionally estimate mean inference µs. |
| `NativeProgram.predict(self, x)` | [L257](../archive/rca/native.py#L257) | Predict probabilities for a score program, using a fused native softmax. |
| `class Lower` | [L266](../archive/rca/native.py#L266) |  |
| `Lower.__init__(self)` | [L267](../archive/rca/native.py#L267) |  |
| `Lower.data(self, *values)` | [L274](../archive/rca/native.py#L274) |  |
| `Lower.emit(self, op, target=0, a=0, b=0, c=0, d=0)` | [L280](../archive/rca/native.py#L280) |  |
| `Lower.conditional(self, node, available, target)` | [L284](../archive/rca/native.py#L284) |  |
| `Lower.lower(self, node, available)` | [L302](../archive/rca/native.py#L302) |  |
| `compile_native(node)` | [L350](../archive/rca/native.py#L350) | Lower an immutable expression to compact instructions in topological order. |
| `_rss()` | [L369](../archive/rca/native.py#L369) |  |
| `_microseconds(expression, x, *, probabilities=False, repeats=7)` | [L373](../archive/rca/native.py#L373) |  |
| `set_operation_costs(mapping)` | [L386](../archive/rca/native.py#L386) | Use a recorded calibration to match objective costs across processes. |
| `warmup()` | [L400](../archive/rca/native.py#L400) | Compile the generic executor and measure small data-independent operation costs. |
| `warmup.measured(delta, minimum=0.002)` | [L429](../archive/rca/native.py#L429) |  |

#### [`archive/rca/operands.py`](../archive/rca/operands.py)

Source fingerprint `1fece2a655b3`.

Bounded executable operands shared by all local construction families.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Operands` | [L10](../archive/rca/operands.py#L10) | Keep expression identity and provenance; behavior lives in the partition. |
| `Operands.__init__(self, capacity=96)` | [L13](../archive/rca/operands.py#L13) |  |
| `Operands.remember(self, node, origin=None)` | [L18](../archive/rca/operands.py#L18) |  |
| `Operands.compatible(self, kinds, current=None)` | [L27](../archive/rca/operands.py#L27) |  |
| `Operands.sample(self, context, kinds, limit, *, directed=False)` | [L30](../archive/rca/operands.py#L30) |  |
| `Operands.provenance(self, operands)` | [L50](../archive/rca/operands.py#L50) |  |

#### [`archive/rca/representation.py`](../archive/rca/representation.py)

Source fingerprint `f9cc3fe4e860`.

Immutable typed expressions and batch execution for the consolidated learner.

| Declaration | Source | Summary |
| --- | --- | --- |
| `finite(value)` | [L64](../archive/rca/representation.py#L64) |  |
| `literal(value, role)` | [L71](../archive/rca/representation.py#L71) |  |
| `class Expr` | [L105](../archive/rca/representation.py#L105) |  |
| `Expr.__post_init__(self)` | [L113](../archive/rca/representation.py#L113) |  |
| `Expr.__hash__(self)` | [L170](../archive/rca/representation.py#L170) |  |
| `Expr.__reduce__(self)` | [L173](../archive/rca/representation.py#L173) |  |
| `description_units(arg)` | [L177](../archive/rca/representation.py#L177) |  |
| `term(op, *args)` | [L185](../archive/rca/representation.py#L185) |  |
| `to_data(node)` | [L189](../archive/rca/representation.py#L189) |  |
| `from_data(data)` | [L193](../archive/rca/representation.py#L193) |  |
| `from_data.argument(value)` | [L194](../archive/rca/representation.py#L194) |  |
| `subterms(node)` | [L204](../archive/rca/representation.py#L204) |  |
| `_schedule(node)` | [L208](../archive/rca/representation.py#L208) |  |
| `_schedule.visit(expr)` | [L211](../archive/rca/representation.py#L211) |  |
| `replace(node, path, operand)` | [L222](../archive/rca/representation.py#L222) |  |
| `bind(template, arguments)` | [L233](../archive/rca/representation.py#L233) | Instantiate a typed expression template whose slots are {'argument': name}. |
| `flattened_input(x)` | [L242](../archive/rca/representation.py#L242) |  |
| `forward(op, args, x)` | [L248](../archive/rca/representation.py#L248) |  |
| `evaluate(node, x, cache=None)` | [L327](../archive/rca/representation.py#L327) | Evaluate an expression only on the rows that reach its branch. |
| `inputs(values)` | [L363](../archive/rca/representation.py#L363) |  |
| `compile_program(node)` | [L375](../archive/rca/representation.py#L375) | Prepare a callable reference program for exact learners and audit checks. |
| `compile_program.predict(values)` | [L377](../archive/rca/representation.py#L377) |  |

#### [`archive/rca/requirements.py`](../archive/rca/requirements.py)

Source fingerprint `368c06088c84`.

Operator-local loss requirements shared by indexed and statistical search.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class ExactRequirement` | [L11](../archive/rca/requirements.py#L11) |  |
| `ExactRequirement.loss(self, values)` | [L14](../archive/rca/requirements.py#L14) |  |
| `ExactRequirement.matches(self, values)` | [L17](../archive/rca/requirements.py#L17) |  |
| `class ScalarRequirement` | [L22](../archive/rca/requirements.py#L22) |  |
| `ScalarRequirement.loss(self, values)` | [L26](../archive/rca/requirements.py#L26) |  |
| `ScalarRequirement.fit_affine(self, values)` | [L34](../archive/rca/requirements.py#L34) |  |
| `class BooleanRequirement` | [L39](../archive/rca/requirements.py#L39) |  |
| `BooleanRequirement.loss(self, values)` | [L43](../archive/rca/requirements.py#L43) |  |
| `@property BooleanRequirement.preference(self)` | [L47](../archive/rca/requirements.py#L47) |  |
| `@property BooleanRequirement.weights(self)` | [L51](../archive/rca/requirements.py#L51) |  |
| `BooleanRequirement.fit_threshold(self, values)` | [L54](../archive/rca/requirements.py#L54) |  |
| `class KeyRequirement` | [L61](../archive/rca/requirements.py#L61) | The final column is the loss of the lookup's fallback value. |
| `KeyRequirement.loss(self, keys)` | [L66](../archive/rca/requirements.py#L66) |  |
| `@property KeyRequirement.best_keys(self)` | [L73](../archive/rca/requirements.py#L73) |  |
| `class DeferredRequirement` | [L80](../archive/rca/requirements.py#L80) |  |
| `DeferredRequirement.loss(self, values)` | [L83](../archive/rca/requirements.py#L83) |  |
| `class ComparisonRequirement` | [L88](../archive/rca/requirements.py#L88) | Weighted inequalities on an operand with a known comparison boundary. |
| `ComparisonRequirement.loss(self, values)` | [L95](../archive/rca/requirements.py#L95) |  |
| `class ThresholdRequirement` | [L100](../archive/rca/requirements.py#L100) |  |
| `ThresholdRequirement.loss(self, cut)` | [L104](../archive/rca/requirements.py#L104) |  |
| `ThresholdRequirement.solve(self)` | [L107](../archive/rca/requirements.py#L107) |  |
| `class RoutedRequirement` | [L112](../archive/rca/requirements.py#L112) |  |
| `RoutedRequirement.loss(self, values)` | [L117](../archive/rca/requirements.py#L117) |  |
| `RoutedRequirement.restricted(self)` | [L121](../archive/rca/requirements.py#L121) | Return an explicit fitting requirement for supported rowwise losses. |
| `affine_fit(values, target, weights=None)` | [L133](../archive/rca/requirements.py#L133) | Weighted scalar least squares with intercept and centered, scaled moments. |
| `affine_fit.scaled_offsets(array)` | [L153](../archive/rca/requirements.py#L153) |  |
| `affine_product_fit(requirement, multiplier, values, *, backwards=None)` | [L179](../archive/rca/requirements.py#L179) | Fit A*(slope*B+intercept) with a forward linear solve or valid pullback. |
| `conditional_requirement(loss, yes, no)` | [L202](../archive/rca/requirements.py#L202) | Pull a downstream loss through fixed branches to the unknown gate. |
| `lookup_values(codes, table, default)` | [L207](../archive/rca/requirements.py#L207) |  |
| `lookup_requirement(loss, table, default, n, max_cells=2 ** 18)` | [L214](../archive/rca/requirements.py#L214) | Use a small finite lookup loss or evaluate its pullback on demand. |
| `exact_numeric_probes(target, known)` | [L222](../archive/rca/requirements.py#L222) | Modulo-int32 fingerprints for the shared additive and absolute join. |
| `xor_partner(target, known)` | [L229](../archive/rca/requirements.py#L229) | XOR is self-inverse for both Boolean arrays and packed fingerprints. |
| `_numeric(op, requirement, known, operand, kind)` | [L234](../archive/rca/requirements.py#L234) |  |
| `_affine(op, requirement, known, operand, kind)` | [L265](../archive/rca/requirements.py#L265) |  |
| `_logical(op, requirement, known, operand, kind)` | [L275](../archive/rca/requirements.py#L275) |  |
| `_comparison(op, requirement, known, operand, kind)` | [L290](../archive/rca/requirements.py#L290) |  |
| `_choice(op, requirement, known, operand, kind)` | [L303](../archive/rca/requirements.py#L303) |  |
| `_lookup(op, requirement, known, operand, kind)` | [L311](../archive/rca/requirements.py#L311) |  |
| `class Operator` | [L326](../archive/rca/requirements.py#L326) |  |
| `pullback(op, requirement, known=None, operand=0, *, kind=None)` | [L352](../archive/rca/requirements.py#L352) | Pull an observation-wise loss through one known-argument operator. |

#### [`archive/rca/session.py`](../archive/rca/session.py)

Source fingerprint `2585fa00342c`.

Trusted local continuation state, separate from portable executable JSON.

| Declaration | Source | Summary |
| --- | --- | --- |
| `partition_keys(xs, ys, fit_rows=None)` | [L10](../archive/rca/session.py#L10) | Identify observations associated with persistent statistical evidence. |
| `class LearningSession` | [L24](../archive/rca/session.py#L24) | A resumable RCA session. Only load checkpoints from trusted local runs. |
| `LearningSession.__init__(self)` | [L27](../archive/rca/session.py#L27) |  |
| `LearningSession.rollback(self)` | [L33](../archive/rca/session.py#L33) | Restore the protected executable with the current search frontier. |
| `LearningSession.save(self, path)` | [L38](../archive/rca/session.py#L38) |  |
| `@classmethod LearningSession.load(cls, path)` | [L48](../archive/rca/session.py#L48) |  |

### Current v8.5 benchmark scripts

<details>
<summary>Show 9 Python modules</summary>

#### [`benchmarks/v85/acquisition.py`](../archive/benchmarks/v85/acquisition.py)

Source fingerprint `d95ce920adbc`.

Measure transfer through ordinary and priority-assisted typed construction.

| Declaration | Source | Summary |
| --- | --- | --- |
| `trace_nodes(value)` | [L31](../archive/benchmarks/v85/acquisition.py#L31) |  |
| `class Funnel` | [L37](../archive/benchmarks/v85/acquisition.py#L37) |  |
| `Funnel.__init__(self, task)` | [L38](../archive/benchmarks/v85/acquisition.py#L38) |  |
| `Funnel.mask(self, node)` | [L50](../archive/benchmarks/v85/acquisition.py#L50) |  |
| `Funnel.record(self, stage, bits, detail=None)` | [L60](../archive/benchmarks/v85/acquisition.py#L60) |  |
| `Funnel.operands(self, stage, operands)` | [L73](../archive/benchmarks/v85/acquisition.py#L73) |  |
| `Funnel.candidate(self, stage, move)` | [L79](../archive/benchmarks/v85/acquisition.py#L79) |  |
| `Funnel.gate(self, stage, predicate, branches=())` | [L92](../archive/benchmarks/v85/acquisition.py#L92) |  |
| `Funnel.install(self, stack)` | [L103](../archive/benchmarks/v85/acquisition.py#L103) |  |
| `Funnel.install.fit(context, move)` | [L111](../archive/benchmarks/v85/acquisition.py#L111) |  |
| `Funnel.install.compare(search, member, site, move, expression)` | [L120](../archive/benchmarks/v85/acquisition.py#L120) |  |
| `Funnel.install.moves(frontier, *args, **kwargs)` | [L127](../archive/benchmarks/v85/acquisition.py#L127) |  |
| `Funnel.install.take_gates(frontier, *args, **kwargs)` | [L133](../archive/benchmarks/v85/acquisition.py#L133) |  |
| `Funnel.install.materialize(search, *args, **kwargs)` | [L139](../archive/benchmarks/v85/acquisition.py#L139) |  |
| `Funnel.install.remember(frontier, node, *args, **kwargs)` | [L144](../archive/benchmarks/v85/acquisition.py#L144) |  |
| `Funnel.install.gates(nodes, *args, **kwargs)` | [L159](../archive/benchmarks/v85/acquisition.py#L159) |  |
| `trial_plan(seeds, selected=TASKS, *, archival=True)` | [L169](../archive/benchmarks/v85/acquisition.py#L169) |  |
| `starting_library(protocol, archive, autonomous, task, mode)` | [L181](../archive/benchmarks/v85/acquisition.py#L181) |  |
| `train(spec, task, library, arm, cpu)` | [L188](../archive/benchmarks/v85/acquisition.py#L188) |  |
| `file_record(path, output)` | [L218](../archive/benchmarks/v85/acquisition.py#L218) |  |
| `run(output, cpu, seeds, focus='all')` | [L222](../archive/benchmarks/v85/acquisition.py#L222) |  |
| `main()` | [L288](../archive/benchmarks/v85/acquisition.py#L288) |  |

#### [`benchmarks/v85/acquisition_curves.py`](../archive/benchmarks/v85/acquisition_curves.py)

Source fingerprint `16856c1eea21`.

Plot frozen validation curves for the RCA transfer study.

| Declaration | Source | Summary |
| --- | --- | --- |
| `plot(directory)` | [L12](../archive/benchmarks/v85/acquisition_curves.py#L12) |  |
| `main()` | [L55](../archive/benchmarks/v85/acquisition_curves.py#L55) |  |

#### [`benchmarks/v85/consolidation.py`](../archive/benchmarks/v85/consolidation.py)

Source fingerprint `f7bf8a694a36`.

Repeat the supplied global shared-guard protocol on RCA v8.5.

| Declaration | Source | Summary |
| --- | --- | --- |
| `stages(output)` | [L17](../archive/benchmarks/v85/consolidation.py#L17) |  |
| `stages.measure(root)` | [L30](../archive/benchmarks/v85/consolidation.py#L30) |  |
| `main()` | [L63](../archive/benchmarks/v85/consolidation.py#L63) |  |

#### [`benchmarks/v85/continuation.py`](../archive/benchmarks/v85/continuation.py)

Source fingerprint `cb894eb3e919`.

Measure one continuing RCA trajectory, exact reload, and added fitting rows.

| Declaration | Source | Summary |
| --- | --- | --- |
| `inputs(fit_rows=None)` | [L33](../archive/benchmarks/v85/continuation.py#L33) |  |
| `verify_frozen(directory)` | [L43](../archive/benchmarks/v85/continuation.py#L43) |  |
| `freeze(directory, names)` | [L49](../archive/benchmarks/v85/continuation.py#L49) |  |
| `normalize_language(report)` | [L54](../archive/benchmarks/v85/continuation.py#L54) | Remove elapsed-time observations from deterministic state comparison. |
| `normalize_language.without_clocks(value)` | [L58](../archive/benchmarks/v85/continuation.py#L58) |  |
| `compact(report)` | [L68](../archive/benchmarks/v85/continuation.py#L68) |  |
| `content(directory, report, *, state_path=None)` | [L74](../archive/benchmarks/v85/continuation.py#L74) |  |
| `development_state(session)` | [L91](../archive/benchmarks/v85/continuation.py#L91) | Compare causal progress independently of proof/evaluation caches and elapsed time. |
| `fixed_arm(directory, work, *, fit_rows, resume=None)` | [L117](../archive/benchmarks/v85/continuation.py#L117) |  |
| `arm_from_frozen(directory)` | [L149](../archive/benchmarks/v85/continuation.py#L149) |  |
| `fixed_cases(output, work)` | [L158](../archive/benchmarks/v85/continuation.py#L158) |  |
| `fixed_worker(output, work, group)` | [L170](../archive/benchmarks/v85/continuation.py#L170) |  |
| `fixed(output, work)` | [L176](../archive/benchmarks/v85/continuation.py#L176) |  |
| `fixed.clock_free_edit(edit)` | [L192](../archive/benchmarks/v85/continuation.py#L192) |  |
| `timed(output, ticks, wall_factor)` | [L215](../archive/benchmarks/v85/continuation.py#L215) |  |
| `timed.checkpoint(record, session)` | [L223](../archive/benchmarks/v85/continuation.py#L223) |  |
| `protocol(output, kind, parameter)` | [L258](../archive/benchmarks/v85/continuation.py#L258) |  |
| `figure(output, rows)` | [L267](../archive/benchmarks/v85/continuation.py#L267) |  |
| `evaluate(output, kind, plan)` | [L290](../archive/benchmarks/v85/continuation.py#L290) |  |
| `main()` | [L329](../archive/benchmarks/v85/continuation.py#L329) |  |

#### [`benchmarks/v85/coverage.py`](../archive/benchmarks/v85/coverage.py)

Source fingerprint `50de2396ed4b`.

Measure construction coverage on frozen late-gate and pure-interaction spaces.

| Declaration | Source | Summary |
| --- | --- | --- |
| `pairs(size, *, ordered=True, distinct=True)` | [L27](../archive/benchmarks/v85/coverage.py#L27) | Use production Cartesian unranking within a frozen finite domain. |
| `gate_replay(arm, task, protocol)` | [L36](../archive/benchmarks/v85/coverage.py#L36) |  |
| `interaction(case, seed, prioritized)` | [L120](../archive/benchmarks/v85/coverage.py#L120) |  |
| `interaction.signature(node)` | [L135](../archive/benchmarks/v85/coverage.py#L135) |  |
| `interaction.inspect(anchor, alternatives, directed)` | [L140](../archive/benchmarks/v85/coverage.py#L140) |  |
| `run(output)` | [L186](../archive/benchmarks/v85/coverage.py#L186) |  |
| `main()` | [L227](../archive/benchmarks/v85/coverage.py#L227) |  |

#### [`benchmarks/v85/coverage_prefix.py`](../archive/benchmarks/v85/coverage_prefix.py)

Source fingerprint `d1a085939a3c`.

Exercise finite typed recipe prefixes before any expensive fitting.

| Declaration | Source | Summary |
| --- | --- | --- |
| `run(output)` | [L16](../archive/benchmarks/v85/coverage_prefix.py#L16) |  |
| `run.record(name, expected, nodes, work, start, exclusion)` | [L27](../archive/benchmarks/v85/coverage_prefix.py#L27) |  |

#### [`benchmarks/v85/interactions.py`](../archive/benchmarks/v85/interactions.py)

Source fingerprint `8ad27218cd53`.

Run the full approximate learner on the frozen 48-read pure interactions.

| Declaration | Source | Summary |
| --- | --- | --- |
| `task_pair(node, op)` | [L17](../archive/benchmarks/v85/interactions.py#L17) |  |
| `run(output, cpu, seeds)` | [L27](../archive/benchmarks/v85/interactions.py#L27) |  |
| `main()` | [L67](../archive/benchmarks/v85/interactions.py#L67) |  |

#### [`benchmarks/v85/mnist.py`](../archive/benchmarks/v85/mnist.py)

Source fingerprint `82e966af7cd3`.

Train one continuing raw MNIST trajectory, then evaluate its frozen checkpoints.

| Declaration | Source | Summary |
| --- | --- | --- |
| `train(output, dataset, ticks, factor, smoke, ordinary, setup)` | [L19](../archive/benchmarks/v85/mnist.py#L19) |  |
| `train.freeze_checkpoint(record, session)` | [L30](../archive/benchmarks/v85/mnist.py#L30) |  |
| `retrospective(output, dataset, smoke)` | [L63](../archive/benchmarks/v85/mnist.py#L63) |  |
| `plot(report, output)` | [L93](../archive/benchmarks/v85/mnist.py#L93) |  |
| `main()` | [L119](../archive/benchmarks/v85/mnist.py#L119) |  |

#### [`benchmarks/v85/reference.py`](../archive/benchmarks/v85/reference.py)

Source fingerprint `2f1e2a528fbe`.

Reduce archived and replayed v8.2 coverage records into comparable rows.

| Declaration | Source | Summary |
| --- | --- | --- |
| `compact(pair, docking)` | [L9](../archive/benchmarks/v85/reference.py#L9) |  |
| `main()` | [L31](../archive/benchmarks/v85/reference.py#L31) |  |

</details>

### Shared and older standard benchmark tools

<details>
<summary>Show 14 Python modules</summary>

#### [`benchmarks/__init__.py`](../archive/benchmarks/__init__.py)

Source fingerprint `2f319765e37f`.

Synthetic workloads and experiment tooling for RCA.

This module declares no functions or classes.

#### [`benchmarks/analyze.py`](../archive/benchmarks/analyze.py)

Source fingerprint `2630a6082efb`.

Verify frozen RCA v5.5 checkpoints and summarize accuracy, CPU and memory.

| Declaration | Source | Summary |
| --- | --- | --- |
| `summarized(rows)` | [L22](../archive/benchmarks/analyze.py#L22) |  |
| `validated(folder)` | [L50](../archive/benchmarks/analyze.py#L50) |  |
| `overview(run, rows)` | [L60](../archive/benchmarks/analyze.py#L60) |  |
| `csv_file(path, records)` | [L85](../archive/benchmarks/analyze.py#L85) |  |
| `plots(root, runs)` | [L92](../archive/benchmarks/analyze.py#L92) |  |
| `main()` | [L142](../archive/benchmarks/analyze.py#L142) |  |

#### [`benchmarks/bench.py`](../archive/benchmarks/bench.py)

Source fingerprint `5770fa2e43c3`.

Train frozen, CPU-budgeted RCA v5.5 benchmarks and evaluate separately.

| Declaration | Source | Summary |
| --- | --- | --- |
| `train(args)` | [L19](../archive/benchmarks/bench.py#L19) |  |
| `aggregate(rows, field)` | [L69](../archive/benchmarks/bench.py#L69) |  |
| `load_frozen(folder)` | [L76](../archive/benchmarks/bench.py#L76) |  |
| `grade(model, x, expected)` | [L85](../archive/benchmarks/bench.py#L85) |  |
| `evaluate(folder)` | [L107](../archive/benchmarks/bench.py#L107) |  |
| `main()` | [L122](../archive/benchmarks/bench.py#L122) |  |

#### [`benchmarks/diagnostics.py`](../archive/benchmarks/diagnostics.py)

Source fingerprint `5ea9ee689679`.

CPU profiles, fresh-process startup samples and an algebraic parity control.

| Declaration | Source | Summary |
| --- | --- | --- |
| `startup()` | [L19](../archive/benchmarks/diagnostics.py#L19) |  |
| `instrument(kind)` | [L33](../archive/benchmarks/diagnostics.py#L33) |  |
| `gf2(entries, target)` | [L52](../archive/benchmarks/diagnostics.py#L52) | Row echelon solve over GF(2), with an expression provenance bit vector. |
| `algebra()` | [L75](../archive/benchmarks/diagnostics.py#L75) |  |
| `main()` | [L107](../archive/benchmarks/diagnostics.py#L107) |  |

#### [`benchmarks/protocol.py`](../archive/benchmarks/protocol.py)

Source fingerprint `6841757e98e2`.

Synthetic benchmark contexts and independent evaluation splits.

| Declaration | Source | Summary |
| --- | --- | --- |
| `comparison_pairs(columns)` | [L22](../archive/benchmarks/protocol.py#L22) |  |
| `reference_tasks(seed)` | [L27](../archive/benchmarks/protocol.py#L27) |  |
| `reference_tasks.read(i)` | [L31](../archive/benchmarks/protocol.py#L31) |  |
| `narrow_tasks(seed)` | [L51](../archive/benchmarks/protocol.py#L51) |  |
| `standalone_tasks(seed)` | [L61](../archive/benchmarks/protocol.py#L61) |  |
| `stream_tasks(seed)` | [L67](../archive/benchmarks/protocol.py#L67) |  |
| `stream_tasks.difference(position, offset)` | [L68](../archive/benchmarks/protocol.py#L68) |  |
| `curriculum_tasks(seed, curriculum)` | [L82](../archive/benchmarks/protocol.py#L82) |  |
| `groups(panel, suite, seeds=None, cpu=None)` | [L110](../archive/benchmarks/protocol.py#L110) | Yield the same specifications for training and test generation. |
| `task_samples(seed, index, node, narrow, parts)` | [L132](../archive/benchmarks/protocol.py#L132) |  |
| `overlap_inputs(seed, parts)` | [L144](../archive/benchmarks/protocol.py#L144) |  |
| `overlap_targets(seed, kind)` | [L155](../archive/benchmarks/protocol.py#L155) |  |
| `depth_samples(seed, width, parts)` | [L167](../archive/benchmarks/protocol.py#L167) |  |
| `data(suite, seed, group, tasks, parts)` | [L176](../archive/benchmarks/protocol.py#L176) |  |
| `hashes()` | [L190](../archive/benchmarks/protocol.py#L190) |  |

#### [`benchmarks/records.py`](../archive/benchmarks/records.py)

Source fingerprint `ec844be57469`.

JSON, checksums, and environment metadata for experiment records.

| Declaration | Source | Summary |
| --- | --- | --- |
| `write_json(path, value)` | [L14](../archive/benchmarks/records.py#L14) |  |
| `_open_record(path)` | [L20](../archive/benchmarks/records.py#L20) |  |
| `read_json(path)` | [L29](../archive/benchmarks/records.py#L29) |  |
| `digest(path)` | [L34](../archive/benchmarks/records.py#L34) |  |
| `peak_rss_mib()` | [L39](../archive/benchmarks/records.py#L39) |  |
| `environment()` | [L44](../archive/benchmarks/records.py#L44) |  |

#### [`benchmarks/transfer.py`](../archive/benchmarks/transfer.py)

Source fingerprint `8f6221f635c7`.

Freeze a cross-context transfer replay and evaluate its held-out results.

| Declaration | Source | Summary |
| --- | --- | --- |
| `train(reference, output)` | [L17](../archive/benchmarks/transfer.py#L17) |  |
| `signatures(output)` | [L67](../archive/benchmarks/transfer.py#L67) |  |
| `evaluate(output)` | [L75](../archive/benchmarks/transfer.py#L75) |  |
| `main()` | [L87](../archive/benchmarks/transfer.py#L87) |  |

#### [`benchmarks/mnist/__init__.py`](../archive/benchmarks/mnist/__init__.py)

Source fingerprint `5dad0e0bb041`.

CPU-only MNIST experiments for the RCA learner.

This module declares no functions or classes.

#### [`benchmarks/mnist/__main__.py`](../archive/benchmarks/mnist/__main__.py)

Source fingerprint `9873db5aed66`.

Freeze and evaluate the common RCA learner on raw MNIST supervision.

| Declaration | Source | Summary |
| --- | --- | --- |
| `source_hashes()` | [L30](../archive/benchmarks/mnist/__main__.py#L30) |  |
| `split_sizes(profile)` | [L37](../archive/benchmarks/mnist/__main__.py#L37) |  |
| `teacher_reference(path, profile)` | [L42](../archive/benchmarks/mnist/__main__.py#L42) | Check the model and observations without requiring archived source files. |
| `fit_teacher(args)` | [L59](../archive/benchmarks/mnist/__main__.py#L59) |  |
| `choose_teacher(args)` | [L81](../archive/benchmarks/mnist/__main__.py#L81) |  |
| `load_teacher(reference)` | [L86](../archive/benchmarks/mnist/__main__.py#L86) |  |
| `use_cost_model(root, setup, *, create=False)` | [L97](../archive/benchmarks/mnist/__main__.py#L97) |  |
| `load_frozen(root, stage)` | [L108](../archive/benchmarks/mnist/__main__.py#L108) |  |
| `run_activations(x, targets, archive, budget, clock, seconds)` | [L121](../archive/benchmarks/mnist/__main__.py#L121) |  |
| `train(args)` | [L147](../archive/benchmarks/mnist/__main__.py#L147) |  |
| `score(args)` | [L248](../archive/benchmarks/mnist/__main__.py#L248) |  |
| `predict(args)` | [L323](../archive/benchmarks/mnist/__main__.py#L323) |  |
| `main()` | [L341](../archive/benchmarks/mnist/__main__.py#L341) |  |

#### [`benchmarks/mnist/data.py`](../archive/benchmarks/mnist/data.py)

Source fingerprint `afd29631c5af`.

Read verified MNIST IDX files and generate the shared training partitions.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Observations` | [L26](../archive/benchmarks/mnist/data.py#L26) |  |
| `image_array(values)` | [L31](../archive/benchmarks/mnist/data.py#L31) |  |
| `normalize(images)` | [L38](../archive/benchmarks/mnist/data.py#L38) |  |
| `idx(path, shape)` | [L42](../archive/benchmarks/mnist/data.py#L42) |  |
| `load_pair(root, prefix, count)` | [L55](../archive/benchmarks/mnist/data.py#L55) |  |
| `training(root, seed, profile)` | [L61](../archive/benchmarks/mnist/data.py#L61) |  |
| `official_test(root)` | [L71](../archive/benchmarks/mnist/data.py#L71) |  |
| `pilot_indices(n, quota, seed)` | [L75](../archive/benchmarks/mnist/data.py#L75) |  |

#### [`benchmarks/mnist/evaluate.py`](../archive/benchmarks/mnist/evaluate.py)

Source fingerprint `a70e686598f2`.

Retrospective task metrics and cold versus warm CPU timing.

| Declaration | Source | Summary |
| --- | --- | --- |
| `timing()` | [L11](../archive/benchmarks/mnist/evaluate.py#L11) |  |
| `elapsed(start)` | [L15](../archive/benchmarks/mnist/evaluate.py#L15) |  |
| `cross_entropy(probability, targets)` | [L19](../archive/benchmarks/mnist/evaluate.py#L19) |  |
| `latency(predict, images)` | [L23](../archive/benchmarks/mnist/evaluate.py#L23) |  |
| `scored_batches(plan, images)` | [L44](../archive/benchmarks/mnist/evaluate.py#L44) |  |
| `supervision(labels, teacher_probability=None, alpha=0.0)` | [L54](../archive/benchmarks/mnist/evaluate.py#L54) |  |
| `objective(loss, size, cost)` | [L59](../archive/benchmarks/mnist/evaluate.py#L59) |  |
| `classify(plan, observations, teacher_probabilities, *, alpha=0.0)` | [L63](../archive/benchmarks/mnist/evaluate.py#L63) |  |
| `scalar(plan, observations, activations, fit_mean)` | [L84](../archive/benchmarks/mnist/evaluate.py#L84) |  |

#### [`benchmarks/mnist/plot.py`](../archive/benchmarks/mnist/plot.py)

Source fingerprint `2d5dd6adf5cd`.

Plot v6 checkpoints without reading the official test set.

| Declaration | Source | Summary |
| --- | --- | --- |
| `plot(root)` | [L18](../archive/benchmarks/mnist/plot.py#L18) |  |

#### [`benchmarks/mnist/runtime.py`](../archive/benchmarks/mnist/runtime.py)

Source fingerprint `9a3c70eca8ef`.

Cooperative wall-clock and memory guards for bounded experiment stages.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Budget` | [L12](../archive/benchmarks/mnist/runtime.py#L12) |  |
| `Budget.__init__(self, seconds=None, memory_mib=1024)` | [L13](../archive/benchmarks/mnist/runtime.py#L13) |  |
| `Budget.remaining(self)` | [L22](../archive/benchmarks/mnist/runtime.py#L22) |  |
| `Budget.wall_elapsed(self)` | [L25](../archive/benchmarks/mnist/runtime.py#L25) |  |
| `Budget.available(self, reserve=0.0)` | [L28](../archive/benchmarks/mnist/runtime.py#L28) |  |
| `Budget.phase(self, name)` | [L36](../archive/benchmarks/mnist/runtime.py#L36) |  |
| `Budget.record(self, completed)` | [L45](../archive/benchmarks/mnist/runtime.py#L45) |  |
| `batches(n, size=1024)` | [L53](../archive/benchmarks/mnist/runtime.py#L53) |  |
| `softmax(logits)` | [L58](../archive/benchmarks/mnist/runtime.py#L58) |  |
| `classification(proba, labels)` | [L64](../archive/benchmarks/mnist/runtime.py#L64) |  |
| `batched_predict(predict, images, size=1024)` | [L71](../archive/benchmarks/mnist/runtime.py#L71) |  |

#### [`benchmarks/mnist/teacher.py`](../archive/benchmarks/mnist/teacher.py)

Source fingerprint `51e0804d5759`.

A reproducible 784–64–10 ReLU MLP and its observable activations.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Teacher` | [L17](../archive/benchmarks/mnist/teacher.py#L17) |  |
| `Teacher.arrays(self)` | [L23](../archive/benchmarks/mnist/teacher.py#L23) |  |
| `Teacher.preactivate(self, images)` | [L26](../archive/benchmarks/mnist/teacher.py#L26) |  |
| `Teacher.activations(self, images)` | [L29](../archive/benchmarks/mnist/teacher.py#L29) |  |
| `Teacher.logits(self, images)` | [L32](../archive/benchmarks/mnist/teacher.py#L32) |  |
| `Teacher.predict(self, images)` | [L35](../archive/benchmarks/mnist/teacher.py#L35) |  |
| `Teacher.observe(self, images)` | [L38](../archive/benchmarks/mnist/teacher.py#L38) |  |
| `Teacher.save(self, path)` | [L46](../archive/benchmarks/mnist/teacher.py#L46) |  |
| `@classmethod Teacher.load(cls, path)` | [L51](../archive/benchmarks/mnist/teacher.py#L51) |  |
| `train(observations, seed, budget)` | [L56](../archive/benchmarks/mnist/teacher.py#L56) |  |

</details>

### Historical versioned benchmark scripts

<details>
<summary>Show 53 Python modules</summary>

#### [`benchmarks/throughput/control.py`](../archive/benchmarks/throughput/control.py)

Source fingerprint `2047ae698cf7`.

Audit the cost and trajectory effect of the existing consolidation switch.

| Declaration | Source | Summary |
| --- | --- | --- |
| `main()` | [L10](../archive/benchmarks/throughput/control.py#L10) |  |

#### [`benchmarks/throughput/figures.py`](../archive/benchmarks/throughput/figures.py)

Source fingerprint `d8662e77f3fd`.

Build learning, candidate funnel, CPU and RSS plots from frozen audit records.

| Declaration | Source | Summary |
| --- | --- | --- |
| `intervals(rows)` | [L14](../archive/benchmarks/throughput/figures.py#L14) |  |
| `grid(axes)` | [L35](../archive/benchmarks/throughput/figures.py#L35) |  |
| `learning(output)` | [L40](../archive/benchmarks/throughput/figures.py#L40) |  |
| `recovered_learning(output)` | [L67](../archive/benchmarks/throughput/figures.py#L67) |  |
| `profile(output)` | [L85](../archive/benchmarks/throughput/figures.py#L85) |  |
| `replay(output)` | [L105](../archive/benchmarks/throughput/figures.py#L105) |  |
| `main()` | [L130](../archive/benchmarks/throughput/figures.py#L130) |  |

#### [`benchmarks/throughput/historical.py`](../archive/benchmarks/throughput/historical.py)

Source fingerprint `d93fccb04529`.

Tabulate recorded learning and count distinct pipeline events without imputation.

| Declaration | Source | Summary |
| --- | --- | --- |
| `sum_known(values, names)` | [L95](../archive/benchmarks/throughput/historical.py#L95) |  |
| `prefixed(counts, prefix, allowed=METHODS)` | [L100](../archive/benchmarks/throughput/historical.py#L100) |  |
| `partition_counters(record)` | [L105](../archive/benchmarks/throughput/historical.py#L105) |  |
| `derive(record, checkpoint=None, profile=None)` | [L116](../archive/benchmarks/throughput/historical.py#L116) |  |
| `derive.z(caches, key)` | [L124](../archive/benchmarks/throughput/historical.py#L124) |  |
| `normalized_metrics(record)` | [L182](../archive/benchmarks/throughput/historical.py#L182) |  |
| `archived_records(root)` | [L199](../archive/benchmarks/throughput/historical.py#L199) |  |
| `tracking(name, training, metrics, history, signal, evaluation, *, regime, profile=None)` | [L218](../archive/benchmarks/throughput/historical.py#L218) |  |
| `recovered_records(out)` | [L233](../archive/benchmarks/throughput/historical.py#L233) |  |
| `matched_records(out)` | [L247](../archive/benchmarks/throughput/historical.py#L247) |  |
| `write_counts(out, groups)` | [L263](../archive/benchmarks/throughput/historical.py#L263) |  |
| `write_recovered_checkpoints(out, runs)` | [L289](../archive/benchmarks/throughput/historical.py#L289) |  |
| `write_recovered_checkpoints.fmt(value, spec)` | [L295](../archive/benchmarks/throughput/historical.py#L295) |  |
| `main()` | [L315](../archive/benchmarks/throughput/historical.py#L315) |  |

#### [`benchmarks/throughput/instrument.py`](../archive/benchmarks/throughput/instrument.py)

Source fingerprint `4c702bb64548`.

Opt-in instrumentation in the benchmark process, never imported by the learner.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Monitor` | [L16](../archive/benchmarks/throughput/instrument.py#L16) |  |
| `Monitor.__init__(self)` | [L17](../archive/benchmarks/throughput/instrument.py#L17) |  |
| `Monitor.span(self, name)` | [L32](../archive/benchmarks/throughput/instrument.py#L32) |  |
| `Monitor.patch(self, obj, name, replacement)` | [L46](../archive/benchmarks/throughput/instrument.py#L46) |  |
| `Monitor.timed(self, obj, name, label)` | [L51](../archive/benchmarks/throughput/instrument.py#L51) |  |
| `Monitor.timed.wrap(original)` | [L52](../archive/benchmarks/throughput/instrument.py#L52) |  |
| `Monitor.timed.wrap.wrapped(*args, **kwargs)` | [L54](../archive/benchmarks/throughput/instrument.py#L54) |  |
| `Monitor.install(self)` | [L60](../archive/benchmarks/throughput/instrument.py#L60) |  |
| `Monitor.install.phase(original)` | [L63](../archive/benchmarks/throughput/instrument.py#L63) |  |
| `Monitor.install.phase.wrapped(budget, name)` | [L65](../archive/benchmarks/throughput/instrument.py#L65) |  |
| `Monitor.install.investigate(original)` | [L72](../archive/benchmarks/throughput/instrument.py#L72) |  |
| `Monitor.install.investigate.wrapped(search, item)` | [L73](../archive/benchmarks/throughput/instrument.py#L73) |  |
| `Monitor.install.fit(original)` | [L86](../archive/benchmarks/throughput/instrument.py#L86) |  |
| `Monitor.install.fit.wrapped(ctx, move)` | [L87](../archive/benchmarks/throughput/instrument.py#L87) |  |
| `Monitor.install.compare(original)` | [L108](../archive/benchmarks/throughput/instrument.py#L108) |  |
| `Monitor.install.compare.wrapped(search, member, site, move, expression)` | [L109](../archive/benchmarks/throughput/instrument.py#L109) |  |
| `Monitor.install.paired(original)` | [L129](../archive/benchmarks/throughput/instrument.py#L129) |  |
| `Monitor.install.paired.wrapped(*args, **kwargs)` | [L130](../archive/benchmarks/throughput/instrument.py#L130) |  |
| `Monitor.install.observe(original)` | [L135](../archive/benchmarks/throughput/instrument.py#L135) |  |
| `Monitor.install.observe.wrapped(search, member, child, site, proposal, item)` | [L136](../archive/benchmarks/throughput/instrument.py#L136) |  |
| `Monitor.install.execution(original)` | [L144](../archive/benchmarks/throughput/instrument.py#L144) |  |
| `Monitor.install.execution.wrapped(plan, observations, profile, probabilities)` | [L145](../archive/benchmarks/throughput/instrument.py#L145) |  |
| `Monitor.install.lower(original)` | [L158](../archive/benchmarks/throughput/instrument.py#L158) |  |
| `Monitor.install.lower.wrapped(expr)` | [L159](../archive/benchmarks/throughput/instrument.py#L159) |  |
| `Monitor.install.checkpoint(original)` | [L166](../archive/benchmarks/throughput/instrument.py#L166) |  |
| `Monitor.install.checkpoint.wrapped(search, scheduled, *args, **kwargs)` | [L167](../archive/benchmarks/throughput/instrument.py#L167) |  |
| `Monitor.stop(self)` | [L206](../archive/benchmarks/throughput/instrument.py#L206) |  |
| `Monitor.record(self)` | [L212](../archive/benchmarks/throughput/instrument.py#L212) |  |

#### [`benchmarks/throughput/interventions.py`](../archive/benchmarks/throughput/interventions.py)

Source fingerprint `e06d32025546`.

Isolate two known-executable evaluation choices without altering production.

| Declaration | Source | Summary |
| --- | --- | --- |
| `static_subset(node)` | [L19](../archive/benchmarks/throughput/interventions.py#L19) |  |
| `run(fixture_path, completed_path, output, dataset)` | [L27](../archive/benchmarks/throughput/interventions.py#L27) |  |
| `run.value(context, node)` | [L50](../archive/benchmarks/throughput/interventions.py#L50) |  |
| `main()` | [L77](../archive/benchmarks/throughput/interventions.py#L77) |  |

#### [`benchmarks/throughput/legacy.py`](../archive/benchmarks/throughput/legacy.py)

Source fingerprint `65835627c9f7`.

Rerun the preserved v5.5 executable and time archived MNIST executables.

| Declaration | Source | Summary |
| --- | --- | --- |
| `exact(directory)` | [L23](../archive/benchmarks/throughput/legacy.py#L23) |  |
| `exact.once()` | [L33](../archive/benchmarks/throughput/legacy.py#L33) |  |
| `portable(directory, dataset)` | [L69](../archive/benchmarks/throughput/legacy.py#L69) |  |
| `main()` | [L112](../archive/benchmarks/throughput/legacy.py#L112) |  |

#### [`benchmarks/throughput/phase_run.py`](../archive/benchmarks/throughput/phase_run.py)

Source fingerprint `2267dff07112`.

Run the phase timers and counters without continuous Python call profiling.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class PhaseMonitor(instrument.Monitor)` | [L10](../archive/benchmarks/throughput/phase_run.py#L10) |  |
| `PhaseMonitor.install(self)` | [L11](../archive/benchmarks/throughput/phase_run.py#L11) |  |
| `main()` | [L16](../archive/benchmarks/throughput/phase_run.py#L16) |  |

#### [`benchmarks/throughput/replay.py`](../archive/benchmarks/throughput/replay.py)

Source fingerprint `5e0efe2fb47f`.

Fixed-work MNIST fitting and comparison replay with frozen candidate recipes.

| Declaration | Source | Summary |
| --- | --- | --- |
| `freeze(fixture, trajectory)` | [L31](../archive/benchmarks/throughput/replay.py#L31) |  |
| `freeze.static(node)` | [L36](../archive/benchmarks/throughput/replay.py#L36) |  |
| `build(root, x, y, partition=None, current=None)` | [L56](../archive/benchmarks/throughput/replay.py#L56) |  |
| `fit_batch(root, x, y, moves, policy)` | [L63](../archive/benchmarks/throughput/replay.py#L63) |  |
| `fit_batch.requirement(size)` | [L67](../archive/benchmarks/throughput/replay.py#L67) |  |
| `fit_batch.fitted(ctx, move)` | [L79](../archive/benchmarks/throughput/replay.py#L79) |  |
| `grouped_batch(q, p, codes, maximum)` | [L118](../archive/benchmarks/throughput/replay.py#L118) |  |
| `batched_fit(root, x, y, moves)` | [L141](../archive/benchmarks/throughput/replay.py#L141) |  |
| `benchmark(function, repeats=REPEATS)` | [L165](../archive/benchmarks/throughput/replay.py#L165) |  |
| `compare_sets(left, right, evaluate)` | [L181](../archive/benchmarks/throughput/replay.py#L181) |  |
| `dispatch_check(full, callback, size)` | [L195](../archive/benchmarks/throughput/replay.py#L195) |  |
| `verification(root, expressions, planned, x, y, *, execution, look)` | [L201](../archive/benchmarks/throughput/replay.py#L201) |  |
| `verification.pair(block, expression, plan)` | [L206](../archive/benchmarks/throughput/replay.py#L206) |  |
| `verification.complete(block)` | [L241](../archive/benchmarks/throughput/replay.py#L241) |  |
| `agreement(left, right)` | [L258](../archive/benchmarks/throughput/replay.py#L258) |  |
| `observations(fixture, dataset)` | [L271](../archive/benchmarks/throughput/replay.py#L271) |  |
| `candidate_moves(fixture)` | [L278](../archive/benchmarks/throughput/replay.py#L278) |  |
| `freeze_completed(fixtures, output, dataset)` | [L282](../archive/benchmarks/throughput/replay.py#L282) |  |
| `tracked_memory(root, x, y, moves)` | [L302](../archive/benchmarks/throughput/replay.py#L302) |  |
| `run(fixtures, completed, output, dataset, label, memory)` | [L341](../archive/benchmarks/throughput/replay.py#L341) |  |
| `run.prepare()` | [L364](../archive/benchmarks/throughput/replay.py#L364) |  |
| `run.plain(profile)` | [L377](../archive/benchmarks/throughput/replay.py#L377) |  |
| `main()` | [L400](../archive/benchmarks/throughput/replay.py#L400) |  |

#### [`benchmarks/throughput/rerun_legacy.py`](../archive/benchmarks/throughput/rerun_legacy.py)

Source fingerprint `ea27688cfaac`.

Run digest-verified historical learners without changing the active source.

| Declaration | Source | Summary |
| --- | --- | --- |
| `restore(tag, destination)` | [L74](../archive/benchmarks/throughput/rerun_legacy.py#L74) |  |
| `main()` | [L95](../archive/benchmarks/throughput/rerun_legacy.py#L95) |  |

#### [`benchmarks/throughput/train.py`](../archive/benchmarks/throughput/train.py)

Source fingerprint `4d72336cb35c`.

Run a 30-CPU-second raw MNIST trajectory and score its frozen programs.

| Declaration | Source | Summary |
| --- | --- | --- |
| `training_arrays(dataset)` | [L17](../archive/benchmarks/throughput/train.py#L17) |  |
| `train(out, dataset, version, profile)` | [L23](../archive/benchmarks/throughput/train.py#L23) |  |
| `train.capture(self, *args)` | [L34](../archive/benchmarks/throughput/train.py#L34) |  |
| `score(out, dataset)` | [L92](../archive/benchmarks/throughput/train.py#L92) |  |
| `main()` | [L118](../archive/benchmarks/throughput/train.py#L118) |  |

#### [`benchmarks/v61/figures.py`](../archive/benchmarks/v61/figures.py)

Source fingerprint `61a88fdf2ce3`.

Render frozen MNIST diagnostics as reproducible scientific plots.

| Declaration | Source | Summary |
| --- | --- | --- |
| `curves(output)` | [L22](../archive/benchmarks/v61/figures.py#L22) |  |
| `calibration(output)` | [L50](../archive/benchmarks/v61/figures.py#L50) |  |
| `evidence(output, images)` | [L70](../archive/benchmarks/v61/figures.py#L70) |  |
| `main()` | [L102](../archive/benchmarks/v61/figures.py#L102) |  |

#### [`benchmarks/v61/inspection.py`](../archive/benchmarks/v61/inspection.py)

Source fingerprint `91f719f91915`.

Inspect actual learned expressions and the native programs they lower to.

| Declaration | Source | Summary |
| --- | --- | --- |
| `walk(node, depth=1)` | [L15](../archive/benchmarks/v61/inspection.py#L15) |  |
| `additive(node)` | [L22](../archive/benchmarks/v61/inspection.py#L22) |  |
| `skeleton(node)` | [L28](../archive/benchmarks/v61/inspection.py#L28) |  |
| `named_shape(node)` | [L32](../archive/benchmarks/v61/inspection.py#L32) |  |
| `storage(plan)` | [L37](../archive/benchmarks/v61/inspection.py#L37) |  |
| `structure(node)` | [L55](../archive/benchmarks/v61/inspection.py#L55) |  |
| `active(node, image)` | [L82](../archive/benchmarks/v61/inspection.py#L82) | One-row explanation with native-equivalent lazy routes. |
| `active.visit(part)` | [L87](../archive/benchmarks/v61/inspection.py#L87) |  |
| `trace_predictions(root, observations, teacher)` | [L115](../archive/benchmarks/v61/inspection.py#L115) |  |
| `trace_predictions.correct_and_loss(logits)` | [L151](../archive/benchmarks/v61/inspection.py#L151) |  |
| `native_timing(plan, images, count)` | [L165](../archive/benchmarks/v61/inspection.py#L165) | Median warm timing of the wrapper and kernel on the same input. |
| `calibration(output, images)` | [L194](../archive/benchmarks/v61/inspection.py#L194) |  |
| `segmented_cost(output, images)` | [L218](../archive/benchmarks/v61/inspection.py#L218) | Microbench paired plans and route cohorts on development observations. |
| `archived_model(arm)` | [L247](../archive/benchmarks/v61/inspection.py#L247) |  |
| `acquired_analysis(output, history)` | [L256](../archive/benchmarks/v61/inspection.py#L256) |  |
| `abstraction(models, archive)` | [L276](../archive/benchmarks/v61/inspection.py#L276) |  |
| `inspect(output, observations, probabilities)` | [L299](../archive/benchmarks/v61/inspection.py#L299) |  |

#### [`benchmarks/v65/figures.py`](../archive/benchmarks/v65/figures.py)

Source fingerprint `ffa5106eb0da`.

Summarize the frozen comparisons and render publication-ready PNG figures.

| Declaration | Source | Summary |
| --- | --- | --- |
| `curves(output)` | [L21](../archive/benchmarks/v65/figures.py#L21) |  |
| `summaries(output)` | [L40](../archive/benchmarks/v65/figures.py#L40) |  |
| `task_comparison(output, study)` | [L69](../archive/benchmarks/v65/figures.py#L69) |  |
| `main()` | [L98](../archive/benchmarks/v65/figures.py#L98) |  |

#### [`benchmarks/v65/fixed_work.py`](../archive/benchmarks/v65/fixed_work.py)

Source fingerprint `1d870574317c`.

Compare grouped CPU fitting with the observation-based reference.

| Declaration | Source | Summary |
| --- | --- | --- |
| `fixture()` | [L23](../archive/benchmarks/v65/fixed_work.py#L23) |  |
| `replay(args)` | [L47](../archive/benchmarks/v65/fixed_work.py#L47) |  |
| `compare(output)` | [L77](../archive/benchmarks/v65/fixed_work.py#L77) |  |
| `main()` | [L98](../archive/benchmarks/v65/fixed_work.py#L98) |  |

#### [`benchmarks/v65/problems.py`](../archive/benchmarks/v65/problems.py)

Source fingerprint `ee550bd49d6d`.

Frozen generators for the conditional and transfer comparisons.

| Declaration | Source | Summary |
| --- | --- | --- |
| `structural(index, split)` | [L11](../archive/benchmarks/v65/problems.py#L11) |  |
| `transfer(index, split, donor)` | [L18](../archive/benchmarks/v65/problems.py#L18) |  |

#### [`benchmarks/v7/common.py`](../archive/benchmarks/v7/common.py)

Source fingerprint `bf25ffe98de2`.

Native program structure accounting retained by the v8 study.

| Declaration | Source | Summary |
| --- | --- | --- |
| `structure(node)` | [L10](../archive/benchmarks/v7/common.py#L10) |  |

#### [`benchmarks/v7/figures.py`](../archive/benchmarks/v7/figures.py)

Source fingerprint `e0a4749613ff`.

Render frozen v7 learning and acquisition measurements.

| Declaration | Source | Summary |
| --- | --- | --- |
| `mnist(output)` | [L18](../archive/benchmarks/v7/figures.py#L18) |  |
| `language(output)` | [L42](../archive/benchmarks/v7/figures.py#L42) |  |
| `main()` | [L73](../archive/benchmarks/v7/figures.py#L73) |  |

#### [`benchmarks/v7/inversion.py`](../archive/benchmarks/v7/inversion.py)

Source fingerprint `651ba4825e58`.

Fixed-work forward versus backward construction on independent noisy observations.

| Declaration | Source | Summary |
| --- | --- | --- |
| `sample(case, seed, split)` | [L32](../archive/benchmarks/v7/inversion.py#L32) | The fit, score, validation, and test draws have independent random streams. |
| `measure(timer, bucket, fn)` | [L53](../archive/benchmarks/v7/inversion.py#L53) |  |
| `metric(node, x, y, task)` | [L61](../archive/benchmarks/v7/inversion.py#L61) |  |
| `fit_affine_forward(values, target, known)` | [L69](../archive/benchmarks/v7/inversion.py#L69) | Fit from the complete prediction basis, retaining the same two free parameters. |
| `thresholds(values)` | [L75](../archive/benchmarks/v7/inversion.py#L75) | The two constant choices and every predictor-distinct interior cut. |
| `solve(case, mode, seed, fit, score, validation)` | [L82](../archive/benchmarks/v7/inversion.py#L82) |  |
| `solve.derive(op, parent, known)` | [L94](../archive/benchmarks/v7/inversion.py#L94) |  |
| `solve.inspect(node)` | [L100](../archive/benchmarks/v7/inversion.py#L100) |  |
| `solve.scalar_choices()` | [L110](../archive/benchmarks/v7/inversion.py#L110) |  |
| `solve.gate_choices()` | [L141](../archive/benchmarks/v7/inversion.py#L141) |  |
| `solve.gate_choices.build(guard)` | [L148](../archive/benchmarks/v7/inversion.py#L148) |  |
| `solve.gate_choices.forecast(mask)` | [L151](../archive/benchmarks/v7/inversion.py#L151) |  |
| `solve.gate_choices.loss(out)` | [L154](../archive/benchmarks/v7/inversion.py#L154) |  |
| `solve.gate_choices.build(guard)` | [L163](../archive/benchmarks/v7/inversion.py#L163) |  |
| `solve.gate_choices.forecast(mask)` | [L166](../archive/benchmarks/v7/inversion.py#L166) |  |
| `solve.gate_choices.loss(out)` | [L169](../archive/benchmarks/v7/inversion.py#L169) |  |
| `solve.gate_choices.enumerate_cuts()` | [L181](../archive/benchmarks/v7/inversion.py#L181) |  |
| `main()` | [L198](../archive/benchmarks/v7/inversion.py#L198) |  |

#### [`benchmarks/v7/structure.py`](../archive/benchmarks/v7/structure.py)

Source fingerprint `b432ce7118e7`.

Frozen nested conditional generator reused by RCA v8.

| Declaration | Source | Summary |
| --- | --- | --- |
| `nested(split)` | [L8](../archive/benchmarks/v7/structure.py#L8) |  |

#### [`benchmarks/v8/construction_diagnostics.py`](../archive/benchmarks/v8/construction_diagnostics.py)

Source fingerprint `c75fcce01c9a`.

Matched local construction work with independent fitting and scoring observations.

| Declaration | Source | Summary |
| --- | --- | --- |
| `observations(case, seed, split)` | [L36](../archive/benchmarks/v8/construction_diagnostics.py#L36) |  |
| `initial(case, y, task)` | [L60](../archive/benchmarks/v8/construction_diagnostics.py#L60) |  |
| `class FixedSite` | [L72](../archive/benchmarks/v8/construction_diagnostics.py#L72) | Expose the production family allocator to one controlled edit requirement. |
| `FixedSite.__init__(self, task, y, seed, inversion)` | [L78](../archive/benchmarks/v8/construction_diagnostics.py#L78) |  |
| `FixedSite.read(self)` | [L86](../archive/benchmarks/v8/construction_diagnostics.py#L86) |  |
| `measure(root, observations, task)` | [L92](../archive/benchmarks/v8/construction_diagnostics.py#L92) |  |
| `solve(case, mode, seed, fit, score, val)` | [L101](../archive/benchmarks/v8/construction_diagnostics.py#L101) |  |
| `main()` | [L159](../archive/benchmarks/v8/construction_diagnostics.py#L159) |  |

#### [`benchmarks/v8/development.py`](../archive/benchmarks/v8/development.py)

Source fingerprint `259cd9e45ca0`.

Matched-CPU v8 evidence and population controls with frozen learned programs.

| Declaration | Source | Summary |
| --- | --- | --- |
| `class Arm` | [L26](../archive/benchmarks/v8/development.py#L26) |  |
| `@property Arm.name(self)` | [L33](../archive/benchmarks/v8/development.py#L33) |  |
| `experiment_arms(suite)` | [L37](../archive/benchmarks/v8/development.py#L37) |  |
| `observations(problem, seed, split)` | [L50](../archive/benchmarks/v8/development.py#L50) |  |
| `barrier_reference(seed)` | [L71](../archive/benchmarks/v8/development.py#L71) |  |
| `protocol_for(arms, cpu, wall)` | [L81](../archive/benchmarks/v8/development.py#L81) |  |
| `train(output, cpu, wall, arms)` | [L88](../archive/benchmarks/v8/development.py#L88) |  |
| `design_from_protocol(output)` | [L123](../archive/benchmarks/v8/development.py#L123) |  |
| `validated_paths(output, arms)` | [L131](../archive/benchmarks/v8/development.py#L131) |  |
| `lineage(population)` | [L144](../archive/benchmarks/v8/development.py#L144) |  |
| `evaluate(output)` | [L165](../archive/benchmarks/v8/development.py#L165) |  |
| `plot(output, report)` | [L197](../archive/benchmarks/v8/development.py#L197) |  |
| `main()` | [L232](../archive/benchmarks/v8/development.py#L232) |  |

#### [`benchmarks/v8/evidence_diagnostics.py`](../archive/benchmarks/v8/evidence_diagnostics.py)

Source fingerprint `daf87ddf60a6`.

Frozen and controlled experiments for the v8 observation policies.

| Declaration | Source | Summary |
| --- | --- | --- |
| `stream(seed, split)` | [L31](../archive/benchmarks/v8/evidence_diagnostics.py#L31) |  |
| `frozen_pairs()` | [L35](../archive/benchmarks/v8/evidence_diagnostics.py#L35) |  |
| `replay_data(seed, size, split)` | [L57](../archive/benchmarks/v8/evidence_diagnostics.py#L57) |  |
| `replay(seed)` | [L65](../archive/benchmarks/v8/evidence_diagnostics.py#L65) |  |
| `replay.compare(full)` | [L71](../archive/benchmarks/v8/evidence_diagnostics.py#L71) |  |
| `replay.compare.block(rows)` | [L72](../archive/benchmarks/v8/evidence_diagnostics.py#L72) |  |
| `fitting_data(seed, case, size, split)` | [L103](../archive/benchmarks/v8/evidence_diagnostics.py#L103) |  |
| `freeze_fit_model(case, parameters)` | [L120](../archive/benchmarks/v8/evidence_diagnostics.py#L120) |  |
| `fitting_case(seed, case, size)` | [L135](../archive/benchmarks/v8/evidence_diagnostics.py#L135) |  |
| `controlled()` | [L180](../archive/benchmarks/v8/evidence_diagnostics.py#L180) |  |
| `retrospective(frozen)` | [L204](../archive/benchmarks/v8/evidence_diagnostics.py#L204) |  |
| `run(output)` | [L229](../archive/benchmarks/v8/evidence_diagnostics.py#L229) |  |
| `main()` | [L270](../archive/benchmarks/v8/evidence_diagnostics.py#L270) |  |

#### [`benchmarks/v8/figures.py`](../archive/benchmarks/v8/figures.py)

Source fingerprint `bbc06e3f0ab3`.

Plot frozen learning and scaling records for RCA v8.

| Declaration | Source | Summary |
| --- | --- | --- |
| `save(fig, path)` | [L23](../archive/benchmarks/v8/figures.py#L23) |  |
| `image_curves(root)` | [L28](../archive/benchmarks/v8/figures.py#L28) |  |
| `organization_curves(root)` | [L54](../archive/benchmarks/v8/figures.py#L54) |  |
| `scaling(root)` | [L80](../archive/benchmarks/v8/figures.py#L80) |  |
| `evidence_scaling(root)` | [L106](../archive/benchmarks/v8/figures.py#L106) |  |
| `main()` | [L131](../archive/benchmarks/v8/figures.py#L131) |  |

#### [`benchmarks/v8/language_consolidation.py`](../archive/benchmarks/v8/language_consolidation.py)

Source fingerprint `c10abf7754dc`.

Test whether consolidation-sourced definitions help on a fresh signed contrast.

| Declaration | Source | Summary |
| --- | --- | --- |
| `comparison(output)` | [L14](../archive/benchmarks/v8/language_consolidation.py#L14) |  |
| `main()` | [L66](../archive/benchmarks/v8/language_consolidation.py#L66) |  |

#### [`benchmarks/v8/language_diagnostics.py`](../archive/benchmarks/v8/language_diagnostics.py)

Source fingerprint `166e7d94e566`.

Freeze and run the v8 coherent-witness and language-activation diagnostics.

| Declaration | Source | Summary |
| --- | --- | --- |
| `at(index)` | [L20](../archive/benchmarks/v8/language_diagnostics.py#L20) |  |
| `motif(a, b)` | [L24](../archive/benchmarks/v8/language_diagnostics.py#L24) |  |
| `expressions()` | [L28](../archive/benchmarks/v8/language_diagnostics.py#L28) |  |
| `corpus(seed)` | [L48](../archive/benchmarks/v8/language_diagnostics.py#L48) |  |
| `run_witnesses(frozen)` | [L56](../archive/benchmarks/v8/language_diagnostics.py#L56) |  |
| `supplied_library(size)` | [L88](../archive/benchmarks/v8/language_diagnostics.py#L88) |  |
| `retrieval_data(seed, split)` | [L108](../archive/benchmarks/v8/language_diagnostics.py#L108) |  |
| `fit_affine(node, x, y)` | [L115](../archive/benchmarks/v8/language_diagnostics.py#L115) |  |
| `run_activation(frozen)` | [L125](../archive/benchmarks/v8/language_diagnostics.py#L125) |  |
| `run_activation.gain(_node, values)` | [L136](../archive/benchmarks/v8/language_diagnostics.py#L136) |  |
| `diagnostic(output)` | [L159](../archive/benchmarks/v8/language_diagnostics.py#L159) |  |
| `main()` | [L186](../archive/benchmarks/v8/language_diagnostics.py#L186) |  |

#### [`benchmarks/v8/language_oracle_recheck.py`](../archive/benchmarks/v8/language_oracle_recheck.py)

Source fingerprint `94f1bc1fae66`.

Recheck whether the final scheduler reaches a supplied template.

| Declaration | Source | Summary |
| --- | --- | --- |
| `run(output)` | [L14](../archive/benchmarks/v8/language_oracle_recheck.py#L14) |  |
| `main()` | [L55](../archive/benchmarks/v8/language_oracle_recheck.py#L55) |  |

#### [`benchmarks/v8/language_transfer.py`](../archive/benchmarks/v8/language_transfer.py)

Source fingerprint `d2c10c062e43`.

Learn donor programs and measure frozen downstream computational transfer.

| Declaration | Source | Summary |
| --- | --- | --- |
| `signed(a, b)` | [L25](../archive/benchmarks/v8/language_transfer.py#L25) |  |
| `specification()` | [L29](../archive/benchmarks/v8/language_transfer.py#L29) |  |
| `observations(protocol, task, split)` | [L60](../archive/benchmarks/v8/language_transfer.py#L60) |  |
| `captures(exprs, task)` | [L76](../archive/benchmarks/v8/language_transfer.py#L76) |  |
| `run_task(protocol, task, label, library, cpu, *, abstract)` | [L84](../archive/benchmarks/v8/language_transfer.py#L84) |  |
| `acquire(protocol, tasks, library, *, label)` | [L113](../archive/benchmarks/v8/language_transfer.py#L113) |  |
| `active_offset(record)` | [L122](../archive/benchmarks/v8/language_transfer.py#L122) |  |
| `transfer(output)` | [L131](../archive/benchmarks/v8/language_transfer.py#L131) |  |
| `main()` | [L182](../archive/benchmarks/v8/language_transfer.py#L182) |  |

#### [`benchmarks/v8/mnist.py`](../archive/benchmarks/v8/mnist.py)

Source fingerprint `4e622e8f066d`.

Freeze and evaluate raw MNIST developmental programs.

| Declaration | Source | Summary |
| --- | --- | --- |
| `identity()` | [L25](../archive/benchmarks/v8/mnist.py#L25) |  |
| `freeze(arms, output, dataset, smoke, setup)` | [L30](../archive/benchmarks/v8/mnist.py#L30) |  |
| `retrospective(arms, output, dataset, smoke)` | [L66](../archive/benchmarks/v8/mnist.py#L66) |  |
| `main()` | [L95](../archive/benchmarks/v8/mnist.py#L95) |  |

#### [`benchmarks/v8/organization.py`](../archive/benchmarks/v8/organization.py)

Source fingerprint `dbff4c09cc19`.

Controlled structural frontier and continuing learning from one frozen program.

| Declaration | Source | Summary |
| --- | --- | --- |
| `large_program()` | [L32](../archive/benchmarks/v8/organization.py#L32) |  |
| `large_observations(seed, split, reference)` | [L43](../archive/benchmarks/v8/organization.py#L43) |  |
| `ordinary(split)` | [L49](../archive/benchmarks/v8/organization.py#L49) |  |
| `nested_five(split)` | [L56](../archive/benchmarks/v8/organization.py#L56) |  |
| `frontier(output, protocol)` | [L66](../archive/benchmarks/v8/organization.py#L66) |  |
| `trajectories(output, protocol)` | [L106](../archive/benchmarks/v8/organization.py#L106) |  |
| `main()` | [L133](../archive/benchmarks/v8/organization.py#L133) |  |

#### [`benchmarks/v81/abstraction.py`](../archive/benchmarks/v81/abstraction.py)

Source fingerprint `cdc3ce93287c`.

Replay coherent witnesses and follow narrow acquired language through the agenda.

| Declaration | Source | Summary |
| --- | --- | --- |
| `episode(protocol, task, label, library, *, abstract)` | [L23](../archive/benchmarks/v81/abstraction.py#L23) |  |
| `template_stats(language)` | [L63](../archive/benchmarks/v81/abstraction.py#L63) |  |
| `study(output, cpu, wall)` | [L78](../archive/benchmarks/v81/abstraction.py#L78) |  |
| `main()` | [L126](../archive/benchmarks/v81/abstraction.py#L126) |  |

#### [`benchmarks/v81/activation.py`](../archive/benchmarks/v81/activation.py)

Source fingerprint `abe60c4f6b41`.

Autonomous activation of the archived lag-five language in novel clients.

| Declaration | Source | Summary |
| --- | --- | --- |
| `train_trial(specification, task, seed, mode, archive, settings)` | [L22](../archive/benchmarks/v81/activation.py#L22) |  |
| `run(output, allowance, development, conditional=False)` | [L65](../archive/benchmarks/v81/activation.py#L65) |  |
| `main()` | [L131](../archive/benchmarks/v81/activation.py#L131) |  |

#### [`benchmarks/v81/activation_ancestry.py`](../archive/benchmarks/v81/activation_ancestry.py)

Source fingerprint `a0398300f3b1`.

Check whether acquired expressions in frozen programs came from accepted ancestors.

| Declaration | Source | Summary |
| --- | --- | --- |
| `audit(base)` | [L11](../archive/benchmarks/v81/activation_ancestry.py#L11) |  |
| `main()` | [L65](../archive/benchmarks/v81/activation_ancestry.py#L65) |  |

#### [`benchmarks/v81/activation_v8.py`](../archive/benchmarks/v81/activation_v8.py)

Source fingerprint `5e704ab71203`.

Trace the final v8 allocator and directly service one archived supplied definition.

| Declaration | Source | Summary |
| --- | --- | --- |
| `known_definition(lib)` | [L31](../archive/benchmarks/v81/activation_v8.py#L31) |  |
| `source_files()` | [L35](../archive/benchmarks/v81/activation_v8.py#L35) |  |
| `evidence(search, library, task)` | [L42](../archive/benchmarks/v81/activation_v8.py#L42) |  |
| `nodes_of(edit)` | [L65](../archive/benchmarks/v81/activation_v8.py#L65) |  |
| `replay_allocator(x, y, protocol, task, definitions, control, cpu)` | [L69](../archive/benchmarks/v81/activation_v8.py#L69) |  |
| `replay_allocator.record_choice(context, available)` | [L89](../archive/benchmarks/v81/activation_v8.py#L89) |  |
| `replay_allocator.force_first(context, available)` | [L126](../archive/benchmarks/v81/activation_v8.py#L126) |  |
| `replay_allocator.detail(family, search, site, level, context, cap)` | [L134](../archive/benchmarks/v81/activation_v8.py#L134) |  |
| `direct_diagnostics(x, y, protocol, definitions, task)` | [L171](../archive/benchmarks/v81/activation_v8.py#L171) |  |
| `run(output, cpu)` | [L218](../archive/benchmarks/v81/activation_v8.py#L218) |  |
| `main()` | [L253](../archive/benchmarks/v81/activation_v8.py#L253) |  |

#### [`benchmarks/v81/consolidation.py`](../archive/benchmarks/v81/consolidation.py)

Source fingerprint `b891220d4a02`.

Service a frozen nonadjacent shared-guard group through the common agenda.

| Declaration | Source | Summary |
| --- | --- | --- |
| `train(output, seconds, wall_factor, setup)` | [L19](../archive/benchmarks/v81/consolidation.py#L19) |  |
| `retrospective(output)` | [L54](../archive/benchmarks/v81/consolidation.py#L54) |  |
| `main()` | [L83](../archive/benchmarks/v81/consolidation.py#L83) |  |

#### [`benchmarks/v81/figures.py`](../archive/benchmarks/v81/figures.py)

Source fingerprint `9fe3d7f3d656`.

Render raw MNIST protected checkpoints against CPU time and native size.

| Declaration | Source | Summary |
| --- | --- | --- |
| `main()` | [L22](../archive/benchmarks/v81/figures.py#L22) |  |

#### [`benchmarks/v81/mnist.py`](../archive/benchmarks/v81/mnist.py)

Source fingerprint `7639418e0083`.

Freeze and evaluate matched process-CPU raw MNIST arms.

| Declaration | Source | Summary |
| --- | --- | --- |
| `train(output, dataset, arms, cpu, safety, smoke, setup)` | [L24](../archive/benchmarks/v81/mnist.py#L24) |  |
| `retrospective(output, dataset, arms, smoke)` | [L57](../archive/benchmarks/v81/mnist.py#L57) |  |
| `main()` | [L89](../archive/benchmarks/v81/mnist.py#L89) |  |

#### [`benchmarks/v81/persistence.py`](../archive/benchmarks/v81/persistence.py)

Source fingerprint `af8dab44a87a`.

Replay pending investigations across successful root changes with fixed work.

| Declaration | Source | Summary |
| --- | --- | --- |
| `data()` | [L21](../archive/benchmarks/v81/persistence.py#L21) |  |
| `replay(stable, template, x, y, slopes, total, work_cost, revision_after)` | [L29](../archive/benchmarks/v81/persistence.py#L29) |  |
| `replay.enqueue()` | [L47](../archive/benchmarks/v81/persistence.py#L47) |  |
| `main()` | [L138](../archive/benchmarks/v81/persistence.py#L138) |  |

#### [`benchmarks/v81/trajectories.py`](../archive/benchmarks/v81/trajectories.py)

Source fingerprint `b121cb20a084`.

Matched-CPU comparison of v8.1 developmental trajectories.

| Declaration | Source | Summary |
| --- | --- | --- |
| `variants(seeds)` | [L20](../archive/benchmarks/v81/trajectories.py#L20) |  |
| `protocol_for(cpu, wall, seeds)` | [L26](../archive/benchmarks/v81/trajectories.py#L26) |  |
| `freeze(output, protocol)` | [L35](../archive/benchmarks/v81/trajectories.py#L35) |  |
| `uphill_ancestry(events, edits)` | [L72](../archive/benchmarks/v81/trajectories.py#L72) |  |
| `occupancy_time(population)` | [L95](../archive/benchmarks/v81/trajectories.py#L95) | Account occupancy in CPU charged to active trajectories. |
| `evaluate(output)` | [L107](../archive/benchmarks/v81/trajectories.py#L107) |  |
| `figure(output, results)` | [L146](../archive/benchmarks/v81/trajectories.py#L146) |  |
| `main()` | [L170](../archive/benchmarks/v81/trajectories.py#L170) |  |

#### [`benchmarks/v81/verification.py`](../archive/benchmarks/v81/verification.py)

Source fingerprint `a3a95754e2c7`.

Frozen and integrated v8.1 verification policy comparisons.

| Declaration | Source | Summary |
| --- | --- | --- |
| `cases()` | [L31](../archive/benchmarks/v81/verification.py#L31) |  |
| `frozen_replay(output)` | [L40](../archive/benchmarks/v81/verification.py#L40) |  |
| `frozen_replay.block(rows)` | [L57](../archive/benchmarks/v81/verification.py#L57) |  |
| `preparation_trial(root, replacement, x, *, reuse)` | [L94](../archive/benchmarks/v81/verification.py#L94) |  |
| `preparation_replay(output)` | [L118](../archive/benchmarks/v81/verification.py#L118) |  |
| `sources()` | [L147](../archive/benchmarks/v81/verification.py#L147) |  |
| `train(output, cpu_seconds, wall_factor, setup)` | [L152](../archive/benchmarks/v81/verification.py#L152) |  |
| `retrospective(output)` | [L184](../archive/benchmarks/v81/verification.py#L184) |  |
| `plot_learning(output, report)` | [L215](../archive/benchmarks/v81/verification.py#L215) |  |
| `main()` | [L244](../archive/benchmarks/v81/verification.py#L244) |  |

#### [`benchmarks/v82/abstraction.py`](../archive/benchmarks/v82/abstraction.py)

Source fingerprint `4ac4c5bce8a9`.

Replay coherent witnesses and compare isolated vs composed accepted evidence.

| Declaration | Source | Summary |
| --- | --- | --- |
| `main()` | [L14](../archive/benchmarks/v82/abstraction.py#L14) |  |

#### [`benchmarks/v82/baseline_composition.py`](../archive/benchmarks/v82/baseline_composition.py)

Source fingerprint `4eeb0f9c0cba`.

Reproduce the final v8.1 conditional client and intervene one stage at a time.

| Declaration | Source | Summary |
| --- | --- | --- |
| `inputs()` | [L23](../archive/benchmarks/v82/baseline_composition.py#L23) |  |
| `motifs(task)` | [L31](../archive/benchmarks/v82/baseline_composition.py#L31) |  |
| `definitions_for(terms)` | [L35](../archive/benchmarks/v82/baseline_composition.py#L35) | Provision only concrete executable definitions with no fitted coefficients. |
| `make_library(protocol, archive, task, mode)` | [L43](../archive/benchmarks/v82/baseline_composition.py#L43) |  |
| `trace_v81(protocol, archive, task, mode, allowance)` | [L49](../archive/benchmarks/v82/baseline_composition.py#L49) | Observe the old implementation, with optional direct operand availability. |
| `trace_v81.mask(node)` | [L59](../archive/benchmarks/v82/baseline_composition.py#L59) |  |
| `trace_v81.stage(name, nodes=(), *, detail=None, exact=False)` | [L68](../archive/benchmarks/v82/baseline_composition.py#L68) |  |
| `trace_v81.materialize_probe(self, resource, context)` | [L90](../archive/benchmarks/v82/baseline_composition.py#L90) |  |
| `trace_v81.basis_probe(self)` | [L95](../archive/benchmarks/v82/baseline_composition.py#L95) |  |
| `trace_v81.value_probe(self, node, rows=None)` | [L106](../archive/benchmarks/v82/baseline_composition.py#L106) |  |
| `trace_v81.sources(move)` | [L112](../archive/benchmarks/v82/baseline_composition.py#L112) |  |
| `trace_v81.move_probe(self, *args, **kw)` | [L115](../archive/benchmarks/v82/baseline_composition.py#L115) |  |
| `trace_v81.fit_probe(self, move)` | [L121](../archive/benchmarks/v82/baseline_composition.py#L121) |  |
| `trace_v81.work_probe(self, name, search, site, level, context, cap, operands=None)` | [L129](../archive/benchmarks/v82/baseline_composition.py#L129) |  |
| `trace_v81.compare_probe(self, member, site, move, expression)` | [L136](../archive/benchmarks/v82/baseline_composition.py#L136) |  |
| `fit_branch(x, y, rows)` | [L172](../archive/benchmarks/v82/baseline_composition.py#L172) |  |
| `routed_diagnostics(protocol, task)` | [L183](../archive/benchmarks/v82/baseline_composition.py#L183) |  |
| `run(output, cpu)` | [L219](../archive/benchmarks/v82/baseline_composition.py#L219) |  |
| `main()` | [L256](../archive/benchmarks/v82/baseline_composition.py#L256) |  |

#### [`benchmarks/v82/composition.py`](../archive/benchmarks/v82/composition.py)

Source fingerprint `ce7f3af16569`.

Compare semantic docking with a compatible construction control on frozen clients.

| Declaration | Source | Summary |
| --- | --- | --- |
| `observations(protocol, task, split)` | [L30](../archive/benchmarks/v82/composition.py#L30) |  |
| `trial_plan(seed_list)` | [L42](../archive/benchmarks/v82/composition.py#L42) |  |
| `structure(node, task)` | [L49](../archive/benchmarks/v82/composition.py#L49) |  |
| `class TargetTrace` | [L66](../archive/benchmarks/v82/composition.py#L66) | Benchmark-only instrumentation for exact motif and conditional stage coverage. |
| `TargetTrace.__init__(self, task)` | [L69](../archive/benchmarks/v82/composition.py#L69) |  |
| `TargetTrace.__init__.mask(node)` | [L77](../archive/benchmarks/v82/composition.py#L77) |  |
| `TargetTrace.operands(self, stage, nodes)` | [L96](../archive/benchmarks/v82/composition.py#L96) |  |
| `TargetTrace.record(self, stage, bits)` | [L104](../archive/benchmarks/v82/composition.py#L104) |  |
| `TargetTrace.candidate(self, stage, move, result=None)` | [L113](../archive/benchmarks/v82/composition.py#L113) |  |
| `TargetTrace.install(self, stack)` | [L129](../archive/benchmarks/v82/composition.py#L129) |  |
| `TargetTrace.install.materialize(search, resource, context)` | [L135](../archive/benchmarks/v82/composition.py#L135) |  |
| `TargetTrace.install.gates(nodes, *args, **kwargs)` | [L140](../archive/benchmarks/v82/composition.py#L140) |  |
| `TargetTrace.install.fitted(context, move)` | [L149](../archive/benchmarks/v82/composition.py#L149) |  |
| `TargetTrace.install.compared(search, member, site, move, expression)` | [L156](../archive/benchmarks/v82/composition.py#L156) |  |
| `train(protocol, task, seed, mode, docking, archive, cpu, development)` | [L172](../archive/benchmarks/v82/composition.py#L172) |  |
| `run(output, cpu, seeds, development, extended=False)` | [L206](../archive/benchmarks/v82/composition.py#L206) |  |
| `main()` | [L272](../archive/benchmarks/v82/composition.py#L272) |  |

#### [`benchmarks/v82/composition_curves.py`](../archive/benchmarks/v82/composition_curves.py)

Source fingerprint `6f1414aa3c13`.

Render the matched conditional and novel-binding learning curves and test summaries.

| Declaration | Source | Summary |
| --- | --- | --- |
| `curve(axis, directory, rows, task, seed)` | [L19](../archive/benchmarks/v82/composition_curves.py#L19) |  |
| `final_results(axis, rows, task)` | [L38](../archive/benchmarks/v82/composition_curves.py#L38) |  |
| `main()` | [L56](../archive/benchmarks/v82/composition_curves.py#L56) |  |

#### [`benchmarks/v82/composition_intervention.py`](../archive/benchmarks/v82/composition_intervention.py)

Source fingerprint `968b1f6157f1`.

Isolate the operand shortlist after a failed conditional run.

| Declaration | Source | Summary |
| --- | --- | --- |
| `rewind(task, spec, root, operands)` | [L24](../archive/benchmarks/v82/composition_intervention.py#L24) |  |
| `run(output, prior)` | [L65](../archive/benchmarks/v82/composition_intervention.py#L65) |  |
| `main()` | [L116](../archive/benchmarks/v82/composition_intervention.py#L116) |  |

#### [`benchmarks/v82/cumulative.py`](../archive/benchmarks/v82/cumulative.py)

Source fingerprint `faeaba2f367a`.

Measure whether narrow autonomous donors improve composition on a fresh wide client.

| Declaration | Source | Summary |
| --- | --- | --- |
| `episode(spec, task, library, label, cpu, abstract)` | [L25](../archive/benchmarks/v82/cumulative.py#L25) |  |
| `run(output, donor_cpu, client_cpu)` | [L45](../archive/benchmarks/v82/cumulative.py#L45) |  |
| `main()` | [L103](../archive/benchmarks/v82/cumulative.py#L103) |  |

#### [`benchmarks/v82/docking_diagnostics.py`](../archive/benchmarks/v82/docking_diagnostics.py)

Source fingerprint `109eda933b59`.

Frozen exact, weighted and pure-interaction semantic matching controls.

| Declaration | Source | Summary |
| --- | --- | --- |
| `variant(case, seed, split)` | [L25](../archive/benchmarks/v82/docking_diagnostics.py#L25) |  |
| `views(case, x, y)` | [L56](../archive/benchmarks/v82/docking_diagnostics.py#L56) |  |
| `diagnostic(case, seed, directed)` | [L88](../archive/benchmarks/v82/docking_diagnostics.py#L88) |  |
| `diagnostic.behavior(node)` | [L105](../archive/benchmarks/v82/docking_diagnostics.py#L105) |  |
| `_correlations(x, y)` | [L139](../archive/benchmarks/v82/docking_diagnostics.py#L139) |  |
| `run(output)` | [L145](../archive/benchmarks/v82/docking_diagnostics.py#L145) |  |
| `main()` | [L181](../archive/benchmarks/v82/docking_diagnostics.py#L181) |  |

#### [`benchmarks/v82/evidence.py`](../archive/benchmarks/v82/evidence.py)

Source fingerprint `25900e7260f3`.

Freeze and measure full-native versus shared semantic comparative evidence.

| Declaration | Source | Summary |
| --- | --- | --- |
| `rows(seed)` | [L28](../archive/benchmarks/v82/evidence.py#L28) |  |
| `freeze_cases()` | [L33](../archive/benchmarks/v82/evidence.py#L33) |  |
| `case_targets(x, label, root)` | [L66](../archive/benchmarks/v82/evidence.py#L66) |  |
| `measure_case(case, seed, x, reuse)` | [L73](../archive/benchmarks/v82/evidence.py#L73) |  |
| `sources()` | [L117](../archive/benchmarks/v82/evidence.py#L117) |  |
| `replay(output)` | [L123](../archive/benchmarks/v82/evidence.py#L123) |  |
| `train(output, seconds, wall, setup)` | [L154](../archive/benchmarks/v82/evidence.py#L154) |  |
| `retrospective(output)` | [L185](../archive/benchmarks/v82/evidence.py#L185) |  |
| `main()` | [L210](../archive/benchmarks/v82/evidence.py#L210) |  |

#### [`benchmarks/v82/figures.py`](../archive/benchmarks/v82/figures.py)

Source fingerprint `342c418841b9`.

Render raw MNIST protected checkpoints against CPU time and native size.

| Declaration | Source | Summary |
| --- | --- | --- |
| `main()` | [L20](../archive/benchmarks/v82/figures.py#L20) |  |

#### [`benchmarks/v82/mnist.py`](../archive/benchmarks/v82/mnist.py)

Source fingerprint `e6ab3ce485a7`.

Freeze and evaluate matched process-CPU raw MNIST arms.

| Declaration | Source | Summary |
| --- | --- | --- |
| `train(output, dataset, arms, cpu, safety, smoke, setup)` | [L23](../archive/benchmarks/v82/mnist.py#L23) |  |
| `retrospective(output, dataset, arms, smoke)` | [L56](../archive/benchmarks/v82/mnist.py#L56) |  |
| `main()` | [L88](../archive/benchmarks/v82/mnist.py#L88) |  |

#### [`benchmarks/v82/persistence.py`](../archive/benchmarks/v82/persistence.py)

Source fingerprint `3673a8f1144e`.

Replay compatible partial search across independently improving incumbent roots.

| Declaration | Source | Summary |
| --- | --- | --- |
| `rows(seed, split)` | [L21](../archive/benchmarks/v82/persistence.py#L21) |  |
| `search(seed, persistent)` | [L30](../archive/benchmarks/v82/persistence.py#L30) |  |
| `main()` | [L67](../archive/benchmarks/v82/persistence.py#L67) |  |

#### [`benchmarks/v82/reconstruction.py`](../archive/benchmarks/v82/reconstruction.py)

Source fingerprint `249063b449d2`.

Reconstruct a frozen numerical group and compare continued development.

| Declaration | Source | Summary |
| --- | --- | --- |
| `supplied()` | [L25](../archive/benchmarks/v82/reconstruction.py#L25) |  |
| `data(case, seed, split, root)` | [L40](../archive/benchmarks/v82/reconstruction.py#L40) |  |
| `quality(initial, candidate, x, y, *, route=None)` | [L50](../archive/benchmarks/v82/reconstruction.py#L50) |  |
| `locate(case, root)` | [L62](../archive/benchmarks/v82/reconstruction.py#L62) |  |
| `route_for(root, x, op)` | [L74](../archive/benchmarks/v82/reconstruction.py#L74) |  |
| `local_search(root, case, seed, op, mode)` | [L83](../archive/benchmarks/v82/reconstruction.py#L83) |  |
| `run(output, continuation_cpu)` | [L123](../archive/benchmarks/v82/reconstruction.py#L123) |  |
| `main()` | [L183](../archive/benchmarks/v82/reconstruction.py#L183) |  |

#### [`benchmarks/v82/reconstruction_followup.py`](../archive/benchmarks/v82/reconstruction_followup.py)

Source fingerprint `e436c290670f`.

Test whether calibrating a complementary operand repairs a missed group fit.

| Declaration | Source | Summary |
| --- | --- | --- |
| `centered_pairs(group, context, sources)` | [L21](../archive/benchmarks/v82/reconstruction_followup.py#L21) | Compare calibrated partners under the existing scalar loss pullback. |
| `run(output)` | [L46](../archive/benchmarks/v82/reconstruction_followup.py#L46) |  |
| `main()` | [L108](../archive/benchmarks/v82/reconstruction_followup.py#L108) |  |

#### [`benchmarks/v82/retrieval.py`](../archive/benchmarks/v82/retrieval.py)

Source fingerprint `3891ef050f25`.

Measure aligned matching, index recall and cost on frozen Boolean operand archives.

| Declaration | Source | Summary |
| --- | --- | --- |
| `integer(value)` | [L26](../archive/benchmarks/v82/retrieval.py#L26) |  |
| `interval(column, offset=0)` | [L33](../archive/benchmarks/v82/retrieval.py#L33) |  |
| `archive(seed, size, corpus)` | [L40](../archive/benchmarks/v82/retrieval.py#L40) |  |
| `observations(seed, split, count, related)` | [L63](../archive/benchmarks/v82/retrieval.py#L63) |  |
| `run_archive(spec, fit_data, mode)` | [L72](../archive/benchmarks/v82/retrieval.py#L72) |  |
| `run_archive.value(node)` | [L89](../archive/benchmarks/v82/retrieval.py#L89) |  |
| `run(output)` | [L117](../archive/benchmarks/v82/retrieval.py#L117) |  |
| `main()` | [L151](../archive/benchmarks/v82/retrieval.py#L151) |  |

</details>

<!-- END GENERATED SOURCE INVENTORY -->
