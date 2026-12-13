# Incremental unified RCA implementation

Starting point: commit `8fef14d`, “Snapshot minimal RCA core with Boolean and numerical tasks.” Changes are confined to the active `v9_py/src`, minimal tasks, tests and documentation. Both frozen references are unchanged.

The core still has one learning lifecycle. Computational plugins declare semantics and mathematical capabilities; objective plugins define requirements, losses, ranks and discrepancy targets. RCA owns allocation, verification, commitment and admission. Program commitment continues to require a strict improvement of the complete program's objective rank on the designated verification observations. Fitting acceptance is not an alternative commitment criterion.

## Implemented stages

Source counts are physical lines, including comments and blank lines, in every Python file recursively under `v9_py/src`. Tasks, tests, references and run artifacts are excluded. Intermediate counts were recorded after each stage's focused checks; the final stage includes integration corrections.

| Stage | Reference2 idea adopted and adaptation | Active lines | Change |
| --- | --- | ---: | ---: |
| Starting core | Existing unified contracts | 1,128 | — |
| 1. Structural operations | Typed partial binding, shared formal parameters and witness reconstruction from `abstraction.py`, expressed using existing `Term` and `Slot` objects | 1,187 | +59 |
| 2. Progressive composition | Lazy Cartesian products and registration of new operands from `frontier.py`. Each definition keeps its live cursor; newly available products do not restart completed work | 1,282 | +95 |
| 3. Context and completion | Deferred contextual loss and Boolean complementary matching from `requirements.py`; scalar affine fitting from `completion.py`. Mathematical methods live in plugins | 1,511 | +229 |
| 4. Applicable evidence | Stable observation identities from `acquisition.py`. Cache complete selected scopes; keep contextual evidence separate from raw behavior | 1,579 | +68 |
| 5. Allocation and service | Preserve available, pending and exhausted work. Use stable least-recently-served allocation among competing investigations | 1,589 | +10 |
| 6. Reconstruction | Reuse ordinary fitting with an observed reconstruction target, as in `consolidation.py`; verify under the original whole-program objective | 1,617 | +28 |
| 7. Abstraction and reuse | Typed structural generalization and verified reconstruction from `abstraction.py`; construction availability from `knowledge.py` | 1,776 | +159 |

Total: **1,128 → 1,776 lines, +648**. Core modules: **954 → 1,477**. Primitive/objective plugins: **174 → 299**. Source files: **11 → 12**; `frontier.py` is the only new learner module. Existing modules retain their original responsibilities.

## Behavior and ownership

- Structural identity uses declared literal keys and semantic definition IDs. Partial binding is simultaneous; nested schemas keep their own formal scope. Repeated formal arguments preserve their relationships.
- Construction uses declared signatures, input/program subexpressions and discoveries. Its pool deduplicates structurally, without pruning by observed equivalence or immediate predictive usefulness. There is no depth cutoff. Computational occurrences include literal operands; fitted parameters are completed through the enclosing operation.
- A contextual requirement can evaluate replacement behavior through the whole surrounding program. Declared pullbacks retain their `loss`, `minimizer` or `surrogate` guarantees. Final acceptance always evaluates the actual full candidate.
- Boolean matching indexes packed behavior against the complement of a local loss minimizer. It also works for a Boolean gate inside a real-valued program under squared error. Scalar numerical fitting and finite declared parameter enumeration enter ordinary completion.
- Raw behavior is cached by structural identity and observation scope. A contextual requirement is keyed by its surrounding computation with a hole and its observation scope. It survives changes inside that hole, while changed surroundings invalidate it. Capabilities receive fitting observations and fitting evidence only. Ordered row selections preserve input/target alignment.
- `Agenda` retains availability and service history. Policies allocate the least recently served opportunity with stable ties. RCA credits one service exactly once. The default service width is one discovery, an explicit minimal work quantum. Operand-pool growth reactivates exhausted work without restarting an unfinished pass. Program or language changes invalidate the relevant active pass.
- Reconstruction supplies observed region behavior to a declared objective discrepancy capability. The existing proposal and completion path fits candidates; original objective and cost comparisons govern commitment.
- Abstraction generalizes distinct verified witnesses. Equal variation columns share a typed formal slot. Every witness must reconstruct structurally before validity is established. Admission separately requires positive aggregate description saving across the supported witness applications under the task's declared cost model. This is an explicit utility policy, not a mathematical equivalence or predictive-gain claim. Library storage cost is not modeled by the current task cost contract.
- Inherited catalogs copy availability without mutating their source. Hidden definitions remain resolvable for saved computations and dependent schemas. Acquired definitions use ordinary construction and schema execution.

No task names, objective names, primitive names, concrete value types or payload layouts are tested by the meta learner. Specialized methods and their domain assumptions remain in plugins.

## Reference2 behavior used by the initial example

| Decision | Reference2 behavior used by the example |
| --- | --- |
| Construction | Enumerate typed operand bindings and try negation on the available Boolean operand. [Typed arguments](../../v9_py/reference2/frontier.py#L370) · [Boolean negation probe](../../v9_py/reference2/learner.py#L269) · [Primitive semantics](../../v9_py/reference2/representation.py#L115) |
| Verification | Evaluate the complete program on separate observations. The Boolean objective ranks verified exactness first and uses the structural-unit charge from Reference2. The example has one verification partition and its declared execution charge is zero. [Whole-program scoring](../../v9_py/reference2/learner.py#L172) |
| Development and termination | Keep the best verified improvement and increment the program revision on commitment. Offer one investigation phase at a time, check the budget before spending work, and stop on verified success. [Assessment and commitment](../../v9_py/reference2/workflow.py#L241) · [Service accounting](../../v9_py/reference2/workflow.py#L283) · [Exact offers and stopping](../../v9_py/reference2/learner.py#L513) |

## Measurements and checks

Commands, run from `RCA Learning`:

```sh
python -B -m unittest discover -s v9_py/tests -v
python -B -m v9_py.task.negation
python -B -m v9_py.task.squaring
python -B -m v9_py.task.reuse
git diff --check
git diff --exit-code -- v9_py/reference v9_py/reference2
```

All **28 fast tests passed**; the final measured suite took **0.132 seconds**. Both original minimal tasks passed after each implementation stage. The zero-CPU-budget check still returns the original input without a service or commitment.

| Experiment | Learned computation | Fitting result | Verification result | Services |
| --- | --- | --- | --- | ---: |
| Boolean negation | `not(input)` | 4/4 exact, previously 0/4 | 6/6 exact, previously 0/6 | 1 |
| Noisy square, seed 59 | `mul(input, input)` | MSE 5.9412568906 → **0.0002604370** | MSE 6.7851103008 → **0.0004146936** | 1 |
| Scalar fitting | `affine(input, 2.5, -0.75)` within floating-point rounding | MSE **3.606e-31** | MSE **3.375e-31** | 2 |
| Discovery, abstraction and reuse | `square(mul(input, input))`, where acquired `square(a) = mul(a, a)` | MSE 4.2942708333 → **0** | MSE 19.9358876546 → **0** | 84 |

The reuse experiment admitted two definitions and committed four program revisions. Its selected executable has **4 structural units**, compared with **7** for the expanded `mul(mul(input,input), mul(input,input))`. Its policy explicitly continues past objective satisfaction until an acquired definition is used. A fresh run also constructs and verifies a solution using the inherited language.

Additional focused checks cover:

- A square that loses its immediate verification comparison remains available as an operand; multi-stage construction reaches the fourth power.
- Exact complementary matching replaces the Boolean gate of a numerical conditional under MSE. Fitting and verification MSE are both **0.0001**, with opposite fixed noise signs on separate partitions. A focused policy isolates the gate investigation; the engine, completion and commitment code are unchanged.
- Nested affine reconstruction reduces cost **7 → 4** with zero verification MSE. A different reconstruction fits its local fitting target exactly and is rejected for worse verification error.
- Repeated schema arguments receive one shared caller behavior, even when the schema uses that argument multiple times. Repeated fitted parameters reconstruct correctly.
- Invalid bindings, duplicate observation row identities, empty or out-of-range selections, stale contextual evidence and semantic-ID rebinding are rejected.
- Both systematic and directed work receive service; pending work persists, withdrawn work is skipped, revised opportunities reactivate, evidence-only batches receive one credit each, and exhausted agendas terminate.
- Structural validity without positive description utility does not cause admission. Definitions hidden from construction still execute, and inherited availability remains independent.

`git diff --check` passed. Neither frozen reference has a diff. Broad synthetic/MNIST benchmarks were outside this architectural experiment and were not run.

## Deliberately deferred

Reference2's operation-specific grammar, task switches, pilot sizes, witness capacities, arbitrary witness thresholds and scheduler constants were not imported. Least-recently-served allocation is sufficient to exercise competing methods here; productivity weighting is deferred until evidence warrants it.

The exercised scope uses complete selected observations. Progressive acquisition, rotating samples and merging sufficient statistics remain deferred. Observation buffers and semantic declarations must stay immutable during a run. Primitive calls cooperate with the budget; an individual native call is not preempted.

Conditional execution on row subsets remains an explicit `NotImplementedError`. Rooted contextual requirements and typed program occurrences are implemented; standalone observation investigations and arbitrary unsupported investigation subjects remain scaffolded. Scalar affine completion solves two free coefficients; constrained partial/repeated-coefficient solves are deferred. Parameter enumeration is exercised with finite declared domains; fair enumeration of arbitrary dependent infinite parameter domains is not implemented.

Abstraction currently generalizes typed structural variation and repeated relationships. Numerical offset relations, derived mathematical capabilities for acquired schemas, semantic canonicalization and library persistence are deferred. Hidden definitions remain in the catalog to preserve resolution. There is no cross-call or process resumption.
