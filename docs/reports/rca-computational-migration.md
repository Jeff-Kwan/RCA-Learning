# Computational intelligence migration

Implemented in the active `v9_py/src` learner. Both frozen references are unchanged. No synthetic protocols, MNIST runs, or other performance benchmarks were run for this task. Verification used fast correctness tests and small examples with deterministic work allowances.

## Baseline and source accounting

The workspace contained newer NumPy improvements and tests; these were preserved. The baseline was established once: **85 tests passed**, negation and noisy squaring each succeeded in one service, and acquired fourth-power reuse succeeded in 51 services. The first two terminated on objective satisfaction; reuse terminated when its declared policy observed both satisfaction and acquired-definition use. Zero CPU allowance still returned the initial incumbent.

Count every physical line, including comments and blanks, in `v9_py/src/**/*.py`. Tasks, tests, references, and artifacts are excluded.

| Counted implementation checkpoint | Tests passing | Active lines | Change |
| --- | ---: | ---: | ---: |
| Current-workspace baseline | 85 | 3,016 | — |
| Bounded batches, indexes, inverses, routed completion, joins and acceptance | 99 | 3,487 | +471 |
| Index-event accounting and final contract/interaction checks | 105 | 3,516 | +29 |

Total: **+500 lines**, **17 → 18 source files**. The one new production module, `primitives/matching.py`, owns shared array-signature, inverse, conditional and pair-join mathematics after concrete Boolean and integer/sequence uses established the shared responsibility. Source counts and hashes are saved in `v9_py/runs/computational-migration/{baseline.json,increments.json,final-source.json}`.

## Core changes

- **Bounded service:** returned batches cannot verify arbitrarily many candidates in one event. Empty probes spend work, explicit exhausted outcomes close their capability iterator, and one exhausted capability does not terminate competing methods. Method iterators interleave within an investigation. Live progress is not serialized or resumed across runs.
- **Scoped search evidence:** RCA owns disposable index caches keyed by fitting-observation identity, ordered scope, and plugin index identity. Plugins own their contents. Clearing a cache leaves programs and structural discoveries intact. Definitions remain immutable by semantic identity: incompatible rebinding is rejected rather than silently reinterpreting cached behavior.
- **Preparation and retrieval:** declared preparation and acquired-definition retrieval receive ordinary agenda service. Retrieved instances pass through construction, completion, evidence, verification and commitment. Root completion and retrieval keep context-independent progress across commitments and attach results to the current context.
- **Routing:** a declared pullback may narrow to a valid ordered observation subset. Mathematical fitting receives that subset, while generic contextual replay and final whole-program verification retain their original roles. The existing guarantee-composition rules still downgrade unsupported compositions to surrogates.
- **Acceptance:** tasks can declare mandatory constraints and independently protectable obligations. Candidate feasibility and objective rank form one acceptance ordering. A candidate must satisfy mandatory constraints and preserve established obligations before commitment. Stopping also requires all declared obligations to be established. No decomposition is inferred from payload dimensions.
- **Knowledge accounting:** existing validity, admission utility, activation and contribution records remain separate. Explicit retrieval now supplies early acquired-schema work; one whole-program improvement produces one contribution record, with constituent uses referring to that contribution.

## Plugin changes and Reference2 ideas

| Capability | Adopted mathematical idea | Current implementation and checks |
| --- | --- | --- |
| Preparation | Reference2 `Search.atoms` | Sequence read projections and the declared integer literal domain are offered as bounded preparation. No domain preparation rules were added to RCA. |
| Reusable lookup | Reference2 signatures and packed XOR lookup | Raw signature banks append new structural entries. Boolean mask projections are separate caches. Equal observed behavior retains multiple structural identities. Row ordering and observation identity isolate caches. |
| Integer/sequence inversion | `exact_numeric_probes` and requirement pullbacks | Addition, both subtraction orientations, and absolute-difference alternatives produce probes under int32 semantics. Original operation replay supplies the authoritative local loss, including overflow. Loss-ranked candidates remain available after exact lookup fails. |
| Logical masks | Boolean false/true losses and `Search.masked` | XOR, AND and OR use local requirements. Unconstrained rows are excluded from exact masked comparisons. Coupled losses use operation replay instead of an unjustified rowwise loss guarantee. |
| Minimum | Inequality eligibility plus equality-mask coverage | Exact candidates must remain above the target and jointly cover equality rows. Other candidates can still be ranked by local loss. |
| Conditional completion | Active branch requirements | Integer and real conditionals execute only their active rows. Declared restrictions provide branch-local fitting observations; they do not require evaluating invalid inactive branches. |
| Deep composition | Reference2 pair-signature joins | Boolean XOR and numerical additive pair recipes extend as operands arrive. Signatures remain temporary search evidence. Materialized candidates pass ordinary completion and whole-program verification. Deliberately colliding fingerprints do not establish a solution. |
| Structural/analytical cooperation | Shared scalar and joint completion | A numerical pair supplies the source of a partially bound affine hypothesis. The existing analytical fitter resolves its nonconsecutive parameter slots. Exact numerical satisfaction uses the same fitter as approximate objectives. |
| Independent obligations | Explicitly declared valid decomposition | The product plugin can declare independently protectable component equalities. Core acceptance protects their behavior, permits cheaper equivalent reconstruction, and does not freeze syntax. |

Reference2 was read for mathematical relationships and data structures; its exact/approximate orchestration, stage dispatch, benchmark heuristics and separate solver policies were not transplanted.

## Measured small examples

These are correctness examples, not performance benchmarks. Integer examples isolate preparation and root mathematical completion with four events per service; their declarations include the tested operation and sequence reads. The work counts are not comparable to the one-event default examples.

| Example | Learned behavior | Fitting | Verification | Services | Termination |
| --- | --- | --- | --- | ---: | --- |
| Negation | `not(input)` | 4/4 exact | 6/6 exact | 1 | Satisfied |
| Noisy square | `mul(input,input)` | MSE 0.000260437 | MSE 0.000414694 | 1 | Satisfied |
| Acquired fourth power | Acquired square of `mul(input,input)` | MSE 0 | MSE 0 | 49 | Satisfaction and reuse |
| Addition | `read(0) + read(1)` | 12/12 zero-loss rows | 16/16 zero-loss rows | 10 | Satisfied |
| Subtraction | `read(0) - read(1)` | 12/12 zero-loss rows | 16/16 zero-loss rows | 6 | Satisfied |
| Absolute difference | `abs(read(0) - read(1))` | 12/12 zero-loss rows | 16/16 zero-loss rows | 8 | Satisfied |
| Minimum | `min(read(0), read(1))` | 12/12 zero-loss rows | 16/16 zero-loss rows | 7 | Satisfied |

The noisy-square baseline losses were 5.941257 fitting and 6.785110 verification. Full expressions, precise losses, revisions, work counts and termination reasons are in `v9_py/runs/computational-migration/examples.json`.

## Focused results

**105 tests passed**, including all existing tests. The full suite was run after coherent increments: 87 after batch accounting, 90 after scoped indexes/inversion, 94 after routing and acceptance, 96 after pair/fitting cooperation, and 99–105 as interaction and contract coverage was completed.

New or extended checks establish:

- Large verification batches, empty results, explicit exhaustion and unfinished work respect event accounting; independent capabilities continue receiving service.
- Preparation learns integer and sequence computations. Raw and projected indexes reuse evidence, preserve aliases, isolate row order and observation identity, and can be reclaimed independently of discoveries.
- Modular overflow retains correct loss semantics. A failed exact lookup still produces a verified nonexact improvement.
- Four Boolean ingredients combine through a pair join. Numerical structural pairing and analytical fitting resolve one hypothesis with zero verification error.
- Colliding fingerprints yield ordinary candidates that can fail whole-program verification; repeated pair requests do not rebuild existing recipes.
- AND/OR masks and minimum constraints work. Conditional affine fitting and staged verification succeed while a primitive rejects any attempt to evaluate its inactive negative rows.
- A verification-perfect candidate cannot bypass a declared fitting condition. Independent component obligations survive aggregate improvement; tasks without a declaration do not acquire implicit obligations. Cost-reducing reconstruction preserves established behavior.
- Explicit acquired-schema retrieval transfers to a small eighth-power task. Schema completion, invalid-witness rejection, definition-cost admission and execution after deprioritization remain covered. Each improvement is credited once.
- Coupled losses do not acquire a false independent-row guarantee. Existing surrogate-composition, mixed numerical-objective/Boolean-matching, lazy schema, repeated-slot, nonconsecutive-index and budget-expiry regressions remain green.

Two prior tests were updated where they asserted an incidental trace: index acquisition now consumes an event, and reconstruction can reject a direct ordinary replacement before reaching an affine proposal. Their revision-validity and whole-program rejection assertions remain intact.

The final test log is `v9_py/runs/computational-migration/final-tests.log`. `git diff --check` passed; both frozen-reference directories have no diff.

## Remaining limits

- These are small mathematical families, not a complete migration of Reference2's search power. Projection/literal preparation uses declared finite domains; there is no automatic domain invention.
- General multi-operand dependency planning and nonlinear parameter solving remain outside this increment. Existing direct joint linear solves and pair joins cover the exercised coupled computations.
- Pair banks can grow quadratically in operands. They are disposable and incrementally extended, but there is no RAM-budgeted eviction policy. Temporary indexes preserve alternatives rather than claiming semantic equivalence.
- Pair joining primarily provides exact probes; numerical affine completion and ordinary loss-ranked alternatives supply the exercised approximate paths. This is not a universal approximate nearest-pair index.
- Conditional restriction requires a declared mathematical restriction capability. Unknown coupled losses retain replay and verification; the core does not infer a decomposition.
- Obligations protect complete declared partitions. There is no inferred component independence, automatic factorization of coupled objectives, or separate per-goal learner.
- Service accounting bounds yielded work and declared array batches. Arbitrary non-yielding Python/native callbacks still must cooperate with the run's time allowance; there is no preemptive callback interruption.
- No cross-process index persistence, relational saved-model loader, general statistical comparison policy, or rebuilt MNIST capability was introduced. No benchmark parity claim is made.
