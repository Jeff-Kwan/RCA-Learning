# Computational efficiency reorganization

Implemented in the active `v9_py/src`, preserving the newer telemetry work and both frozen references. This report follows the amended scope: computational reorganization and reproduced correctness corrections, without new construction priorities, scheduling rules, fitting gates or admission thresholds.

The scoped changes are implemented and focused validation is complete. **Historical performance parity is not established.** A full run was started prematurely, stopped when requested, and retained as `v9_py/runs/performance-increments/full-candidate-interrupted.jsonl`. Its 380 records are excluded from acceptance evidence. No further full run or MNIST run was started.

## Changes and ownership

| Increment | Classification | Implementation |
|---|---|---|
| 1 | Computational reorganization | `LearningState` incrementally indexes the same eligible abstraction witnesses from newly appended assessments. `policies.py` consumes the cached snapshot. `Computation` caches structural identities, unresolved slots and successful validation for immutable terms under stable language semantics. |
| 2 | Computational reorganization | Context keys are cached by root and occurrence. The existing behavior store has direct views by observation identity/scope and by term/observation identity. `clear()` clears both views. Raw signature registration uses bounded batches rather than one agenda cycle per inserted entry. |
| 3 | Correctness correction | Concurrently suspended XOR matching passes could append the same projected operands twice: a four-structure regression produced six projection entries. Projection entries are now keyed by structural identity, preserving their alignment and each distinct alternative. |
| 3 | Computational reorganization | Pair evaluation uses bounded vectorized chunks and packed bytes for Boolean XOR. Recipes retain every ordered structural pair; terms are materialized only for returned candidates. Identical scoped row values share storage and inverse-query calculations. Fingerprint collisions still produce probes that require whole-program verification. |
| Final focused pass | Computational reorganization | Reuse structural generalizations of unchanged ordered witness groups. Avoid repeated row-alignment and input-size work when an invocation stays on its already validated scope. Reuse inverse/logical ranking scores for identical observed argument values while retaining all structural alternatives in the original order. |

No global caches or second expression representation were added. Caches belong to a computation/run, or to a capability index already scoped by fitting observations. Availability changes do not change the meaning of stable definitions. Changing an observation object or scope changes its behavior/index identity. Generic objective/cost-dependent assessment caching was not introduced: the contracts do not establish that arbitrary cost callbacks are immutable mathematical values.

The existing scheduler equation, reservations, frontier enumeration, verification and commitment criteria remain unchanged. The experimental larger service quantum and depth-order changes were discarded; `frontier.py` and `scheduler.py` have no changes from the committed baseline. Witness eligibility still includes every valid application assessment, not only accepted edits.

### Bounded work

`CapabilityRequest.work_limit` conveys RCA's mathematical batch allowance. `LearningPolicies.capability_work` defaults to 64; it controls batch granularity, not candidate ranking. Array batches are additionally bounded by the existing style of temporary-byte allowance. Each `Discovery.work` records represented kernel work; unsuccessful registrations/probes are charged. Candidate service remains independently bounded by `service_width`, whose default remains one. A nonempty kernel batch is charged once before its candidate results are serviced.

Batching can change service interleaving and timed trajectories without changing priority rules. Equal service counts therefore cease to mean equal mathematical work across these increments. Focused kernel tests compare actual tuple coverage and work totals instead.

## Measurements

Measurements used the unchanged seed-401 observations, process CPU timing, and single-thread settings (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`). Before/after diagnostics used three serial repetitions per case. Each repeated fixed-work block preceded its timed block in `diagnose.py`; profiling was separate and its timings are not used as speed measurements. Exactness requires fitting, score, validation and held-out predictions all to agree with the target.

Saved Reference2 measurements below are reused from the supplied diagnosis, not rerun. Artifacts and diagnostic scripts are in `v9_py/runs/performance-increments/`.

### Behavior-preserving first increment

At a maximum of 650 services, all five cases preserved the selected program, ordered frontier, revision count and evidence count exactly. Cases that succeeded stopped early in both versions.

| Case | Before median CPU, ms | Increment 1 median CPU, ms | Preserved outcome |
|---|---:|---:|---|
| source_0 | 236.91 | 119.12 | Exact, 3/3 |
| sequence | 628.08 | 308.42 | Unsolved, same trajectory |
| narrow_xor2 | 564.79 | 354.79 | Unsolved, same trajectory |
| parity3 | 646.00 | 301.30 | Unsolved, same trajectory |
| nested_arithmetic | 841.08 | 376.84 | Unsolved, same trajectory |

The improvement is approximately 37–55%. Stored structural/evidence fingerprints support this comparison; it is not based solely on service count.

### End-to-end timed diagnostics

| Case | Saved Reference2 median, ms | Before median, ms | Final CPU trials, ms | Final median, ms | Exact trials |
|---|---:|---:|---|---:|---:|
| source_0 | 1.80 | 253.09 | 122.81, 124.43, 175.09 | 124.43 | 3/3 |
| sequence | 0.51 | 520.06, failed | 201.67, 227.49, 181.22 | 201.67 | 3/3 |
| narrow_xor2 | 3.83 | 520.25, failed | 521.82, 520.07, 520.03 | 520.07 | 0/3 |
| parity3 | 50.94 | 520.51, failed | 520.06, 520.03, 521.09 | 520.06 | 0/3 |
| nested_arithmetic | 14.24 | 520.23, failed | 551.57, 520.05, 520.03 | 520.05 | 0/3 |

The failed cases still terminate at their nominal CPU allowance; consuming it is not a speed success. Cooperative callbacks and cleanup can overrun that allowance, as one arithmetic trial shows. The successful cases remain far slower than Reference2.

After increment 2, sequence became exact in 3/3 trials (208.33 ms median); after increment 3 it remained exact in 3/3 (232.64 ms median). The final focused pass measured 201.67 ms. `source_0` medians across those stages were 177.04, 168.13 and 124.43 ms. Batch interleaving increased its work before success relative to increment 1, though final runtime remains below the original baseline. All individual readings are preserved rather than treating a single timing as decisive.

### Plugin kernel

Five isolated repetitions registered 4,096 ordered integer pair recipes from 64 operands, on the same 12-row fitting scope. Both implementations charged 4,160 logical work units, including raw registration.

| Reading | Original committed kernel | Vectorized kernel |
|---|---:|---:|
| Median CPU | 26.12 ms | 15.91 ms |
| Pair registrations per CPU second | about 157,000 | about 257,000 |
| Retained pair-value array bytes | 196,608 | 6,096 |
| Structural recipes retained | 4,096 | 4,096 |

Array-byte counts exclude dictionaries, keys and other Python overhead; they are not total RAM measurements. This diagnostic contains repeated observed sums, so scoped value sharing is effective. Colliding-fingerprint regression tests verify that distinct values and structural alternatives are not erased.

### Prerequisites and remaining work order

Separately instrumented runs recorded structural component arrival and actual commit timestamps:

- `source_0`: both target operands available at approximately 4.9 ms CPU; verified solution at 128.4 ms.
- `sequence`: both required shifts available at approximately 15.6 ms; verified solution at 152.0 ms.
- Narrow XOR, parity-3 and nested arithmetic: not all required target components were discovered before expiry.

These instrumented readings explain a bottleneck; they are not the unprofiled timing table. Existing capability requests intentionally contain fitting-evidence snapshots, and unfinished matching/ranking work continues under the existing allocation order. No new priority or forced early restart was introduced to bypass that work. The concrete shared-projection corruption was fixed; the separate delay in when fresh matching is serviced remains an allocation/organization limitation.

The instrumented runs completed 176, 123, 395, 279 and 397 whole-program assessments respectively. They admitted 1, 1, 5, 3 and 4 definitions and serviced retrieval 4, 12, 89, 80 and 126 times. Only the parity-3 run used an acquired definition in its final incumbent; it still failed exactness. Two improving revisions referenced that definition, which does not establish an independent causal gain. Those readings do not justify new abstraction-allocation heuristics in this round.

Profiles after the first reorganizations placed agenda refresh around 11–16% of cumulative run time in sequence/narrow-XOR diagnostics, rather than the previously reported 52–54%. These percentages overlap nested calls and must not be summed. Execution, repeated proposals and abstraction work remain material costs. The final focused pass additionally removed demonstrated repeated scope/generalization work.

## Correctness and source accounting

**128 fast tests pass**, including seven new focused tests for cache validity, incremental witnesses, interleaved XOR indexing, behavior-view identity/clearing, batched recipe equality/accounting, cached witness reconstruction, and signature-level ranking with structural-alternative preservation. Existing tests cover mixed numerical-objective/Boolean matching, lazy routing, acquired-schema completion, observation invalidation, budget expiry, and telemetry equivalence.

Minimal tasks remain unchanged in outcome:

| Task | Learned computation | Fit / verification result | Services |
|---|---|---|---:|
| Negation | `not(input)` | 4/4 and 6/6 exact | 1 |
| Noisy square | `mul(input,input)` | MSE 0.000260437 / 0.000414694 | 1 |
| Acquired reuse | Acquired square of the square | MSE 0 / 0 | 49 |

Count all physical lines in `v9_py/src/**/*.py`, including comments and blanks, excluding tasks/tests/references/artifacts:

| Checkpoint | Lines | Change from preceding checkpoint |
|---|---:|---:|
| Start, including telemetry | 3,767 | — |
| Increment 1 | 3,792 | +25 |
| Increment 2 | 3,835 | +43 |
| Increment 3 | 3,874 | +39 |
| Final focused pass | 3,891 | +17 |

Total **+124 lines**, still **19 active source files**. Frozen-reference diffs and whitespace checks pass. Full-suite correctness and historical runtime acceptance remain pending; no parity claim is made from these computational improvements.
