# Remaining computational overhead: incremental optimization

This round changes implementation work, not learning policy. It preserves the unified RCA lifecycle, plugin contracts, construction and offer ordering, evidence allowances, acceptance rules, witness eligibility, and service accounting. Both frozen references remain untouched. No full synthetic or MNIST protocol was run.

## Implemented increments

1. **Evidence, attachment and declared costs.** `BehaviorCache` constructs `Discovery` wrappers only after a capability requests a scope's records. Verification continues to retain its behaviors and assessments without creating unused fitting-capability wrappers. Scope identity, insertion order, incremental updates and clearing are preserved. `RCA.attach_root` returns an already-current discovery directly instead of copying its hypotheses and modifications twice per service. The existing bundled `StructuralCosts` model caches its pure immutable-syntax counts; repeated occurrences still contribute separately. Overridden cost models remain uncached, and generic RCA still calls arbitrary objective/cost callbacks for every assessment. Definition-description charging is unchanged.

2. **Execution preparation and argument reuse.** `Computation` reuses validated sizes for immutable observation sources. `_Invocation.argument` reads already-evaluated arguments directly from its current scope's execution cache. It uses the existing general evaluator for misses, routed scopes, formal bindings and contextual overrides. Newly computed outputs still pass plugin-owned shape/type/value validation before caching. Replacement observation objects get independent preparation. No eager execution interface, compiler, second expression representation, or domain dispatch was introduced.

3. **Agenda representation.** The currently offered list holds the existing `Opportunity` objects rather than their keys, eliminating a second dictionary lookup when collecting ready work. The persistent keyed history, offer order, withdrawal, revision reactivation and exactly-once accounting remain unchanged.

Mathematical execution stays in the plugins. The declared structural-cost implementation stays in its existing owner, `v9_py/task/costs.py`; no learner logic was moved into task code.

## Verification

- The complete fast suite passes **140 tests**, up from 135 at the start of this round. Added tests cover pure versus overridden structural costs, repeated occurrences, lazy evidence wrappers and deletion, unchanged/stale contextual attachments, malformed acquired-schema outputs, and observation preparation/replacement. Existing tests continue to exercise lazy routing, repeated formals, contextual overrides, cache clearing, fitting/verification separation, mutable cost callbacks, revisions and service credit.
- In all **15 final fixed-work comparisons**, the selected program, ordered frontier, revision/evidence counts, complete service-decision fingerprint, service count and total charged expenditure match the saved source snapshot.
- Minimal tasks are unchanged: `not(input)` solves 4 fitting and 6 verification rows in one service; `mul(input,input)` reaches fitting MSE 0.000260437 and verification MSE 0.000414694 in one service; acquired-square reuse reaches zero fitting/verification MSE in 49 services with one admission. Expiry returns the incumbent.
- `git diff --check` passes; both frozen reference trees are unchanged.

The fast suite also passed after the first increment (135 existing tests), its focused additions passed, and the expanded suite passed after the execution and agenda changes. No learning decision was changed to reduce the number of verifications.

## Candidate processing measurements

The harness uses the same 4,096 ordered XOR candidates, 64 input-column comparisons, seed-401 observations and single-thread settings as the preceding report. It compares the source snapshot taken at the beginning of this round with the modified source, alternating execution order. Both versions receive warmup, fresh state and identical data. Final pairs use the same allowed CPU affinity to reduce migration noise. Timings are unprofiled process CPU; separate cProfile runs provide attribution.

| Measured operation | Before this round | After | Median speedup |
|---|---:|---:|---:|
| Evaluation with syntax already validated | 14.22 µs | 11.81 µs | 1.20× |
| Prebuilt candidate completion and fitting-loss calculation | 37.72 µs | 25.10 µs | 1.50× |
| Root construction plus completion and fitting-loss calculation | 35.79 µs | 34.66 µs | 1.03× |
| Whole-program verification | 51.37 µs | 36.99 µs | 1.39× |

The first, second and fourth rows use five alternating pairs. Construction-inclusive timing uses **all 20 pairs**: the initial five-pair sample was slower (31.98 → 34.98 µs), so another 15 pairs were measured on the identical candidate. Across all 20, mean CPU was 36.53 → 32.88 µs; ranges were 27.09–50.98 before and 22.73–39.37 µs after. The modest median difference and broad spread do not support a large construction-inclusive speedup. Earlier stage samples also varied; all are retained rather than selecting only favorable repetitions.

Root constructors are inside the construction-inclusive timer. Shared operand preparation is outside it in both implementations. Prebuilt-candidate ratios must not be presented as ratios for all construction work. These measurements compare the two active implementations; the previously recorded Reference2 measurements are reused as context, without another frozen training run or a new parity claim.

Profiling confirms less implementation work on the same candidates:

- Recursive evaluator entries fall from **12,432 to 4,177** as cache hits are served directly by the invocation. These are evaluator entries, not distinct mathematical executions.
- Verification structural-description calls fall from **61,440 to 12,448**. The numerical cost of every expression is unchanged.
- Fitting/verification type-and-row checks fall from **28,753 to 20,561**; output validation remains active. Evaluation-only checks fall from **12,369 to 4,177**.
- In representative service profiles, contextual attachment falls from approximately **8–9% to 2–3%** cumulatively. Capability evidence assembly remains below 1%.

These stage timings and percentages overlap; they are not an additive runtime decomposition.

## Real service path

Three alternating pairs per case use a maximum of 650 services and unchanged early stopping. Unlike the isolated candidate benchmark, this includes agenda work, construction, abstraction, retrieval, evidence acquisition and commitment.

| Representative case | Before median CPU | After median CPU |
|---|---:|---:|
| source_0 | 105.32 ms | 104.01 ms |
| sequence | 115.77 ms | 116.96 ms |
| narrow_xor2 | 144.62 ms | 130.75 ms |
| parity3 | 162.58 ms | 162.41 ms |
| nested_arithmetic | 200.48 ms | 188.28 ms |

Real-service gains are smaller and noisier than the isolated verification gain. Sequence's median is about 1% higher, with overlapping trial ranges; no general end-to-end speedup is claimed for every case. All decision and expenditure fingerprints match. The preceding policy/method limitations, including the unsolved fixed-work cases, are unchanged.

Remaining overhead includes offer construction and agenda refresh (about **12–22%** cumulatively), generic invocation and output validation, immutable-term preparation, and mathematical construction/abstraction work. The engine still performs a different number of investigations and verifications from Reference2. Reducing those counts through a new screening or allocation rule is outside this round. More elaborate prepared-execution objects or a second kernel interface were not added without evidence that they justify their complexity.

## Size and artifacts

Counting physical lines including comments and blanks in `v9_py/src/**/*.py`: **3,994 → 4,019 (+25)**, still **19 files**. The pre-existing declared cost model separately changes from **18 → 26 lines (+8)**. Tests, diagnostics and documentation are excluded from the learner count.

Artifacts are in [v9_py/runs/throughput-followup in Git history](../../v9_py/runs/README.md#historical-artifacts): the source snapshot for paired comparisons, runnable `measure.py`, all stage and final repetitions, the 15-pair construction follow-up, separate profiles, profiling call counts and minimal-task outputs. Snapshot source is an experimental artifact, not another active learner. Final environment records identify the shared CPU and thread settings.
