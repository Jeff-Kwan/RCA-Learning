# RCA candidate throughput optimization

Implemented computational reorganization in the active `v9_py/src` learner. Learning priorities, reservations, construction order, witness eligibility, evidence allowances, acceptance and commitment rules are unchanged. Both frozen references are untouched. No full synthetic protocol or MNIST run was performed.

## Changes

- **Structural work — `computation.py`:** slot discovery merges cached child results; binding shares unchanged subtrees and repeated subexpressions; anti-unification shares repeated columns within a witness group. Successful validation of a fully bound expression serves both validation modes. Row-locality proofs are cached under stable definition semantics.
- **Execution — `computation.py`, `workflow.py`:** engine-owned execution caches reuse subexpressions under the same observation identity and ordered scope. Cached children do not become discoveries or change the fitting evidence pool. Formal bindings and contextual overrides bypass context-free reuse. Lazy arguments still execute only when requested, on their routed observations. Public evaluation remains uncached unless a caller explicitly supplies a cache scoped to one observation source.
- **Language and abstraction — `language.py`, `workflow.py`:** direct declaration lookup and reuse of validated immutable schemas avoid repeated catalog scans and schema validation. Pairs with different root operations are skipped because their existing anti-unification is a bare slot and cannot produce an acquired definition; eligible witnesses and actual proposals are unchanged.
- **Evidence assembly — `frontier.py`, `workflow.py`:** an ordered frontier index and per-observation acquisition cursor avoid rescanning completed prefixes. Scoped evidence records and snapshots are reused. New acquisitions retain their existing allowance and insertion order; cache clearing resets the cursors and execution cache.
- **Offers — `policies.py`, `workflow.py`:** occurrence metadata is reused while the program and revision are unchanged. RCA obtains the ready agenda once per service. Offer ordering, withdrawal, reactivation, priorities and service accounting remain unchanged.
- **Objective mathematics — `objectives/exact_match.py`:** verification weights are converted and summed once. Weighted ranking uses the same multiply/sum/divide calculation. Boolean mismatch arrays need no finite/nonnegative scans; other loss arrays retain those checks. These numerical shortcuts stay in the objective plugin.

Arbitrary objective and cost assessments are deliberately recomputed. Cached raw behavior does not authorize reuse of a rank when a callback changes.

## Candidate throughput

Measured 4,096 distinct ordered XOR applications over 64 input-column comparisons, using unchanged seed-401 narrow-XOR observations: **80 fitting rows, 96 score rows and 112 validation rows**. Candidate syntax is prepared outside the timed region. Each implementation receives one warmup and five serial repetitions, with OMP/OpenBLAS/MKL threads fixed to one. Each repetition starts with fresh learning/execution state. Medians below are unprofiled process CPU per candidate.

| Operation | Reference2 | Before this round | Optimized | Improvement | Optimized / Reference2 |
|---|---:|---:|---:|---:|---:|
| Fitting execution, candidate processing and local screening calculation | 4.95 µs | 133.58 µs | **27.62 µs** | **4.84×** | **5.58×** |
| Whole-program verification | 27.63 µs | 169.82 µs | **54.60 µs** | **3.11×** | **1.98×** |

Optimized rates are approximately **36,200 fitting candidates/s** and **18,300 verified candidates/s**. Both measured paths are now within one order of magnitude of Reference2 on this workload. Individual optimized fitting measurements were 28.25, 36.31, 25.08, 27.62 and 26.99 µs; verification measurements were 49.08, 54.60, 55.27, 47.16 and 58.49 µs. Raw repetitions, runnable harnesses and profiles are in [the artifact directory in Git history](../../v9_py/runs/README.md#historical-artifacts).

This compares the existing interfaces, not identical bookkeeping. Reference2 fitting calls its exact match calculation; the active path completes the candidate, records its behavior and calculates the local loss. No new fitting gate is installed in RCA. For verification, Reference2's `score(..., approximate=True)` forces every candidate through score and validation, while the active engine invokes its ordinary whole-program `verify`. Fitting is prepared before timing verification in both implementations. The active objective combines score and validation with the existing equal-partition weights. Reference2 stores structural units on expressions; the active engine still invokes its declared cost model per assessment. All 4,096 candidate predictions were separately checked for equality across these three partitions. This is a throughput measurement, not a learned-solution or acceptance-policy comparison.

## Fixed-work learning checks

Three serial unprofiled trials per case, before and after, use the unchanged observations and at most 650 services with normal early stopping. These are representative diagnostics, not a full protocol. Median learner CPU:

| Case | Before | Optimized | Speedup | Exact on all four partitions |
|---|---:|---:|---:|---:|
| source_0 | 143.05 ms | 95.41 ms | 1.50× | 3/3 before and after |
| sequence | 148.14 ms | 126.07 ms | 1.18× | 3/3 before and after |
| narrow_xor2 | 239.29 ms | 156.34 ms | 1.53× | 0/3 before and after |
| parity3 | 210.39 ms | 186.60 ms | 1.13× | 0/3 before and after |
| nested_arithmetic | 321.76 ms | 190.54 ms | 1.69× | 0/3 before and after |

**All 15 before/after fingerprints match**, covering the selected program, ordered frontier, committed revision count and evidence count. Service counts also match: 394, 498, 650, 650 and 650. This verifies preserved outcomes at fixed work; it does not establish equal internal traces or full-suite learning parity. Stage measurements are saved as `performance-increments/throughput-{before,structure,assembly,final}.json`, including wall times.

## Remaining computational costs

Separate cProfile runs exclude profiler overhead from the speed results. In the representative learning profiles, scoped evidence assembly now accounts for **0.3–0.7%** of run time, compared with 1.5–9.2% in the preceding profile. Structural-key construction is 1.6–2.5% cumulatively. Abstraction proposal work is 1.6–8.3% cumulatively, with witness binding/validation still necessary.

Agenda refresh and offer generation remain **11–21%** cumulatively. Observation and execution account for **14–24%**, and verification including abstraction for **14–27%**. These percentages overlap and must not be added. In the isolated verification profile, recursive structural description costs account for about **18%**, objective ranking **14%**, and evaluation **32%**, relative to cumulative `verify` time. Arbitrary callback caching would need a stronger purity contract; none was invented here.

The throughput result does not change which mathematical ingredients exist at a given service. The three unsolved fixed-work cases remain unsolved. No construction-priority change, fitting threshold, witness restriction or scheduling preemption was added to improve these numbers.

## Correctness and size

- **135 fast tests pass**, up from 128 at the beginning of this round. New coverage checks persistent binding, execution reuse without evidence publication, observation replacement, nested lazy schemas and overrides, incremental acquisition and clearing, offer revision changes, numerical validation, and recomputation of mutable cost assessments.
- Negation: `not(input)`, 1 service; 4/4 fitting and 6/6 verification outputs exact. Immediate expiry retains the incumbent.
- Squaring: `mul(input, input)`, 1 service; fitting MSE 0.000260437 and verification MSE 0.000414694.
- Acquired reuse: an acquired square applied to `mul(input, input)`; 49 services, one admitted definition, zero fitting and verification MSE.
- `git diff --check` passes. Both frozen reference trees have no changes.
- Active source remains **19 Python files**. Counting physical lines, including comments and blanks, recursively under `v9_py/src` gives **3,891 → 3,994 (+103)**. Task runners, tests, references and run artifacts are excluded by this directory boundary. No new production module or orchestration path was introduced.

Tests and minimal-task output are saved in `v9_py/runs/throughput-optimization/tests.txt` and `minimal-tasks.txt`. The final microprofiles cover only their measured phase; earlier `before` and `structure` microprofiles also include setup and should not be used for phase-percentage comparisons.
