# RCA v9 behavior-preserving consolidation

The reference is the accepted working tree at the start of this round, including the previous incremental refinement. The timed comparison uses that implementation's [acceptance run](../../v9_py/runs/incremental-refinement/summary.json). An isolated copy of the starting source generated the fixed-work reference traces.

## Consolidated mechanisms

- The contextual requirement cache stores the occurrence path with its requirement. Commit invalidates the pair in one place. Batch proposal and bank-consumer applicability share one site cache. Verification source identity comes from the existing verification epoch.
- Observation cache misses share one publication path for fresh and stitched results. Staged verification uses completion of the block loop to publish survivors. It preserves rejection records, work charges, scope validation, and whole-program verification.
- Enumerated and deferred bindings share the same operation for updating the hypothesis and clearing the resolved demand. Reconstruction requests observe the region through one method, with the existing exception boundaries. Commitment reuses one traversal of the new program for credit, witnesses, and frontier registration.
- Integer and real conditionals use the same lazy execution and pullback implementations. Scalar and sequence integer operations share inverse-matching declarations. Complementary and XOR matching share the charged raw-evidence preparation path.
- The bundled objectives use common fitting-rank and nonnegative-loss comparison callbacks. They keep their own losses, predictive ranks, and fitting methods.

The intentionally separate mechanisms include ordered execution and publication caches, full and staged verification, and specialized kernel proposal and indexing paths. They serve different validity, ordering, or performance requirements. The consolidation removes 33 physical production lines, including plugin code. The reduction is modest and concentrated in repeated responsibilities.

## Deterministic checks

The [trace runner](../../v9_py/diagnostics/consolidation/trace.py) compared 79 runs per clock using fixed work budgets. It covered seed-401 synthetic tasks with inheritance, minimal Boolean and squared-error runs, transfer using an acquired definition, and image proposals with pilot screening and rectangles. It compared per-service investigation subjects and expenditure, ordered discovery and assessment records, commits, final objective ranks, acquired definitions, ordered frontiers, and termination. It excluded timestamps and run-local object IDs.

All traces matched under zero service CPU, deterministic per-call CPU, and a clock that assigned higher CPU to verification. The last clock changed the reference trajectory in 76 of the 79 cases. The three comparisons covered 21,684 completed services. All 196 fast tests passed. The applicability-cache test now inspects the shared site cache and checks the same providers.

## Production source size

Physical lines in every Python module under `v9_py/src`, including blank lines, comments, and production plugins. Tests, runners, and frozen references are outside this count.

| Module | Before | After | Change |
|---|---:|---:|---:|
| `computation.py` | 658 | 658 | +0 |
| `frontier.py` | 76 | 76 | +0 |
| `language.py` | 208 | 208 | +0 |
| `memory.py` | 170 | 170 | +0 |
| `objectives/categorical.py` | 93 | 91 | -2 |
| `objectives/comparison.py` | 29 | 39 | +10 |
| `objectives/exact_boolean.py` | 69 | 67 | -2 |
| `objectives/exact_match.py` | 140 | 138 | -2 |
| `objectives/squared_error.py` | 89 | 87 | -2 |
| `plugins.py` | 218 | 218 | +0 |
| `policies.py` | 252 | 252 | +0 |
| `primitives/boolean.py` | 444 | 468 | +24 |
| `primitives/image.py` | 108 | 108 | +0 |
| `primitives/integer.py` | 281 | 268 | -13 |
| `primitives/matching.py` | 405 | 391 | -14 |
| `primitives/product.py` | 73 | 73 | +0 |
| `primitives/real.py` | 214 | 200 | -14 |
| `primitives/scores.py` | 387 | 387 | +0 |
| `primitives/sequence.py` | 139 | 130 | -9 |
| `representation.py` | 230 | 230 | +0 |
| `scheduler.py` | 92 | 92 | +0 |
| `telemetry.py` | 219 | 219 | +0 |
| `workflow.py` | 1,919 | 1,910 | -9 |
| **Total** | **6,513** | **6,480** | **-33** |

## Timed acceptance

| Measure | Accepted reference | Consolidated |
|---|---:|---:|
| Synthetic exact on all partitions | 477/477 | 477/477 |
| Synthetic learner CPU | 28.437 s | 26.896 s |
| Synthetic command wall | 30.285 s | 28.898 s |
| MNIST seed 59 test accuracy / cross-entropy | 89.49% / 0.36296 | 89.47% / 0.36945 |
| MNIST seed 60 test accuracy / cross-entropy | 89.92% / 0.36743 | 90.18% / 0.36290 |

The consolidated learner used 5.4% less synthetic learner CPU in this comparison. All 453 synthetic batches ended under the learning policy. The timed MNIST fits used 30.007 and 30.016 process CPU seconds. Dataset, operation-cost, and split hashes match the reference. Both saved models reproduced their predictions after reload. Timed search can reach a different commitment before the deadline.

[Run and partition metrics](../../v9_py/runs/consolidation/summary.json)
