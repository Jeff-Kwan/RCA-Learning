# RCA v9 incremental refinement

The experiment starts at `39b7c35`. The baseline and each accepted increment used the bundled synthetic protocol and two independent 30-process-CPU-second MNIST fits. The fits used permutation seeds 59 and 60, the existing checked IDX files and operation costs, 48,000 fitting rows, 6,000 verification rows, and 6,000 validation rows. The pilot screening option matches the head-to-head protocol. The runner froze the final verified executable before scoring the official test set. Runs were serial on logical CPU 1 with one numerical-library thread, Python 3.14.7, NumPy 2.5.3 and `PYTHONHASHSEED=0`. The earlier head-to-head used NumPy 2.5.5 and recorded 90.21% for seed 59. The acceptance table uses the freshly measured baseline with the same environment as the increments.

## Accepted changes

- **Resolution and context.** A term can be constructed independently of placement. Unattached resolution accepts an absent requirement and still checks typed bindings and enumerates admissible parameters. Plugins receive a compatible demand for analytical fitting. When row-local behavior cannot represent the effect of a candidate in context, the requirement can evaluate the actual substituted term. Existing aligned replay, pullbacks, fitting samples, and joint fits remain available.
- **Earlier use of parameterized families.** Pending operand demands can use the ordinary frontier recipes with independent cursors to fit templates whose computational operands are already closed. A focused test fits a real affine intermediate for a Boolean result. The same closed term can become a frontier ingredient or participate in a verified edit.
- **Dormant knowledge.** Task initialization examines the acquired catalog and reserves bounded trial work for compatible definitions using their trial history. A definition with substantial earlier expenditure can receive another trial and still resolve through its original declaration. Concrete retrieval considers compatible ingredient types outside the current incumbent's sites. Direct replacement still has a fitting-side relevance check.
- **Acquired witness bindings.** Validation and retrieval share the same reconstruction of formal bindings. Retrieval can offer one known instance through completion, including replacement at its matching incumbent occurrence. Telemetry counts these proposals separately from construction with new bindings.
- **Batch interpretation.** Split modification batches publish common evidence and hypotheses once. Fitting priority follows the candidate it describes. Accounted batch work is distributed across the logical events with a minimum charge of one per event. A focused test compares the same candidates at widths one and two. Pilot observation selection and vectorized kernels retain their existing contracts.
- **Consolidation.** Systematic construction uses the frontier directly. Catalog selection iterates acquired definitions, and scheduling reuses its existing eligible-opportunity clock in both places that need it.

The focused affine transfer probe used the same 70-service allowance in both arms. Across three trials per arm, the inherited relation `intercept = slope + 3` constructed a new binding at slope 6 and matched the fresh arm's verification MSE of 0.003125 with three description units instead of four. Median CPU to the final verified incumbent was 6.945 ms with the inherited relation and 1.416 ms fresh. This demonstrates a new verified binding and a smaller executable. The known-instance test separately demonstrates representational reuse. [Probe and measurements](../../v9_py/runs/incremental-refinement/transfer.jsonl)

## Scheduling experiments

The independent global-service-clock experiment passed the 79-output seed-401 checkpoint and solved 474/477 in the full suite. Its missed outputs shared one Boolean overlap batch at fresh seed 1009. The batch ran to the 0.65 s budget and used 468 exploration and 295 completion services. The accepted policy solved that batch in 0.169 s with 94 exploration and 102 completion services. A focused repeat reproduced the three misses. The experiment was reverted before MNIST evaluation. [Full clock trial](../../v9_py/runs/incremental-refinement/global-clock/synthetic.jsonl) · [Focused repeat](../../v9_py/runs/incremental-refinement/global-clock-overlap-recheck.jsonl)

Removing the periodic verification reservation independently produced 78/79 on seed 401. The missed curriculum task received eight verification services in 818 total services and reached its CPU budget. The accepted policy solved it in 93 services, including 13 verification services. A curriculum-only recheck and a repeat of the complete seed-401 checkpoint passed. The original reservation is retained because one measured trajectory failed the correctness gate. [Reservation experiment](../../v9_py/runs/incremental-refinement/no-verification-reserve-401.jsonl)

The accepted changes use demand-directed template resolution with closed operands. General Cartesian composition of open hypotheses and learning new abstractions from unverified intermediate terms remain open. Specialized preparation, matching, joining, pilot screening, and fitting interfaces remain in use. The active learner continues to use one verification and commitment pipeline.

## Acceptance results

| Increment | Synthetic exact | Learner CPU | Command wall | MNIST seed 59 | MNIST seed 60 | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Reproduced baseline | 477/477 | 28.015 s | 29.951 s | 89.49% | 89.92% | Pass |
| Resolution and demanded templates | 477/477 | 28.275 s | 30.415 s | 89.47% | 89.92% | Pass |
| Dormant and concrete retrieval | 477/477 | 28.490 s | 30.326 s | 89.47% | 89.92% | Pass |
| Validated witness bindings | 477/477 | 28.243 s | 30.133 s | 89.47% | 89.92% | Pass |
| Batch evidence and accounting | 477/477 | 29.010 s | 30.926 s | 89.47% | 89.92% | Pass |
| Final consolidation | 477/477 | 28.437 s | 30.285 s | 89.49% | 89.92% | Pass |

All 453 synthetic batches in each passing run terminated under the learning policy. Final learner CPU was 1.5% above the remeasured baseline. Time to the first satisfactory incumbent summed to 28.232 s versus 27.821 s. Verification services went from 6,764 to 6,709, with 849 and 837 full program assessments. Mean final frontier size was 308.1 and 309.1. Median description cost was 18 and 18. The final run admitted 137 definitions, proposed 228 validated instances, and used an acquired definition in 21 final batches versus 1 at baseline.

| Final MNIST | Actual CPU | Official test cross-entropy | Description units | Estimated execution µs per image |
|---|---:|---:|---:|---:|
| Seed 59 | 30.025 s | 0.36296 | 362 | 2.555 |
| Seed 60 | 30.006 s | 0.36743 | 353 | 2.494 |

The final fast suite passed all 196 tests. Saved MNIST executables reproduced their predictions after reload.

[Run summary and partition metrics](../../v9_py/runs/incremental-refinement/summary.json) · [Acceptance command script](../../v9_py/diagnostics/incremental_refinement/check.py)
