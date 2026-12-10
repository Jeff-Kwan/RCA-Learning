# Optional RCA telemetry

Implemented `v9_py/src/telemetry.py` with `Telemetry(trace_limit=0)`, passed as `RCA(task, telemetry=collector)`. `run()` still returns `LearningState`; `collector.report()` returns a completed summary, including after an exception. The original exception propagates. Starting another run resets the collector and leaves previously returned reports intact.

No learning method, scheduler priority, budget, retention criterion or objective rank was changed. Both frozen references remain untouched. No full synthetic or MNIST benchmarks were run for this change.

## Available readings

- Run CPU/wall duration, declared budgets, completed services and the actual exit branch: budget, policy, exhausted agenda, no selection despite eligible work, or exception.
- Initial and final rank/feasibility, commit count, first objective satisfaction, first feasible satisfactory incumbent, and elapsed CPU/wall time afterward. Whether all declared constraints are established is reported separately.
- Services, expenditure, existing service CPU, pending/exhausted outcomes and reported gain by investigation purpose. A missing gain stays unmeasured; commits are still counted when `objective.gain()` returns `None`.
- Hypotheses delivered in lifecycle evidence, completed assessments, full-program assessments and newly retained structural computations. These are different counts; structural novelty is not semantic equivalence.
- Successful `RCA.observe()` calls, evaluated row occurrences, reused row occurrences and exact cache hits, separated into fitting and verification roles. Early comparative rejection and invalid staged execution are distinct outcomes.
- Abstraction proposals, invalid abstraction validation/reconstruction, valid abstraction assessments, utility/policy rejection and admission decisions. Existing per-definition hypothesis activations and capability CPU are reused. Final-program occurrences and improving-program revision references do not claim independent causal contribution.
- Final frontier, pending dependency, behavior cache, requirement cache and index-instance counts. Plugin-internal index sizes and RAM allocation are unmeasured.

Service and capability CPU are overlapping views, not additive phase timings. Acquisition counts describe successful engine observation calls; they are not instrumentation of every primitive execution or plugin-owned fitting calculation. Invalid abstraction counts include schema, witness and cost-validation failures caught by the existing validation path. Sparse aggregate fields are omitted when no corresponding event occurred.

## Integration and storage

The collector is 163 physical source lines. `workflow.py` adds 48 net lines, including explicit termination recording and exception finalization, with 14 guarded collector call sites. All counter names, aggregation and trace/report construction live in the collector. It reads only newly appended evidence using a list cursor and scans the final program once. It does not retain observations, candidate programs or a second learning history.

Default storage consists of aggregates and a fixed number of progress snapshots. `trace_limit` bounds the combined service/commit trace; dropped records are counted without losing totals or milestones. Storage scales with investigation purposes, final language-use records and the declared trace bound, not the number of services. The report is constructed once after learning stops. Serialization and file output remain caller-owned.

One deliberate adjustment to the proposed timing approach: satisfaction is classified from each stored rank immediately at initialization/commit, instead of retaining every commit rank until termination. This reconciles exact first-satisfaction milestones with bounded telemetry storage for arbitrary objective satisfaction contracts. These pure rank checks invoke no fitting, loss, prediction or verification. Commit timestamps precede classification. Elapsed time after satisfaction includes remaining service accounting and termination checks even when there is no subsequent investigation.

The synthetic adapter attaches the summary after training and before its existing partition evaluations. Overlap records repeat the batch summary; aggregate it once per `batch_id`. The existing `stop` field is preserved, while `telemetry.run.termination` records the actual engine exit branch. The adapter enables telemetry within the unchanged training allowance; time spent collecting is not subtracted from that allowance.

## Verification

**121 fast tests passed**, including seven focused telemetry tests and updated runner assertions. Tests cover:

- Identical selected structures, revisions, service decisions, evaluation sequences, and objective loss/requirement call counts with telemetry enabled/disabled at deterministic work budgets, across Boolean, numerical and acquired-definition reuse tasks.
- Exactly one aggregate update per completed service and commit, agreement with agenda expenditure/CPU, and commits with no scalar gain.
- Deterministic clock checks for first satisfaction and elapsed time afterward; initial satisfaction, feasibility, bounded traces, reset/isolation and report stability after post-training evaluation.
- Budget expiry, exhausted work, exception propagation, staged rejection, full assessment, cache reuse and aligned cross-scope row acquisition.
- Invalid witness rejection versus utility rejection and admission/use of acquired definitions. No additional held-out access occurs in learning.

Minimal task results with telemetry enabled are saved in `v9_py/runs/telemetry-check/`:

| Task | Services / revisions | Fit mean loss | Verification mean loss |
|---|---:|---:|---:|
| Negation: `not(input)` | 1 / 1 | 0 | 0 |
| Noisy squaring: `mul(input,input)` | 1 / 1 | 0.000260437 | 0.000414694 |
| Acquired square applied to the square | 49 / 4 | 0 | 0 |

In this diagnostic run, reuse first reached a feasible satisfactory incumbent at approximately 2.703 ms CPU and spent a further 29.440 ms before terminating. These readings demonstrate separation of discovery and later development; they are not a benchmark comparison or an overhead estimate. Finer phase timings, peak RSS and internal plugin index-entry counts were intentionally left unmeasured.

All physical Python lines under `v9_py/src/**/*.py`, including comments and blanks: **3,556 → 3,767 (+211)**; **18 → 19 files**. Tasks, tests, references and artifacts are excluded from that count.
