# RCA v9 structural and algorithmic consolidation

The starting point was the audited working tree. The change unifies the interpretation of typed seeds across replacement, reconstruction, deferred binding and inherited reuse. It also consolidates publication and verification state, and retires the separate snapshot route matcher for integer conditionals. The agenda retains the same opportunity keys, independent service histories, reservations and waiting/productivity policy.

## Actual changes

| Increment | Mechanism retired | Distinctions preserved |
|---|---|---|
| E1 — Comparative preparation | Staged verification passes its substituted root to full assessment. The general iterable acquisition stage and second substitution for a staged survivor are gone. | Ordered verification blocks, early rejection bound, full objective/constraint check, fresh cost callbacks, and charge per block. |
| E2 — Publication state | The ordered publication index materializes wrappers in place when a fitting consumer first reads them. The parallel per-scope wrapper map is gone. | Fitting wrappers stay lazy. Snapshots are stable until publication changes. Numerical residency, typed chronological lookup and ordered cross-scope reuse remain distinct. |
| E3 — Seed resolution | Replacement and deferred work share one typed pool traversal. Deferred parameterized recipes and acquired recipes use one recipe driver. The traversal no longer packages each already closed operand seed as a synthetic discovery. | Predictive and reconstruction replacement use a snapshot. Pending work uses the unread tail from its own cursor, tracks attempted structural bindings, and can fit parameterized families over closed operands. Reconstruction still requires its own discrepancy/cost rank. Ordinary construction retains its own progress and interleaving. |
| E4 — Capability execution | Snapshot, live-bank, pending and fresh-batch proposals use one directed result driver. Preparation also uses the driver with a payload validation size. | Live typed bank access and fresh requests for incumbent-relative batches remain explicit. Each method still uses its own readiness, scope, allowable evidence and mathematical kernel. A screened open candidate refits on the normal fitting scope. |
| E5 — Result interpretation | There is one capability-result interpreter for bulk prepared behaviors, evidence, explicit edits and hypotheses. The separate `_complete_results` layer and first-result re-read are gone. Enqueue reuses the already compacted service evidence. The one program verification per service uses its existing origin and source directly in place of the two per-assessment attribution maps. | Prepared tiles publish in bulk. The bounded splitting of explicitly batched edits returned directly by an investigation remains, as does translating a capability's explicit edit to a typed seed for completion. Both cover supported inputs with distinct invariants. |
| E6 — Verification groups | A group owns its ordered candidates, comparable incumbent rank, FIFO turn and promising count. The separate maps that tracked rank, turns and promising counts are gone. | Active group order, temporarily drained groups, revision and source epochs, stale edit checks and deduplication before enqueue versus after rebase. A drained group refilling in the same revision keeps its turn. |
| E7 — Inherited seeds | One catalog supplies inherited concrete terms. The parallel inherited term tuple and mutable trial-source side channel are gone. Known witness instances and inherited recipes use the common resolution path. | Concrete screening, first known binding, trial bounds, dormant resolution and distinction between trial expenditure and verified contribution. The source travels with the discovery until service accounting. If a deadline ends a concrete attempt before it returns evidence or an empty result, the service still carries the work charge, and no per-term activation is recorded. |
| Level C — Integer conditional matching | The separate snapshot route-matching loop and its callback are gone. The same packed route join consumes a finite snapshot or the live typed bank. | Known-gate route equality, structurally distinct aliases, lazy execution, and whole-program verification. Snapshot state is local to the invocation. Live indexes retain their own scope and cursors. |

The isolated physical deltas were −12 lines for E1 and zero for E2. E3 added 16 lines at its checkpoint to make cursor lifetime explicit. E4 removed five lines by replacing its duplicated method loops. E5 added one physical line while removing three substantive lines at its checkpoint. E6 added 12 lines and E7 added four before the final ownership cleanup. The integer conditional change removed 23 lines after updating the plugin declaration. Final review removed another 11 lines across the driver, queue, publication and inherited seed paths.

The conditional snapshot path now orders candidates by the packed join’s registration and alias iteration rather than the previous gate-by-gate nested loops. It can also charge a different number of probes when route signatures are shared. A small exhaustive test compares both feed modes to direct rowwise routing on reordered rows, with a non-byte-aligned mask, constant gates and distinct structural aliases. Existing late-evidence, reconstruction and held-out verification checks still apply. This change matched the saved deterministic traces because those workloads did not expose the changed snapshot order.

The specialized contracts for execution, admissibility, enumeration, mathematical completion, pullbacks and generalization remain. Proposal and join methods may contribute different work under the same site. Snapshot and live queries have different cursor and evidence lifetimes, and a bounded stochastic proposal may need a fresh incumbent for each batch. The common driver no longer requires a separate request/interpretation loop for each of those delivery modes. Adding a method with one of those modes uses the existing declaration and returns ordinary hypotheses and evidence. Introducing a new activation or proof contract still requires an explicit engine change.

## Source size

Counted all Python source under `v9_py/src`, using the [audit method](rca-algorithmic-complexity-audit.md). Substantive lines contain non-documentation Python tokens. The control count includes branches, loops, try blocks, ternaries and comprehension generators.

| Scope | Physical before → after | Substantive before → after | Control nodes before → after |
|---|---:|---:|---:|
| Production | 6,480 → 6,462 | 5,314 → 5,289 | 1,410 → 1,398 |
| Generic learner excluding telemetry | 3,814 → 3,819 | 3,180 → 3,175 | 878 → 877 |
| `workflow.py` | 1,910 → 1,913 | 1,764 → 1,757 | 532 → 530 |

**The generic learner did not reach the 10% reduction target.** The audit estimated 270–405 fewer generic physical lines across E1–E7. In implementation the separate *pieces of state* could disappear while the validity, ordering and accounting rules that governed them still needed code. The strongest example was verification groups. Making the group own its state eliminated parallel maps, but retaining same-epoch turns after draining and rerunning eligibility after a source change required an explicit lifetime. Combining capability drivers eliminated repeated invocation logic, but did not eliminate their different schedulable lifetimes, prepared behavior validation, staged/full evidence checks, or external edit batching. The production reduction is 18 physical lines and 25 substantive lines. These results do not substantiate the audit's original size estimates.

## Verification

**Fast tests.** All 196 existing tests and three added focused tests pass. The added tests check reuse of a staged survivor’s root with fresh cost callbacks, a verification group draining and refilling without losing its FIFO turn, and the conditional route oracle. Existing tests still cover lazy/routed execution, invalid and delayed bindings, typed evidence, retained aliases, cache eviction and reload, batched edit charges, rebasing, abstraction and concrete transfer.

**Deterministic comparisons.** Used the saved [fixed-work trace runner](../../v9_py/diagnostics/consolidation/trace.py) with zero, counted and verification-weighted CPU clocks. E1 and cumulative E2 matched independently. Subsequent seed, capability, publication and verification/reuse stages, and the final candidate including the conditional join, matched the saved traces byte-for-byte. Each comparison covered 79 runs per clock and 21,684 services in total. The trace compares realized trajectories at fixed logical work. The separate route oracle checks mathematical coverage where the saved trajectories do not exercise the snapshot ordering difference. [Run artifacts](../../v9_py/runs/structural-consolidation/)

**Timed comparison.** Used the saved 477-output protocol and nominal 30-process-CPU-second warmup/split/cost protocol for MNIST seeds 59 and 60, with single-thread settings, hash seed 0, CPU affinity 1 and the existing pilot-candidate option. The initial seed/driver snapshot consumed 33.086 synthetic learner CPU seconds against the saved 26.896. A fresh run of the starting code under the current conditions used 34.639 seconds and solved all outputs. The same-host control isolated the cross-run timing shift without rerunning the frozen learner or changing the policy.

| Snapshot | Synthetic exact | Learner CPU / command wall | MNIST seed 59 test | MNIST seed 60 test |
|---|---:|---:|---:|---:|
| Saved starting code | 477/477 | 26.896 s / 28.898 s | 89.47% | 90.18% |
| Starting code retimed | 477/477 | 34.639 s / 61.14 s | — | — |
| E1–E4 | 477/477 | 33.086 s / 58.594 s | 89.39% | 89.82% |
| Through conditional matcher, before final cleanup | 477/477 | 33.903 s / 48.933 s | 89.39% | 89.60% |
| Final candidate | 477/477 | 32.105 s / 58.000 s | 89.27% | 89.82% |

The final synthetic run solved all six seed-1009 Boolean overlap outputs and all 35 seed-401 curriculum outputs. All 453 batches ended under the learning policy with zero budget exits. It used 7.3% less learner CPU than the retimed starting code, and 19.4% more than the older saved measurement. The timed comparison is one full run per snapshot. [Saved starting results](../../v9_py/runs/consolidation/summary.json) · [Final commands](../../v9_py/runs/structural-consolidation/accepted/commands.jsonl) · [Final synthetic records](../../v9_py/runs/structural-consolidation/accepted/synthetic.jsonl)

| Final MNIST seed | Fit accuracy / CE | Verification accuracy / CE | Validation accuracy / CE | Official test accuracy / CE | Process CPU / wall |
|---|---:|---:|---:|---:|---:|
| 59 | 89.16% / 0.37843 | 89.32% / 0.38144 | 89.43% / 0.38348 | 89.27% / 0.37820 | 30.012 s / 54.146 s |
| 60 | 89.66% / 0.36919 | 89.70% / 0.36944 | 88.90% / 0.38820 | 89.82% / 0.37038 | 30.007 s / 50.755 s |

Both models reproduced all partition predictions after reload. Dataset, split and cost hashes match the saved protocol. [Seed 59 metrics](../../v9_py/runs/structural-consolidation/accepted/mnist-59/metrics.json) · [Seed 60 metrics](../../v9_py/runs/structural-consolidation/accepted/mnist-60/metrics.json)

## Further consolidation

No production attempt was reverted. The timing investigation kept the implementation and retimed the starting snapshot after the saved-versus-fresh difference appeared. No additional matching family was removed. The remaining live and snapshot XOR/inverse paths have different demand coverage, fallback behavior or candidate order. Replacing one would require a separate oracle and timed acceptance.

The follow-up below implements a single edit-emission boundary whose contract covers raw capability results and direct investigator results. Direct investigators can emit multiple completed edits with fit evidence distributed across their service events. Capability producers can emit batches of hypotheses that fit and produce multiple edits in order. Both behaviors retain the same budget charges in the shared iterator. A remaining candidate is deriving publication views directly from the ordered bank without retaining the materialized snapshot tuple. The current tuple gives snapshot clients a stable, efficient read, so any replacement needs a profile under bank growth and cache eviction.

## Resolution and edit-emission follow-up

One result iterator now handles capability findings, typed seed streams and formed edits. It replaces `capability_results`, `completed`, `resolve_seeds` and `service_events`. Both raw findings and formed edit batches share one emission loop, with one edit per event and the original charge on the first emitted event. Already resolved single events pass through directly. Raw findings still send evidence before candidates. Formed edit batches share their evidence on the first event and attach priority only to the matching edit. Prepared behavior tiles still publish in bulk. [Resolution and emission](../../v9_py/src/workflow.py#L1116)

Ordinary and deferred seed traversal, parameter fitting and admissibility checks still produce their existing outcomes. A completed event can refer to one term as behavior, hypothesis and replacement. The service now retains that term once in discovery order while recording each hypothesis activation as before. Verification consumes its already rebased edit directly. Agenda allocation, reservations, revisions and accounting remain the same. [Service processing](../../v9_py/src/workflow.py#L687)

| Scope | Physical before → after | Substantive before → after | Control nodes before → after |
|---|---:|---:|---:|
| Production | 6,462 → 6,452 | 5,289 → 5,281 | 1,398 → 1,396 |
| Generic learner excluding telemetry | 3,819 → 3,809 | 3,175 → 3,167 | 877 → 875 |
| `workflow.py` | 1,913 → 1,903 | 1,757 → 1,749 | 530 → 528 |

The generic learner is now five physical lines below the original audited baseline. The fast suite passes **201 tests**. The two added cases check mixed capability results preserve evidence order and work charges, and that a term shared by evidence, a hypothesis and an edit is retained once. The follow-up uses deterministic trace verification. The benchmark results above describe the preceding checkpoint.

The saved trajectories matched byte-for-byte under all three clock models. Each clock covered 79 runs. The zero, counted and expensive-verification models covered 7,221, 7,221 and 7,242 services respectively. [Saved trajectories](../../v9_py/runs/structural-consolidation/)
