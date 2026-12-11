# Verification priority

RCA publishes a completed edit to the verification agenda after retaining its structure and fitting evidence. A requirement can supply an optional `priority_rank(behavior)` from aligned fitting evidence. The bundled exact-match, Boolean, and squared-error requirements use their existing local loss and ranking math. Contextual requirements can delegate to a specialized requirement on the same rows, and reconstruction can reuse its computed rank.

The policy compares ranks within a requirement, observation scope, and program context. Each shortlist holds eight candidates and protects its oldest entry from eviction. The scheduler rotates between available groups. Within a group, every fourth selection takes the oldest edit, and other selections take the best available rank with stable ties. Repeated edits are deduplicated within the revision. A revision or observation-source change clears queued work tied to that context. A reattached proposal can reuse fitting evidence from a cached predictive root requirement when the fitting source and requirement still agree.

Verification uses the existing staged acquisition, whole-program scoring, and commitment path. The synthetic runner uses 64-row acquisition blocks. The verification service accounts for its work, and confirmed benefit credits the discovery provider once. A shortlist eviction preserves the candidate structure and fitting evidence. Objective comparison bounds and declared acceptance constraints remain authoritative for rejection and commitment.

The fast suite passes **150 tests**. Focused coverage includes overtaking, stable ties, oldest-entry service, unranked providers, incomparable scopes, stale revisions and sources, deduplication, retention after eviction, and a weaker noisy fit that improves the verified program. The negation, squaring, and acquired reuse examples also pass. Discovery and verification each take a service for the two minimal examples. Active source grows from **4,145 to 4,306 physical Python lines**, counting files recursively in `v9_py/src`.

## Bounded paired diagnostics

Three alternating pairs per case used fresh learners, one logical CPU, one numerical thread, identical observations, a 0.52 process-CPU-second budget, and 64-row staging on both versions. The pre-priority working source is the comparison baseline. Synthetic success requires exactness on all four partitions. The noisy example uses its declared verification MSE target. Each time is median process CPU in milliseconds.

| Case | Seed | Solved / 3 | Learner CPU | First verified improvement | Ranking CPU | Verification CPU | New verification rows | New retained structures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sequence | 401 | 3 → 3 | 220.18 → 193.51 | 3.44 → 6.27 | 0 → 13.63 | 85.47 → 11.07 | 21,120 → 2,432 | 952 → 1,023 |
| sequence | 1201 | 3 → 3 | 228.47 → 187.61 | 3.31 → 6.25 | 0 → 13.08 | 87.97 → 10.68 | 20,992 → 2,368 | 954 → 1,012 |
| narrow_xor2 | 401 | 0 → 0 | 520.10 → 520.03 | 3.13 → 7.68 | 0 → 15.80 | 107.95 → 18.35 | 18,656 → 3,520 | 1,028 → 1,852 |
| parity4 | 401 | 0 → 0 | 520.17 → 520.09 | 87.05 → 141.34 | 0 → 11.80 | 136.83 → 18.26 | 29,968 → 3,536 | 1,017 → 1,311 |
| conditional | 401 | 0 → 0 | 520.12 → 520.08 | 11.33 → 10.99 | 0 → 43.02 | 236.56 → 42.04 | 54,960 → 8,288 | 1,209 → 1,689 |
| Noisy squaring | 59 | 3 → 3 | 1.69 → 2.08 | 1.66 → 2.05 | 0 → 0.07 | 0.58 → 0.33 | 192 → 128 | 2 → 3 |

Verification CPU includes staged acquisition and full program assessment. The timer subtracts time spent advancing the source of discoveries and excludes initialization. Row counts include newly evaluated verification rows during initialization and the run. Ranking CPU measures time inside the optional hook. All timings include the diagnostic instrumentation in the process budget.

An initial paired sample lost both sequence controls. A tracing run showed the exact edit never entered the queue. Assigning the verified benefit to its discovery provider recovered some of the lost solves. Reusing applicable predictive root evidence after reattachment recovered both in the final sample. The final sample reduces verification CPU and rows across all six diagnostics. Five workloads show a later first verified improvement, the two sequence cases finish faster, and the three challenging synthetic cases still time out.

[Paired trials and reproduction harness in Git history](../../v9_py/runs/README.md#historical-artifacts)
