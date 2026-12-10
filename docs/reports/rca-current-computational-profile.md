# Current computational bottlenecks

Profiled the current working-tree learner on the unchanged seed-401 observations. No production code was changed and no full protocol or MNIST run was performed.

Each case used a maximum of 650 services, with early stopping unchanged. Three serial, unprofiled runs measured process CPU. A separate cProfile run measured attribution. Threads were fixed to one through OMP/OpenBLAS/MKL settings. Profiles and machine-readable results are under `v9_py/runs/current-profile/`.

## Unprofiled measurements

| Case | Median CPU | Services in profiled run | Retained structures | Pending dependencies |
|---|---:|---:|---:|---:|
| source_0 | 141.5 ms | 394 | 223 | 2 |
| sequence | 178.6 ms | 498 | 316 | 3 |
| narrow_xor2 | 257.4 ms | 650 | 449 | 8 |
| parity3 | 231.0 ms | 650 | 445 | 5 |
| nested_arithmetic | 355.5 ms | 650 | 444 | 0 |

These are fixed-work computational diagnostics, not new correctness or budgeted benchmark results. Profiling slowed execution substantially; profiled durations are not used as speed measurements.

## Attribution

Percentages below are cumulative time divided by profiled `RCA.run()` time. Rows overlap: verification calls observation, abstraction verification calls binding, and agenda refresh calls offer generation. **Do not add these percentages.** Generator resume counts likewise are not counts of completed candidates.

| Work | source_0 | sequence | narrow XOR | parity3 | nested arithmetic |
|---|---:|---:|---:|---:|---:|
| Observation/cache lookup and execution | 18.6% | 18.0% | 23.4% | 18.5% | 25.3% |
| Whole-program and abstraction verification | 25.8% | 17.7% | 16.7% | 24.3% | 25.7% |
| Abstraction proposal generation | 11.8% | 16.2% | 3.2% | 2.4% | 17.2% |
| Abstraction validation/reconstruction | 10.6% | 7.7% | 4.9% | 16.0% | 8.5% |
| Agenda refresh/offer generation | 13.5% | 13.1% | 16.2% | 15.6% | 9.0% |
| Fitting evidence acquisition/assembly | 1.6% | 1.5% | 5.1% | 9.2% | 3.8% |
| Raw signature index extension | 0.8% | 0.7% | 1.6% | 3.1% | 1.4% |
| Pair matching | 2.6% | <0.1% | 1.3% | 1.3% | 0.9% |

### 1. Candidate processing remains the largest broad cost

`workflow.observe`, `computation.evaluate/_evaluate`, and `workflow.verify` together traverse, execute and assess many candidates. Observation is invoked 453–923 times across these runs. Memoization helps repeated immutable objects but does not eliminate validation or identity construction for newly materialized syntax. In nested arithmetic, `_structural_key` alone accounts for **8.2% self time**; `_validate` adds **3.0% self time**.

A potential next computational optimization is reducing repeated construction/traversal of identical syntax or safely reusing subexpression execution. Such reuse must preserve lazy routing, schema bindings, contextual overrides and observation identity. The profile does not establish a safe generic assessment-cache key for arbitrary mutable objective/cost callbacks.

### 2. Abstraction has significant actual computation, beyond historical scanning

The old full-history witness scan has been removed. What remains is building new generalizations, binding schemas and checking witness reconstruction. Sequence spends **9.7% self time** in the anti-unification `build` function. Parity3 spends **10.6% self time** in `bind`, with abstraction verification accounting for 16.0% cumulatively.

These costs are not explained by the small signature kernels. Sharing structural work inside newly overlapping witness groups may help. Reducing how often abstraction is selected or narrowing its witness pool would instead be a policy change and is outside the amended scope.

### 3. Offer generation is still repeated every service

Agenda refresh consumes **9–16%** cumulatively. `LearningPolicies.investigations` alone takes approximately **3–6% self time**, rebuilding offers and checking contexts/dependencies. Incremental witness collection fixed the largest historical scan, but it did not make the complete offer set incremental.

Caching unchanged offer fragments under program, language and relevant operand revisions is a possible computational optimization. It must preserve ordering, withdrawal, reactivation and service accounting; this profile does not authorize changing priorities.

### 4. Evidence assembly remains noticeable for parity

`applicable_evidence` accounts for **9.2%** cumulatively and **4.1% self time** on parity3. Direct scoped lookup avoids scanning unrelated behavior records, but the method still walks the frontier and assembles fitting evidence records for requests. A versioned append-only evidence view could reduce rebuilding, provided arbitrary scoped requests and observation replacement remain correct.

### 5. Matching kernels are not the dominant current bottleneck

Raw indexing is **0.7–3.1%**, pair matching is at most **2.6%**, and XOR matching itself is approximately **1.0%** for narrow XOR and **0.4%** for parity3. Further isolated kernel speedups therefore cannot by themselves close the present end-to-end gap.

This agrees with the separately recorded component trace in `performance-increments/components.json`: the required narrow-XOR/parity components were missing at expiry, while sequence had its operands much earlier than its verified solution. Those earlier traces are explanatory evidence, not measurements from this profile. Accelerating existing work and deciding to service different work are distinct changes.

## Reading the profiler correctly

`acquire`, `service_events`, and generator wrappers have large cumulative percentages because advancing them executes nested construction, fitting and verification preparation. Their own self time is small. The large `acquire` percentage must not be described as time spent solely on staged statistical evidence acquisition.

The next computational targets suggested by this profile are structural allocation/traversal, abstraction binding/generalization, unchanged offer construction, and request evidence assembly. The original missing-prerequisite and delayed-service limitations remain separately visible. No claim of Reference2 parity or full-suite correctness follows from this profile.
