# RCA shared evidence and overlap recovery

Both final synthetic trials solved 477 of 477 outputs on fit, score, validation, and held-out observations. The additional overlap trial solved 36 of 36 outputs. All three runs used the original budgets and reached the engine's satisfaction stop. The full runs each evaluated 453 learning batches.

| Run | Exact outputs | Learner CPU (s) | Command wall (s) |
|---|---:|---:|---:|
| Final full trial 1 | 477/477 | 19.929 | 21.207 |
| Final full trial 2 | 477/477 | 20.990 | 23.245 |
| Final overlap repeat | 36/36 | 1.746 | 2.156 |
| Previous source run | 470/477 | 34.730 | 35.833 |
| Saved Reference2 median | 477/477 | 8.595 | 9.357 |

Learner CPU counts each batch once. The final commands ran serially on CPU 1 with OpenBLAS, OMP, MKL, and Numba limited to one thread and Python hash seed 0. The earlier source result and Reference2 measurements came from saved artifacts. The two current full trials spent 1.570 and 1.650 CPU seconds on overlap, compared with 7.029 seconds in the previous source run and 1.104 seconds for the saved Reference2 median.

## Causes and corrections

- Integer subtraction joins used a separate pair pool for each output target. Boolean XOR joins also tied pair construction to the target. The plugins now share pair codes and operand observations across matching requests with the same observation source, ordered scope, and applicable encoding. Boolean projections with different row masks keep separate pair pools. Target lookups and result cursors stay separate. Structural alternatives remain available even when they have equal observed signatures.
- The matchers yielded work-only results after successful probes. A later service had to expose the match. An outgoing hit now carries the probe's work in the service that discovers it. RCA retains discoveries produced at the deadline and requires whole-program verification before commitment.
- A running investigation could see new published behavior but request additional scoped rows only when it started. Bank readers now acquire missing fitting behavior on demand under the existing acquisition allowance. Index ownership remains tied to the observation source and scope. A new requirement or program context can reuse applicable raw evidence with its own matching cursor.
- The agenda was rebuilding active offers and repeatedly identifying live streams. RCA reuses compatible offers, checks exhaustion against new evidence revisions, and checks contextual dependencies before advancing a stream. The allocation policy gives one of every eight turns to an eligible indexed investigation for an open local requirement when such work exists. A local fitting certificate affects allocation only. Existing ordinary exploration and verification turns remain available.
- A conditional stream timed out in two intermediate full runs before publishing an exact candidate. The conditional matcher now shares each route check across branches with the same fitting equality mask and retains every branch structure. Bounded vectorized kernels publish atomic pair evidence and register routed inputs in larger tiles under the scratch limit. The affected stream went from roughly 421 services when solved to 229 in all six targeted repetitions and both final full runs. Its final full-run CPU measurements were 140 and 162 ms on the original 320 ms budget.

## Trace of previously missed overlap outputs

The trace replayed the six batches three times each under their original 650 ms process-CPU budgets. The table reports medians in CPU milliseconds from learner initialization. Components in the final executable were checked on all four partitions after training. These instrumented times include tracing overhead.

| Batch | Output | Match found | Published | Whole-program verification | Reference2 exact score |
|---|---|---:|---:|---:|---:|
| Integer 1009 | root_1 | 130.9 | 131.3 | 133.6 | 96.7 |
| Integer 1103 | root_1 | 110.6 | 111.0 | 113.4 | 147.9 |
| Integer 1103 | root_2 | 138.2 | 138.6 | 140.6 | 147.3 |
| Integer 1201 | root_0 | 93.0 | 93.5 | 95.9 | 152.2 |
| Integer 607 | root_1 | 153.4 | 153.7 | 155.6 | 132.4 |
| Boolean 401 | root_2 | 124.4 | 124.8 | 126.9 | 30.2 |
| Boolean 607 | root_2 | 140.6 | 140.7 | 142.2 | 29.3 |

All 21 previously missed output instances were published in the same service as the mathematical match and selected for verification on the next service. The largest match-to-publication gap seen in the traces was 0.47 ms. The earlier integer traces measured 11,440–18,502 repeated pair visits per batch over shared operand prefixes. Current integer overlap traces built one compatible pair index per full fitting scope with 6,463–10,550 pair recipes in total per batch. Each requirement still performs its own target probes. These runs stopped at exact solutions, so the pair totals also reflect earlier termination.

## Remaining runtime difference

The median full-run learner CPU was 20.460 seconds, down 41% from the previous source run and 2.38 times Reference2's saved median. The curricula account for about 6.25 seconds of the 11.87-second gap. In the final two runs, verification took 5.492 and 5.777 seconds across 6,082 and 6,081 services, acquiring 1,139,968 and 1,139,776 rows including initialization. The previous source run spent 7.934 seconds on verification and acquired 1,668,688 rows.

Reference2 scored exactly three candidates per traced overlap batch, using its shared bank to verify one fit match per goal. RCA still does per-target probing and several staged comparisons before it verifies useful edits. The sampled profiles attribute remaining CPU to additive probes, agenda refresh, staged comparison, and scoped execution. In the sampled high-cost curriculum conditional, comparative acquisition took 0.095 seconds cumulatively under cProfile, agenda refresh took 0.085 seconds, and additive proposal work took 0.073 seconds. These profiled figures describe attribution rather than uninstrumented runtime.

## Verification and artifacts

All 161 fast tests passed. Six new focused tests cover shared additive and XOR evidence across targets, late operands, same-service publication and accounting, scope and source separation, reuse across program revisions and site changes, and preservation of structural aliases in conditional matching.

- [Final full trial 1](final-1.jsonl)
- [Final full trial 2](final-2.jsonl)
- [Final overlap repeat](final-overlap.jsonl)
- [Command timings](final-timing.json)
- [Final overlap traces](final-overlap-traces.jsonl)
- [Profiles](profile.txt)
