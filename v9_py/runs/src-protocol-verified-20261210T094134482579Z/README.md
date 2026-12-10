# Full src synthetic protocol verification

**Learning result: 0/477 outputs solved exactly.** All 453 training batches completed without a runtime exception. The runner exited with status 1 and reported 477 failures. No output was exact even on any single fitting, score, validation or held-out partition.

The full fast suite passed **60 tests in 1.569 seconds**, including runner checks, the parameter-continuation regression and semantic execution equivalence of all 477 target expressions across the four partitions. Execution equivalence establishes the correctness of the declared operations for those expressions; it is not a learning result.

## Command and measured results

Run from `RCA Learning`, with default seeds, budgets and case counts:

```sh
python -B -m v9_py.tasks --panel all --exact-suite all \
  --output v9_py/runs/src-protocol-verified-20261210T094134482579Z/all.jsonl
```

| Suite | Outputs | Training batches | Exact outputs | Learner CPU, s | Learner wall, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standalone | 57 | 57 | 0 | 29.664 | 30.139 |
| Streams | 120 | 120 | 0 | 38.447 | 38.963 |
| Curricula | 210 | 210 | 0 | 109.281 | 110.193 |
| Overlap | 36 | 12 | 0 | 7.805 | 7.896 |
| Depth | 54 | 54 | 0 | 16.214 | 16.291 |
| **Total** | **477** | **453** | **0** | **201.412** | **203.482** |

Command wall time was **204.487 seconds** and command CPU was **202.484 seconds**. The declared sum of training CPU budgets was 201.240 seconds. Learner timings exclude task generation/declaration and final prediction/evaluation. Overlap components repeat their batch timings; totals above count each `batch_id` once.

The run completed 296,496 services and 925 program revisions, with a median of 696 services per batch. All 453 batches were recorded as stopping at their budgets. Acquired definitions were present in 61 batch results; their presence includes inherited language and does not prove new admission or contribution in each batch.

For example, historical standalone `sequence`, seed 401, completed 751 services and six revisions but selected only `shift(input, -2)`. Its errors were 1,078/1,280 fitting values and 7,100/8,192 held-out values. The result demonstrates partial development, not an exact solution to the requested sequence computation.

## Compatibility review

The runner uses `src.RCA` for training and prediction. Reference2 is used to generate unchanged target observations. Incumbents depend on declared types, not target expressions. Construction receives fitting observations; verification combines score and validation observations with equal split weights. Held-out labels are used only in evaluation after learning. Overlap uses one product-valued program and budget. Language carries forward within stream/curriculum groups, with standalone tasks reset independently. The full output inventory and batch timing duplication were checked after completion.

Two issues remain in the submitted implementation:

1. **Synthetic reconstruction is disabled by a contract gap.** `ExactMatch.discrepancy()` returns `ExactRequirement`, which has no `rank()` method. The corrected engine requires a declared local discrepancy ordering and therefore immediately skips these reconstruction investigations. The plugin should supply a fitting-scope reconstruction rank consistent with its declared loss and costs, without applying verification-only weights. This finding does not establish how much of the measured failure it explains.
2. **Stop reasons are sampled after final evaluation.** `train_batch()` checks `engine.budget.available()` while building records, after held-out prediction, metrics and definition serialization. Post-training work can therefore turn an actual exhaustion stop into a recorded budget stop. Capture the stop reason immediately after `engine.run()`. The CPU and wall totals are already captured immediately after learning and are unaffected by this reporting issue.

The parameter-binding continuation fix is present and its focused regression passes: committing an early read no longer discards subsequent parameter choices. No learner or runner code was changed during this measurement, and every recorded source hash still matched at completion. The two compatibility findings above are reported for follow-up rather than attributed as proven causes of all 477 failures.

This run **fails the historical 477/477 learning correctness standard**. Passing semantic and fast tests does not establish historical learning or performance parity. No frozen baseline was rerun, and no benchmark-specific tuning was applied.

## Artifacts

- [All output records](all.jsonl)
- [Aggregated measurements](summary.json)
- [All failed cases and partition error counts](failures.csv)
- [Command log](command.log)
- [Command, environment, timings and source hashes](metadata.json)
