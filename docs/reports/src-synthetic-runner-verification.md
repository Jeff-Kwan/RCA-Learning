# src synthetic runner verification

The current runner passed its compatibility tests but the complete learning protocol failed: **0/477 outputs solved exactly across 453 training batches**. All batches completed without crashing. The full fast suite passed **60 tests**.

Measured learner CPU was **201.412 seconds**; total command wall time was **204.487 seconds**. Timings were aggregated once per batch, including overlap groups. No frozen baseline was rerun.

The review found that synthetic reconstruction requirements lack the local `rank()` contract required by the corrected engine, so their reconstruction investigations are skipped. Stop reasons are also sampled after final evaluation, which can misclassify exhaustion as budget expiry. These findings remain separate from the measured learning failures; their contribution has not been isolated.

The [complete run report](../../v9_py/runs/src-protocol-verified-20261210T094134482579Z/README.md) contains the suite breakdown, review findings and links to raw records, every failed case, timings and source hashes. The historical **477/477 learning correctness standard is not met**.
