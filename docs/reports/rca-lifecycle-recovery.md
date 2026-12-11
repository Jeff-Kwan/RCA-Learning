# RCA lifecycle and completion recovery

The active learner solved **470 of 477 outputs** under the original synthetic protocol budgets. It kept all 406 previous solves and added 64. Learner CPU fell from **85.34 to 34.73 seconds**, and command wall time was **35.83 seconds**. CPU totals count each of the 453 training batches once. Exactness requires matching the fit, score, validation, and held-out partitions.

| Suite | Previous exact | Current exact | Previous learner CPU | Current learner CPU |
|---|---:|---:|---:|---:|
| Standalone | 42/57 | 57/57 | 13.55 s | 6.17 s |
| Streams | 118/120 | 120/120 | 24.55 s | 4.53 s |
| Curricula | 193/210 | 210/210 | 34.57 s | 14.98 s |
| Overlap | 4/36 | 29/36 | 7.80 s | 7.03 s |
| Depth | 49/54 | 54/54 | 4.87 s | 2.01 s |

Reference2 remains ahead at 477/477 and 8.595 seconds median learner CPU in its saved runs. The current command returned status 1 for seven overlap misses. Six shared overlap batches reached their budgets. The other 447 batches met the stopping policy.

## Changes by owner

- **Evidence and construction.** Typed pending work keeps a cursor over the live operand bank. Boolean conjunction and disjunction, integer addition and subtraction, and sequence addition and subtraction process extensions of the bank. Batches of atomic reads publish behaviors directly under the prepared-evidence contract. Conditional matching continues reading new branches and gates while earlier structural alternatives await publication.
- **Feasibility and pair relationships.** Conjunction checks that each operand can cover the required true rows before looking for a partner. Disjunction uses the equivalent rule on complements. Integer subtraction can match two sums using packed modular fingerprints. Fingerprint hits propose terms for the shared verification path.
- **Context and dependencies.** Product decomposition lets the separable exact-match objective expose a fitting requirement for one field. The engine can identify an unchanged requirement across revisions and continue its evidence stream. For contexts without a specialized requirement, fitting priority can use contextual forward evaluation through the objective's local ranking contract. Queued edits may rebase to the latest program when their site is preserved or the declared requirement still applies. Verification evaluates the rebased whole program against the current incumbent.
- **Retention and verification.** Fitting ties preserve pending edits. Declared structural cost can break a priority tie. Verification favors groups with an applicable fitting improvement when recent service cost supports doing so, with turns reserved for older work. A selected edit can acquire up to 64 new rows per block, stop on an existing comparison bound, and complete the whole verification in one service. Work counts include all processed blocks.

Active Python source grew from **4,506 to 4,802 physical lines**, counting files recursively under `v9_py/src`. The **155 fast tests** cover preservation through tied priorities, rebasing independent component edits, incremental masked matching and bounded staged verification. The frozen baseline files remain intact.

## Traces and expenditure

The full run recorded **zero shortlist evictions**, compared with **50,588** in the saved active run. It recorded **649 rebased edits** and **42 invalidations of changed sites**. Ranking consumed **1.06 seconds** versus **3.37 seconds** previously. Verification services consumed **7.93 seconds** versus **7.38 seconds** and evaluated **1.67 million rows** versus **1.38 million**. These aggregates cover different trajectories and solved counts. Full program assessments were 865 versus 869.

| Focused trace | First exact edit available | First full verification |
|---|---:|---:|
| Standalone `nested_arithmetic`, seed 401 | 348.62 ms | 350.19 ms |
| Standalone `and_comparisons`, seed 401 | 29.50 ms | 30.59 ms |
| Streams `source_5`, seed 1009 | 22.25 ms | 23.54 ms |
| Depth `parity3`, seed 1103, 120 ms budget | 39.58 ms | 41.39 ms |
| Integer overlap, seed 401, three components | 134.43 / 253.93 / 394.48 ms | 137.20 / 255.71 / 397.95 ms |

The earlier standalone traces produced no exact edits even when both operands were retained. The earlier `source_5` replay first proposed its exact edit at about 255 ms. The earlier depth replay left its first-ranked correct candidate waiting. The new traces in the table show each edit reaching verification within two services of discovery.

Two intermediate runs exposed remaining causes. The first integer overlap join stopped at about 1,200 pair probes while the traced combinations sat around positions 14,800–18,000. Bounded packed tiles advanced the cursor with each charged probe. A later run regressed on sequences still using the snapshot matcher. Moving sequence addition and subtraction to the live additive path restored all 36 sequence outputs. The conditional regression traced to registered gates and branches waiting behind older alias work. Processing a larger bounded mask tile while interleaving alias publication restored all conditional outputs in the final full run.

Seven overlap outputs remain unresolved in the final full run. Focused replays produced no exact edit for six of those outputs, so their remaining delay is in generation. The seventh solved on replay. CPU boundaries remain visible in the traces. For example, the curriculum conditional replay for seed 1201 found an exact edit at 516 ms with only about 4 ms left in its budget. That replay reached its deadline with the edit still unresolved, while the full run solved it.

[Saved run and traces in Git history](../../v9_py/runs/README.md#historical-artifacts)
