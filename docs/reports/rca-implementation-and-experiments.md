# RCA implementation and experiment results

## Learning core

RCA starts with the lowest-error input or Boolean constant. It stores computations in an immutable, structurally interned DAG with integer node IDs and inline primitive operands. The initial language contains NOT, conditional selection, and the ten two-input truth tables that depend on both arguments. AND, OR, and XOR name existing truth tables. The language also supports registration of three-input LUTs. Acquired definitions expand into primitive nodes during construction.

Execution evaluates reachable nodes in topological order using packed 64-bit operations. Evidence caches each discovered node's output across the observations in contiguous storage and masks the unused bits of the last block. Structural interning preserves distinct computations that happen to produce the same observed output. The learner ranks complete programs by bitwise training error, then by the number of distinct reachable primitive nodes.

- **Compose** lazily enumerates operand tuples with a saved frontier per operation. It registers new nodes, including intermediate nodes introduced by acquired definitions, regardless of their predictive value.
- **Replace** visits the root and internal nodes. It evaluates the incumbent with each selected site forced to false and true, then uses those two signatures to screen candidates in context. It rebuilds affected paths only for promising candidates and commits strictly improving programs. Rejected trial nodes are discarded. The site and candidate cursors persist across calls.
- **Abstract** compares discoveries with matching root primitives. Structural anti-unification preserves matching operations and constants, assigns parameters in first-occurrence order, and reuses a parameter for repeated ordered pairs of differing regions. It rejects duplicate definitions and direct aliases with independent arguments.

The scheduler advances the three mechanisms round-robin. Deadline or recoverable allocation pauses preserve completed work and leave interrupted investigations pending for retry. A new deadline resumes the same learner. The core supports diagnostic runs with abstraction disabled or root-only replacement.

## Experiment setup

The separate [experiment crate](../../experiments/Cargo.toml) supplies packed observations to the core. For multi-output tasks, one learner per output bit advances fairly under a shared time and memory envelope. The learning clock includes initialization and stops before external evaluation and reporting. T1 and T2 develop the transfer language, and all warm T3 variants use the same snapshot. Every phase starts with a fresh incumbent, evidence, and construction frontier.

Workers enforce the 100 MiB virtual-address ceiling with Linux `RLIMIT_AS` during learning. Resident peaks come from Linux `VmHWM`. The 25 release-mode runs all stopped at the 100 ms cooperative deadline. The largest measured overrun was 1.20 µs and the highest resident peak was 16.80 MiB. A separate 8 MiB check paused all three B02 configurations cleanly. An allocator abort during an infallible allocation remains a worker failure. All 11 correctness tests passed, along with formatting and strict Clippy checks.

## Measured results

Training and clean or held-out errors count incorrect output bits. Cost sums distinct reachable primitive nodes per output program.

| Task | Full RCA train error, initial → final | Clean or held-out error | Final cost |
|---|---:|---:|---:|
| B01 | 2 → 0 | — | 1 |
| B02 | 8 → 8 | — | 0 |
| B03 | 2 → 0 | — | 1 |
| B04 | 12 → 4 | — | 2 |
| B05 | 8 → 8 | — | 0 |
| A01 | 20 → 6 | — | 3 |
| F01 complete | 24 → 12 | — | 4 |
| F01 incomplete | 14 → 3 | 7 held out | 8 |
| N01 | 80 → 80 | 8 clean | 0 |
| N02 | 69 → 69 | 8 clean | 0 |
| G01 | 5 → 3 | — | 1 |
| L01 T1, T2, and T3 | 16 → 16 in each phase | — | 0 |

B01 learned `XOR(x1, x0)` at 0.130 ms and B03 learned `SELECT(x0, x1, x2)` at 0.903 ms. Both runs continued learning until the deadline. A01 achieved 0.50 numerical MAE and 75% exact-output accuracy. F01 complete reached 15.0 MAE and 37.5% exact accuracy. F01 incomplete reached 6.67 MAE and 75% exact accuracy on training data, and 28.0 MAE and 0% exact accuracy on four held-out inputs.

- **B04.** Two accepted non-root replacements helped full RCA reach 4 errors with `XOR(x2, SELECT(x0, x1, x2))`. This computes the target's true branch and returns false on the other branch. Root-only Replace finished at 8 errors. Disabling Abstract still reached 4 errors.
- **B02 and G01.** The best retained discoveries matched the final incumbent errors. Disabling Abstract increased construction attempts from 42,721 to 90,038 on B02 and from 42,586 to 104,465 on G01, with the same final errors. G01's `AND(x1, x0)` covers one path. The initial primitives can express both targets, and the runs show that better predictors did not appear in retained evidence within this envelope.
- **Noise.** The irreducible training errors were 32 for N01 and 20 for N02. The learned programs remained 48 and 49 errors above those floors.
- **Transfer.** Full warm T3 applied inherited definitions 45,384 times and produced 41,328 new structures through those applications. Fresh and warm T3 both stayed at 16 errors. Some acquired definitions were structurally distinct but semantically redundant, such as `SELECT(p0, p1, p1)`, which always returns `p1`.

[Detailed results and developmental traces](../../experiments/results.jsonl) contain all 25 runs, including the mechanism controls. The [terminal record](../../experiments/run.txt) includes the final programs and acquired definition bodies.
