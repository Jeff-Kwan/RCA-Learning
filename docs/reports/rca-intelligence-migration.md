# RCA intelligence migration

This increment extends the unified `v9_py/src` learner from commit `ba51f12`. Both frozen references remain untouched. Mathematical capabilities remain in primitive/objective plugins; the engine has no primitive-name, objective-name, payload-layout, or exactness dispatch. The work is a functioning incremental slice of the migration plan, not historical learning-performance parity.

## Baseline and measurement

Before editing, all 63 fast tests passed. Negation learned `not(input)` in one service, with 4/4 fitting and 6/6 verification rows correct. Noisy squaring learned `mul(input, input)` in one service: fitting MSE fell from 5.941257 to 0.000260; verification MSE fell from 6.785110 to 0.000415. The reuse task learned an acquired square applied to `mul(input,input)`, yielding the fourth power with zero fitting/verification MSE in 84 services.

Source size counts every physical line, including blanks and comments, in every `*.py` recursively under `v9_py/src`. It excludes tasks, tests, references, runs, and the historical top-level learner. Counts are **2,473 → 2,989 lines (+516), 16 → 17 files**. The only added production module is `objectives/comparison.py`, which owns the exercised nonnegative-loss comparison mathematics. Per-file counts are recorded in `v9_py/runs/intelligence-migration/source-lines.json`.

## Incremental changes and checks

| Stage | Core responsibility | Plugin responsibility and exercised result |
| --- | --- | --- |
| Dependencies | A pending-completion table deduplicates hypotheses, tracks attempted bindings, and reopens on compatible operand growth. Valid context-independent work survives commitments. Reconstruction dependencies also include their target region. | Boolean XOR can request a missing partner; additive inversion can request a missing numerical operand. Later discoveries complete both through shared verification. Repeated slots share their binding. |
| Mathematical methods | Existing completion accepts both partial and completed results. No solver-specific loop was added. | Boolean matching uses aligned local losses, preserves distinct expressions with equal signatures, and ranks complementary partial matches. Numerical linear fitting supports fixed, free, repeated and jointly fitted coefficients. The original centered scalar solve remains the fast path. |
| Acquisition | A declared `observation_rows` policy stages fitting prefixes and comparative verification. Ordered row identities and cached behavior are reused. Each verification block yields service; expiry returns the verified incumbent. | Squared-error and exact objectives supply nonnegative-loss lower bounds. Unknown objectives retain full verification. Partial checks can reject but cannot certify satisfaction. |
| Allocation | Waiting and normalized verified benefit per completed work event guide allocation, with alternating exploration service. CPU expenditure is separately measured; each service is credited once. Contribution records link one verified gain to the source expressions. | Objective gain remains optional; without positive scalar gain allocation becomes fair service. There are no task-specific allocation constants. |
| Schemas | Instantiation, recovery of repeated bindings, and existing completion expose constituent primitive methods. A resolved instance must reconstruct its expanded result. Contextual replay remains authoritative. | Primitive additive pullbacks also work through acquired schemas. Repeated formal occurrences without a joint pullback fall back to replay, avoiding an invalid independent inverse. |
| Reconstruction | Existing discrepancy, region, completion, reinsertion, and whole-program verification are reused. No separate reconstruction learner was introduced. | Existing numerical affine reconstruction and Boolean replacement both work, including an acquired Boolean region. A local fit can still lose whole-program verification. |
| Abstraction and knowledge | Structural generalization includes grouped witnesses as well as pairs. Every witness must reconstruct before admission. Definition cost is charged once; usage and contribution references are recorded separately from validity. Deprioritized definitions remain resolvable. | An affine coefficient-offset rule provides a derived parameter binding. Its declared sources, role, type, and dependency order are checked; its arithmetic stays in the real plugin. Invalid or uneconomical witnesses prevent admission. |

The compatible historical ideas are incremental Cartesian extension, requirement-based matching, scalar/joint least squares, ordered acquisition, productivity plus waiting, reconstruction by ordinary fitting, structural witness generalization, and persistent definition resolvability. The implementation does not import Reference2 solver orchestration, task-specific scheduling constants, or a second expression system.

Tests were run after each increment: 63 baseline, then 65, 67, 69, 70, 72, 73, 75, and 78 in the final interaction suite (all passing). Additional edge-case checks caught and fixed two new bugs before final measurement: nonconsecutive formal indices could swap scalar-affine coefficients, and a pending stream could retain the context preceding its own commitment. The interrupted measurement directories are preserved and are excluded from the final comparison. A subsequent run was also excluded after detecting that the interruption mechanism had left the two older process trees alive; all three process trees were stopped before restarting the final serial trials.

## Minimal tasks after migration

| Task | Selected computation | Fitting outcome | Verification outcome | Services |
| --- | --- | --- | --- | ---: |
| Negation | `not(input)` | 4/4 exact | 6/6 exact | 1 |
| Noisy square | `mul(input,input)` | MSE 0.000260 | MSE 0.000415 | 1 |
| Fourth-power reuse | acquired square of `mul(input,input)` | MSE 0 | MSE 0 | 51 |

Zero-CPU-budget execution still returns the declared input incumbent. These small experiments validate the common lifecycle; they are not evidence that the full synthetic benchmark is solved.

## Verification scope

The user clarified that this task is incremental migration only. Synthetic protocol execution was stopped immediately, including its child process, and MNIST was not run. No full candidate trial completed. Partial protocol artifacts are marked cancelled or excluded and provide no performance comparison or acceptance claim. No further protocol measurements are planned for this task.

Verification consists of **78 passing fast tests** and the three minimal learning examples above. Source hashes and per-file line counts remain available in `v9_py/runs/intelligence-migration`; the test log is `tests.log`.

## Limits

- This is not a completed general planner for coupled missing operands. Direct joint parameter solves work; pending computational ingredients currently bind one shared slot at a time. Nonlinear fitting remains unsupported and falls back to ordinary/deferred construction.
- Comparison bounds are deterministic and objective-specific. There is no confidence-bound or stochastic comparison policy. Statistics retain aligned losses rather than introducing a streaming sufficient-statistic backend. Types without row concatenation and objectives without a comparison contract use full evaluation.
- Specialized matching indexes are request-local. There is no cross-context index reuse or observational-semantic pruning.
- Allocation uses cumulative verified benefit per work event, not a fitted utility model or a moving-window estimator. Source contributions are recorded as references to one gain; they are not independently credited with the full gain. Knowledge stays available unless an explicit retention policy deprioritizes it.
- Acquired relationships currently cover affine coefficient offsets with a trailing derived parameter. The engine checks the generic binding contract; the plugin chooses the relationship. Unsupported layouts retain structural generalization. Diagnostic synthetic records include relation identities; no new portable relation loader is claimed.
- Capability callbacks must cooperate with CPU limits; Python cannot interrupt arbitrary non-yielding native work safely. Live iterators are bounded by service and process-CPU allowances, with no cross-run resumption.
- The rebuilt plugins do not yet supply MNIST image features, categorical objectives, or the established checkpoint selection protocol. `tasks/mnist.py` still targets the historical learner. It is deliberately not run as a substitute for `src.RCA` and no candidate MNIST accuracy is claimed.
