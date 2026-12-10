# RCA core correctness pass

The existing unified engine and module ownership are preserved. Exact and approximate objectives still use the same investigation, completion, evidence, verification and development path. Both frozen references remain unchanged.

## Corrections

| Issue | Correction |
| --- | --- |
| Acquired schemas evaluated arguments eagerly | Formal bindings now capture the caller's argument access and environment. Evaluation happens on demand, including through nested schemas and repeated formals. |
| Routed execution was scaffolded | `Invocation.subset()` translates local positions into original row identities. `argument()` selects and validates the requested scope while preserving literal parameters, deferred bindings and contextual overrides. Reordered and empty routes are supported; scope escapes, duplicates and invalid positions are rejected. |
| Incompatible requirements reached completion | Requirement-directed methods run only when the hypothesis output type matches. Other computations can enumerate admissible parameters or remain deferred, and retain their structural availability. Deferred hypotheses can later receive a compatible requirement. |
| Context and evidence could be misapplied | Generic replay validates type/scope alignment. Pullbacks request siblings lazily, preserve parameter roles and validate returned scope/type/guarantee. A further restriction after a minimizer-only guarantee is conservatively labeled surrogate. Behavior caches include the observation object as well as scope and computation; requirement caches include fitting observations, surroundings and objective identity. Reconstruction requests receive their actual target rather than cached predictive requirements. |
| Partial computations were forced onto inactive rows | When a standalone computation is undefined outside its active route, contextual completion can acquire fitting evidence by executing the full substituted program. Failed standalone evidence acquisitions are remembered for that scope and observation identity; they are not reused as behavior or retried indefinitely. Candidates undefined on verification observations do not commit. |
| Abstraction ignored definition storage | Validity still requires reconstruction of every witness. Utility sums savings over distinct witnesses, then subtracts the definition charge once. Cost models can implement `definition_description()` to report only the charge not already included in `description()`; legacy models default to the schema's description cost. |
| Ordinary reconstruction replacements ignored the target | Both fitted candidates and ordinary replacements receive a local discrepancy-and-cost assessment against the selected region. RCA policy forwards locally acceptable candidates to the unchanged whole-program verification path. A reconstruction requirement must declare its local `rank()`; loss-only requirements remain usable by other methods. Regions without behavior on the selected scope need an applicable routed discrepancy before reconstruction. |
| Nonproductive work could evade allowances | Empty results, invalid bindings, unproductive abstraction pairs and nonprogressing completion attempts consume service. Capability batches are flattened across services; additional raw evidence acquisition is bounded by the service allowance. Pending completions interleave with fresh typed construction, so an infinite parameter domain cannot monopolize construction. Time checks guard method entry, iterator advancement and acquisition. |
| Committing an improvement discarded remaining parameter bindings | Root construction now retains its live stream across program revisions and language development, since its task requirement and referenced definition semantics remain fixed. Completed root candidates are attached to the current revision before verification. Contextual completion and reconstruction still invalidate when their program context changes. |

The local discrepancy rank is mathematical plugin behavior. The decision to request verification remains an RCA policy. Commitment continues to require a strictly better objective rank for the complete program on verification observations.

Definition-storage accounting intentionally changes admission decisions. The reuse example now admits one definition instead of two while selecting the same computation. The repeated-parameter admission test now supplies enough distinct witnesses to recover the definition's actual storage cost. The reconstruction rejection test uses an economical local candidate, then confirms that its worse whole-program verification result prevents commitment.

## Verification

Eighteen focused regressions were added in `v9_py/tests/test_src_correctness.py`. Coverage includes nested lazy execution with operations undefined off-route, reordered rows, empty routes, parameter bindings, contextual overrides, incompatible and deferred intermediate hypotheses, observation replacement, pullback guarantees, acquired-schema reconstruction, definition charges already included by a cost model, duplicate witnesses, infinite/empty/nonprogressing capability streams, large batches, acquisition limits and parameter enumeration across commits.

The full current suite passed **55 tests** in 1.449 seconds, including the integer and sequence plugin tests present in the workspace. Commands:

```sh
python -B -m unittest discover -s v9_py/tests -q
python -B -m v9_py.task.negation
python -B -m v9_py.task.squaring
python -B -m v9_py.task.reuse
git diff --check
git diff --exit-code -- v9_py/reference v9_py/reference2
```

| Task | Learned computation | Fitting | Verification |
| --- | --- | --- | --- |
| Negation | `not(input)` | 4/4 exact | 6/6 exact |
| Noisy square | `mul(input, input)` | MSE 0.0002604370 | MSE 0.0004146936 |
| Acquired-square reuse | `square(mul(input, input))` | MSE 0 | MSE 0 |

Negation and noisy squaring each use one service. The reuse task uses 84 services and selects a four-unit executable with one admitted definition. The zero-CPU-budget task still returns its initial input without a service or commitment. Whitespace checks pass; neither frozen reference has a diff.

The reported sequence-read failure was reproduced before the continuation correction. With only the 16-element sequence read operation, an initial constant of 1000 and column 1 as target, the learner now commits `read(input, 0)` and then `read(input, 1)`. Both eight-row fitting and verification partitions are exact. The parameter enumerator is opened once, confirming that its remaining bindings survive the first commitment without restarting completed work. This is a focused learning result, not a claim that all 477 synthetic outputs have been learned by the rebuilt engine.

This pass does not add task-specific search, benchmarks or new mathematical solvers. Time enforcement is cooperative at callback/native-operation boundaries; the engine cannot preempt a plugin that never yields or returns. Observation buffers and semantic declarations remain immutable for the duration of a run. Fair enumeration of arbitrary dependent infinite parameter axes and progressive statistical acquisition remain outside the implemented scope.
