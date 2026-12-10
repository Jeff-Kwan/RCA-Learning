# RCA correctness and plugin-boundary review

Reviewed and corrected the active `v9_py/src` implementation. Existing migration work and both frozen references were preserved. Exact and approximate objectives continue through the same RCA lifecycle. No synthetic protocols, MNIST runs, or performance benchmarks were run.

## Corrections

| Issue | Correction |
|---|---|
| Nested parameter completion searched only the outer application's arguments and raised `StopIteration`. | Resolve the slot's owning application and use its declared enumerator. Bind into the complete hypothesis to preserve repeated slots. Enumeration that does not resolve a slot uses the existing nonprogressing-completion guard instead of recursive completion. |
| Deferred operand demands rejected valid routed fitting subsets. | Validate each demand against its parent scope and the fitting partition using the shared row-identity checks. Keep the original parent requirement for subsequent completion. Verification rows remain invalid as fitting demands. |
| Addition pair matching proposed `affine` even when that operation was absent. | The plugin checks the available definition's output type and argument signature before proposing an affine hypothesis. No operation-specific dispatch was added to RCA. |
| Concatenatable output types were treated as proof of row-independent execution. | Add the explicit `Definition.row_local` contract, defaulting to false. Built-in operations declare their row-local semantics. Acquired schemas derive the property from their bodies and actual arguments. Cross-scope cache reuse and staged verification require this property; other computations use full-scope verification. |
| A commit could cause acquisition to discard the remaining candidates from valid root work. | Split batches and reattach surviving investigations before acquisition, then reattach before final verification. The existing context-validity rules continue to govern eligibility. |
| Interleaved pair investigations could index new recipes through an older, shorter operand tuple. | Recipes retain stable operand references. An older investigation cannot reduce the shared index's completed size. |
| Schema validation admitted a derived parameter whose schema occurrence was an operand slot. | Require the relation's schema slot to have the declared parameter role before retention. |

The row-locality failure was a false-commitment bug: a batch-dependent demeaning operation appeared to have zero error when executed on separate two-row chunks, although its actual full-partition MSE was 2.25. With the correction, both staged and unstaged runs keep the incumbent, whose MSE is 0.25.

## Verification

`python -B -m unittest discover -s v9_py/tests -q`: **114 tests passed**. This includes nine new tests in `test_src_review_regressions.py`, covering the seven issues, nonprogressing enumeration, acquired-schema locality, and batched continuations. Existing mixed-objective matching, lazy routing, reconstruction, budgets, abstraction, and evidence-acquisition tests remain green.

The three minimal tasks also succeeded:

| Task | Learned computation | Fitting result | Verification result | Services |
|---|---|---:|---:|---:|
| Negation | `not(input)` | 4/4 exact | 6/6 exact | 1 |
| Noisy squaring | `mul(input, input)` | MSE 0.000260 | MSE 0.000415 | 1 |
| Acquired-definition reuse | Acquired square applied to `mul(input, input)` | MSE 0 | MSE 0 | 49 |

The negation task's expired-budget check also returned the original input incumbent. `git diff --check` passed, and `git diff --exit-code -- v9_py/reference v9_py/reference2` confirmed that both frozen references were unchanged.

The active source remains 18 Python files. Counting all physical lines under `v9_py/src/**/*.py`, including comments and blanks, gives 3,556 lines; the saved preceding migration checkpoint had 3,516.

## Contract limits

Plugins remain responsible for the truth of declared mathematical properties, including row locality and pullback guarantees. Unknown row locality takes the conservative full-verification path. Existing callback budgeting remains cooperative; these corrections do not add preemptive interruption or establish historical benchmark parity.
