# RCA v3 semantic credit assignment

Indexed inverse search solved all six replays of the two compositional tasks that v2 failed. Bidirectional search also solved all three newly generated parity-of-three cases within a half-second CPU budget. Parity of four remained unsolved with a size bound that admitted its reference program. On a separate noisy classification task, projected semantic queries improved an existing entropy-trained probability graph while preserving its statistical leaves. The results support operator-specific credit assignment at bounded edit sites. General loss propagation and open-ended structural discovery remain open.

## Research foundations

Pawlak, Wieloch, and Krawiec propagate desired outputs through an existing program with fixed siblings. We use this idea for immutable, typed path replacement. FlashMeta formalizes operator-specific witness functions, including constraints that are sets or partial assignments, which motivates the backward interface. Duet combines bottom-up enumeration of small terms with top-down requirements. RCA v3 uses that same broad design pattern with a much smaller benchmark grammar and an editable program as an additional search context. These are inherited synthesis techniques. The integration studied here is a common regional edit protocol connecting reduced semantic requirements, conditional statistical loss, and independent acceptance of executable edits. [Semantic Backpropagation](https://doi.org/10.1109/TEVC.2014.2321259) · [FlashMeta](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/oopsla15-pbe.pdf) · [Duet](https://doi.org/10.1145/3434335)

Neo and Popper learn constraints from failures in their respective search spaces. Here, failure memoization only records misses for a fixed bank, typed problem, subtree budget and search family. DreamCoder and Stitch motivate separating an executable abstraction from the cost and utility of acquiring it. We reuse RCA v2's non-neural relation induction and test its incremental value on top of an already indexed learner. No outside synthesizer participated in training. The established baseline in the main comparison is size-ordered enumeration with observational deduplication. This experiment does not compare full upstream implementations of Duet, FlashMeta, Neo, Popper, DreamCoder, or Stitch. [Neo](https://arxiv.org/abs/1711.08029) · [Popper](https://doi.org/10.1007/s10994-020-05934-z) · [DreamCoder](https://arxiv.org/abs/2006.08381) · [Stitch](https://arxiv.org/abs/2211.16605)

## Experiment A — What the v2 beam missed

The audit replays the original v2 function with its original examples, seeds, and 2,400-proposal cap. Instrumentation records root proposals, executable visits, fit aliases, and admission to the beam and Boolean reservoir. Each traced run reproduces the candidate counts and executable winner of its uninstrumented counterpart. Known solution programs are used offline to compare observed terms on all available examples. Agreement on those examples is evidence of observational equivalence.

- **Nested arithmetic.** The needed window sum was available initially. A term matching the required minimum of two reads was never evaluated in any of the three runs. The v2 sampler used target-correlated atomic operands and a shared target-loss beam. These choices repeatedly offered window sums and variants without generating the missing complementary minimum.
- **XOR of comparisons.** The first necessary comparison was absent in all three traces. The other appeared once, at proposal 1,879 on seed 19. It was evaluated but entered neither the top beam nor the Boolean reservoir. It was not rejected by semantic deduplication. No root candidate matched the reference behavior on the offline audit examples. Across the three XOR runs, 404 fit-alias drops disagreed later, so aliasing is a real generalization risk. The traced missing comparisons explain the observed failures more directly.
- **Scope of diagnosis.** These failures arose before the correct full structure was evaluated. The evidence supports missing intermediate generation and retention. It does not identify poor parameter fitting of an already correct structure. The size-ordered baseline solved the sequence control in the broad replay. It reached neither missing composition within the matched CPU ceiling.

[V2 event traces and reproduction outcomes](../../results/v3/v2_audit.json)

## Optimization contract

An expression's type and the vector of its outputs on fitting examples key the semantic index. Boolean signatures are packed. Integer and sequence signatures use fixed-width 32-bit values. Exact lookup hashes a compact key. Partial Boolean queries use masks over packed signatures. Integer partial, interval, and two-value queries scan a cached typed array. Larger banks therefore have very different costs for exact and nonunique requests. Semantic deduplication keeps the earliest smallest representative by default. A two-representative ablation retains another syntax for the same output.

The bottom-up builder enumerates expressions by unfolded description size. Standard synthesis runs use a bank through size five. Larger roots are composed in the search phase. The full size-ordered baseline continues growing through the same program cap. The sampled and exhaustive pair arms use the same bank as the inverse policies. The local backpropagation arm starts from the current structurally scored incumbent and attempts exact substitution at existing typed paths. Bidirectional search first tries this repair and the same direct inverse joins. It then keeps one outer operand fixed and constructs the other from the derived requirement. This bounded extra level includes a packed-integer XOR join. It cannot generally synthesize both missing subtrees of a root.

For example, an addition with target $T$ and known operand $A$ requests $T-A$ at the other input. XOR requests $T\oplus A$. For AND, a known false input makes a desired true output impossible and otherwise leaves the unknown input unconstrained at that coordinate. For minimum with known $A=T$, the other operand must be at least $T$. Absolute difference permits $A-T$ or $A+T$. A conditional with a known gate passes separate masked targets to its two branches. Sequence shift inverses mark the discarded positions unconstrained and check values introduced by zero padding.

Each request is conditional on fixed sibling semantics. Exact retrieved expressions are executed and evaluated on structural-scoring examples before they can become the incumbent. Validation selects among checkpoints using output error and a description penalty of 0.0001 per unfolded unit. A separate runner evaluates the selected program on final examples. The two-level failure cache stores bounded misses for the current index and edit family. It is not a learned constraint over related tasks or programs.

## Experiments B and C — Exact search and scaling

Retrospective tasks reuse the original v2 seeds and examples. Fresh tasks use seeds 71, 109, and 137 with newly drawn operand positions. By default they have 96 fitting, 96 structural-scoring, 128 validation, and 512 final inputs. The final input range is −48 to 48, compared with −12 to 12 for the preceding splits. Exact means every final example and, for sequences, every output entry matched.

| Search policy | Original failure tasks, ≤0.50 CPU s | Five fresh families, ≤0.50 CPU s | Four fresh families, ≤1.25 wall s |
|---|---:|---:|---:|
| Deterministic size enumeration | 0 / 6 | 0 / 15 | 0 / 12 |
| Exhaustive forward pairs | 0 / 6 | 0 / 15 | 0 / 12 |
| Local backpropagation only | 0 / 6 | 0 / 15 | — |
| Indexed inverse | 6 / 6 | 9 / 15 | 8 / 12 |
| Bidirectional | 6 / 6 | 12 / 15 | 12 / 12 |

The CPU cohorts include parity of four, which is outside the initial 20-unit description cap. The 1.25-second wall cohort excludes it. The table reports solutions first recorded within each ceiling. All four arms were still unsolved at a tighter 0.35-second wall ceiling on this host. The broad dual-cap profile, covering eight fresh families, returned 0/24 for size enumeration and local backpropagation, 1/24 for sampled pairs, 3/24 for exhaustive pairs, 18/24 for inverse lookup, and 21/24 for bidirectional search. Inverse and bidirectional successes took median CPU times of 126 and 131 ms on the fresh runs they solved. These medians condition on success. The cumulative curves retain budget-limited runs in the denominator. [Budget curves](../../results/v3/budget_curves.pdf) · [Per-run metrics](../../results/v3/per_run.csv)

The original XOR recovered a pair after 155 inverse queries on seed 37. Bank construction enumerated 2,356 candidate expressions before that search and one inverse join produced the final full program. For parity of three, seed 109 needed approximately 89,000 packed XOR probes and proposed one successful coordinated expression. The strong pair result therefore does not imply the same scaling for deeper structures. At 24 description units, which admits the 23-unit parity-of-four reference, all tested arms still solved 0/3 under the half-second CPU ceiling. The held-out results show how the fixed small bank limits edits when both children must be synthesized. Restoring the original 16-operation vocabulary for three fresh families retained 6/9 inverse and 9/9 bidirectional solves.

### Isolating the join

The microbenchmark holds the generated bank and target fixed across exact hash retrieval, vectorized exhaustive search, and sampling. It varies bank size from 64 to 2,048 where available, and fitting signature length from 16 to 384. The following medians include index or matrix setup and the join on 96 observations. A separate column also includes the shared expression-bank generation cost.

| 2,048 expressions | Vectorized exhaustive | Indexed | Exhaustive including bank | Indexed including bank | Incremental hash payload |
|---|---:|---:|---:|---:|---:|
| Boolean XOR | 18.87 ms | 1.64 ms | 303 ms | 286 ms | 223 KiB |
| Integer addition | 89.19 ms | 2.57 ms | 392 ms | 288 ms | 980 KiB |

At this size, the median XOR scan checked 471,040 pairs against 230 hash probes, and addition checked 1,316,864 pairs against 643 probes. Uniform sampling plateaued at its 20,000-pair cap in the median largest case. Shared bank generation took about 284 ms in this configuration, so the end-to-end improvement is much smaller than the reused-bank join speedup. The bank is generated to size six once in this microbenchmark and then subset for the reported sizes. In the ordinary learner, bank construction and partial-query overhead are charged directly to each run.

At 1,024 expressions, increasing observations from 16 to 384 grew the estimated integer hash payload from 174 to 1,681 kB. The Boolean payload grew from 103 to 151 kB. At 16 observations, 12 of 53 matching joins disagreed on at least one broader-domain observation. The 96- and 384-observation runs in this sample had no later disagreement among matching joins. Keeping two representatives instead of one at 12 observations left exact successes at 4/9 and raised average CPU from 132 to 158 ms. A larger alias set alone did not improve selection in that study.

Isolated seed-71 XOR workers peaked at approximately 39 MiB for inverse and bidirectional, 40 MiB for exhaustive forward pairs, and 49 MiB for size enumeration. Estimated semantic index and array payload was 2.8 MiB for the inverse runs and 10.0 MiB for size enumeration at its deeper cutoff. Process RSS includes interpreter and package memory. The wider suite also logs high-water marks for the shared process, which cannot be attributed solely to the active run. Failure memoization produced zero hits in the nine compared nested and parity cases, with 6/9 solved both ways. A larger reusable bank or recurrent edit context might change that result. [Join scaling curves](../../results/v3/join_scaling.pdf) · [Join measurements](../../results/v3/scaling.json)

## Experiments D and E — Local edits under exact and noisy feedback

The controlled joint-edit probe starts with an XOR whose two children are the same irrelevant comparison. Each of six allowed single-child replacements had structural objective 0.5011, equal to the incumbent. Coordinated replacement using an inverse join lowered it to 0.0011 and was exact on the broader-domain data on all three seeds. In a separate fixture an editable depth-two path had two fixed siblings. Applying both XOR witnesses recovered the missing comparison and repaired all three programs. These probes isolate credit assignment in a supplied structure. Blind local backpropagation seldom has an incumbent sufficiently close to repair, as the end-to-end local arm shows. [Joint edit and resolved messages](../../results/v3/edits/coordinated.json)

For statistical integration, a native v2 entropy learner fits a one-branch graph to a noisy observable proxy. Its children are fixed categorical predictors. At the gate there are exactly two counterfactual losses per example, computed from the two posteriors. This provides a preferred Boolean output and the magnitude of its downstream log-loss advantage. The approximate policy builds projected indexes over eight fitting subsets of 12 rows and ranks the retrieved pairs by the full fitting loss table. The random policy samples from the same comparison vocabulary with the same ceiling of 256 pair evaluations. Every shortlisted edit is scored by exact cross-entropy on structural examples and verified against the executing graph. Validation can choose to retain the original gate.

| Label flip rate | Initial graph test CE | Exact inverse CE | Random pairs CE | Projected inverse CE |
|---|---:|---:|---:|---:|
| 0% | 0.552 | 0.281 | 0.552 | 0.281 |
| 10% | 0.602 | 0.602 | 0.602 | 0.428 |
| 20% | 0.639 | 0.639 | 0.639 | 0.580 |

At 10% noise, projected search accepted a new gate on 3/3 seeds. At 20% it accepted 2/3. Mean projected CPU time at 10% was about 15 ms versus 11 ms for random sampling. The exact method stopped after roughly 4 ms without a valid replacement. This experiment shows an exact local loss table for one binary gate and useful approximate retrieval when an observed signature is inconsistent. It holds leaf probabilities fixed, so the measured CE also reflects their initial calibration. No MNIST graph was retrained in v3. Learning arbitrary discrete state preferences through branching and coupled unknown operands remains untested. [Graph edit results](../../results/v3/edits/graph_bridge.json) · [Executable probability graph](../../results/v3/examples/learned_noisy_graph.json)

## Experiment F — Search priors and acquisition cost

Seven donor problems per seed generated solved terms from input/output examples. RCA v2's relational inducer found an offset-two contrast on all three seeds. Its 14 valid instantiations were offered as ordinary expressions before building the search bank. If none sufficed, the same unrestricted indexed search ran. This isolates the proposal relationship from an executable call optimization.

All 21 related clients solved in both arms. The prior cut mean client CPU from 48.7 to 1.16 ms and supplied a verified candidate before bank construction. The changed-gap clients also solved 9/9 in both arms through fallback, with client CPU near 50 ms. Donor and induction CPU averaged 0.330 s. After seven related clients the measured cumulative means were 0.337 s with acquisition and 0.341 s without it. Two seeds had crossed break-even, while one was still slightly behind. The margin is small and should be treated as near break-even for this workload. Latency gains with a preexisting library were larger. [Amortization and noise curves](../../results/v3/noise_and_amortization.pdf) · [Donor and client records](../../results/v3/prior.json)

## Revised hypotheses

1. **Use semantic joins when the component vocabulary already contains at least one good side of an edit.** Measure bank construction separately and amortize it where several tasks or edits genuinely share a dataset and library. Search on both unknown children is the next scaling problem.
2. **Spend early search on complementary intermediates.** The v2 failure traces and the success of exact parity joins support retention policies based on type, diversity and compatibility with other expressions. Test pair-bank construction for four-way parity with CPU and memory budgets that charge the larger bank.
3. **Treat backward messages as context-dependent evidence.** Exact arithmetic and Boolean propagation work in their supported local cases. Masked and interval requests can be costlier, and exact fitting signatures over weak samples can mislead generalization. Use independent evaluation, explicit uncertainty, and narrow scope for cached failures.
4. **Test the shared edit interface beyond a binary gate.** The useful common contract is an executable site, local counterfactual losses or output constraints, a component-specific proposal, and independent acceptance. The synthetic probability bridge is an initial test. Refit both children, compare against stronger native statistical optimizers, and test nonbinary or coupled sites before claiming a general protocol.

[Reproduction commands](RCA_V3_README.md) · [Recovered original XOR](../../results/v3/examples/learned_xor.json) · [Recovered arithmetic](../../results/v3/examples/learned_arithmetic.json) · [Learned three-way parity](../../results/v3/examples/learned_three_way_parity.json) · [Learned conditional](../../results/v3/examples/learned_conditional.json)
