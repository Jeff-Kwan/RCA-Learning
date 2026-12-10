# Replace–Compose–Abstract learning on MNIST

Adaptive discrete search learned compact, executable MNIST classifiers. Replace + Compose reached 66.64% mean official test accuracy, up from 57.79% for the fixed vocabulary. Full RCA reached 65.75%. It discovered and reused a spatial macro on one of three seeds, with no measured search-speed advantage. The same discovered features supported 85.98% test accuracy in a tree, and compact trees beat full RCA on all three validation splits. The prototype provides evidence for data-driven feature composition. Its decision list and edit search remain far less competitive than standard learners on this task.

## Protocol

The smoke run used 4,000 examples from the original MNIST training set. The main suite used the full 60,000 across three stratified seeds, with 36,000 for fitting, 12,000 for scoring edits and 12,000 for validation. The official 10,000-example test split was reserved for frozen checkpoint evaluation. The class prior uses fitting labels, candidate distributions and search heuristics use fitting labels, the structural scorer uses its own partition, and the regularized validation objective selects a checkpoint. The standalone tree and MLP baselines can fit on the 48,000 pooled training and structural-scoring examples. All methods in a seed share its validation set, and all seeds share the official test examples. Across-seed variation reflects split and search initialization sensitivity. [Original MNIST mirror](https://github.com/cvdfoundation/mnist)

## Executable language and search

The typed language maps an image to scalar expressions using a pixel read, a rectangular image mean, scalar difference, absolute difference and average. Parameters are coordinates, dimensions, numeric thresholds, and empirical counts. A threshold turns a scalar into a Boolean gate. A specialist returns a smoothed categorical distribution, either constant within a gate or indexed by bins of a learned scalar. Inference checks recent gates first and evaluates a table only on the examples it will predict. The prior handles the remaining examples. This routing follows the decision-list structure. [Rivest, Learning Decision Lists](https://people.csail.mit.edu/rivest/pubs/Riv87b.pdf)

- **Fixed vocabulary.** Search a predeclared grid of 144 pixel locations and 100 square windows at four sizes. Quantile cuts, the gate direction, table contents, and the order of accepted patches are learned.
- **Replace.** Expand the atomic spatial search to arbitrary rectangular positions and dimensions within the configured bound, with both random draws and local changes to retained windows. The patch mechanism is shared with the fixed-vocabulary mode.
- **Replace + Compose.** Propose scalar arithmetic over pairs from the retained feature pool. A bounded beam keeps high-utility features, filters near-collinear pilot signatures and reserves slots for exploratory candidates. This lets some expressions survive even when no accepted patch uses them.
- **Full RCA.** Group recurring deployed composite subexpressions by typed operator structure. Anti-unification retains shared constants and parameter ties. A macro must compress its observed support before entering the proposal vocabulary. Later proposals resample combinations of bindings for those typed holes. A macro can enter a larger expression. Executable rewrites must lower the model's description cost. The macro bodies can be expressed with existing operators, and the new call changes how the learner samples that space. Learning reusable program vocabulary is also a focus of DreamCoder. [Ellis et al., DreamCoder](https://doi.org/10.1145/3453483.3454080)

A candidate scalar is evaluated over training arrays and memoized in a bounded per-split cache. Candidate filtering uses distinct expression syntax and rounded values on a fixed 128-example fitting pilot. Exact training-mask deduplication uses bit-packed masks. Rectangular means share a summed-area image during search, while inference evaluates small image regions on routed subsets. All main RCA modes use the same round budget and ceilings of 96 new expression proposals, 112 gate candidates, 40 global table candidates and 32 gate-conditioned table refits per round. Deduplication and support constraints affect the realized count.

### Learning signal

For fixed candidate predictions the empirical decrease in cross-entropy from a gate \(P\) and specialist \(G\) is

\[
\Delta_{\mathrm{CE}}(P,G)
= \frac{1}{N}\sum_i P(x_i)
  \left[-\log F(y_i\mid x_i)+\log G(y_i\mid x_i)\right].
\]

The implementation scores all retained gate/global-table pairs with blockwise \(MA/N\). Gates use fitting-set quantiles and are ranked by residual losses and fitted gate entropy on a fitting pilot. The structural score partition supplies every term of the matrix. Separately, gate-specific constants and shortlisted gate-specific table refits use class frequencies from the fitting examples inside the gate, with additive smoothing of 0.75 per class. Their structural scores use the same conditional advantage. The distinction matters because a specialist refit inside one gate has a different prediction vector from the same nominal table refit inside another gate.

The acceptance score subtracts \(3\times 10^{-5}\) times the change in description units and \(2\times10^{-5}\) times the change in mean routed work. Description units count syntax nodes, literals, thresholds, probability cells and active macro definitions and calls. Exploratory macro definitions are recorded separately. Routed work estimates access and arithmetic, including the work saved when a new gate bypasses the older list. Every eight rounds, a backward pass tests removal of up to four low-coverage patches and accepts a deletion when it improves the structural objective. The repeated structural set can be overfit through model selection, so the chosen program minimizes the same regularized objective on the separate validation set.

### Measurement

Training accuracy and loss pool the fitting and structural-scoring examples. Training time includes candidate construction, scoring, validation selection, and pruning for RCA. Conventional model times include their validation-based capacity trials. The discovered-feature tree's fit and timing include feature replay, with the upstream RCA search cost reported separately. Each worker uses one BLAS thread. Training RSS is a process high-water mark and includes imports, data, caches, and fitting. Inference times are warm medians across nine calls at batch sizes 1 and 1,024, including feature execution and probabilities. Concurrent workers share the host, so small timing differences should be interpreted with care.

Cross-family description units are approximate. RCA counts executable syntax and numeric storage, trees count four units per split and ten per probability leaf, and the MLP counts trained scalars. Serialized bytes are recorded separately with the storage format, since executable JSON and compressed estimator files have different encodings. The main suite matches proposal ceilings within RCA. The independent baselines have their own natural training budgets.

The feature tree fits on the union of retained expressions at the end of full RCA search and all expressions used by its selected checkpoint. It can therefore use a discovered feature regardless of the conditions under which RCA used it.

## Results

All figures below use the full 60,000-example training protocol and the 10,000-example official test set. Accuracy and cross-entropy are arithmetic means over seeds 17, 31, and 53. The test accuracy standard deviation describes seed variation on the shared test examples. The [per-run metrics](../../results/full/per_run.csv), [aggregate metrics](../../results/full/aggregate.csv), and [checkpoint traces](../../results/full/history.csv) contain the underlying values.

The validation-only smoke run completed all eight methods. Its four RCA variants reached 46.9% to 50.1% validation accuracy. The purpose of the smaller run was to exercise the full pipeline and check agreement between incremental search predictions and the executable checkpoint before scaling.

| Method | Training acc. / CE | Validation acc. / CE | Official test acc. ± seed SD / CE |
|---|---:|---:|---:|
| Class prior | 11.24% / 2.301 | 11.23% / 2.301 | 11.35% ± 0.00 pp / 2.301 |
| Pixel tree | 93.40% / 0.240 | 87.59% / 0.484 | 87.74% ± 0.21 pp / 0.474 |
| Discovered-feature tree | 90.47% / 0.320 | 85.86% / 0.506 | 85.98% ± 1.68 pp / 0.502 |
| Fixed vocabulary | 56.88% / 1.244 | 56.86% / 1.258 | 57.79% ± 3.84 pp / 1.235 |
| Replace | 63.68% / 1.029 | 63.41% / 1.044 | 63.91% ± 2.99 pp / 1.033 |
| Replace + Compose | 65.54% / 0.996 | 65.49% / 1.004 | 66.64% ± 2.86 pp / 0.986 |
| Full RCA | 64.79% / 0.998 | 64.83% / 1.008 | 65.75% ± 2.89 pp / 0.990 |
| MLP reference | 99.26% / 0.032 | 97.09% / 0.104 | 97.15% ± 0.10 pp / 0.095 |

Adaptive spatial selection raised test accuracy by 6.12 percentage points over the fixed grid. Composition added another 2.73 points and reduced cross-entropy from 1.033 to 0.986. Both increases in accuracy held for all three seeds. The gains also appeared on validation. Replace + Compose and full RCA shared predictions on the first two seeds. On seed 53, the full model's test accuracy fell from 67.48% to 64.80% relative to composition alone.

The learned programs remained compact in this budget. Full RCA averaged 19.7 patches and 1,993 description units. It took about twice as long to train as the 64-unit MLP reference and had higher inference latency at batch size 1,024. These comparisons reflect this CPU implementation, including end-to-end routing and probability calculations.

### Model size and resource use

Times, description units, component counts and artifact sizes are seed means. RSS is the largest measured training-process peak among the three seeds. The feature-tree size charges the saved feature pool. The feature-tree wall time is 54.46 seconds once features exist and 112.42 seconds including full RCA discovery. Runs used an AMD EPYC 7B13 host with four logical CPUs visible and no GPU.

| Method | Train s | Peak RSS MiB | Inference µs/example, batch 1 / 1,024 | Description units | Components | Saved KiB |
|---|---:|---:|---:|---:|---:|---:|
| Class prior | <0.01 | 239 | 4.6 / <0.01 | 10 | 1 | 0.3 |
| Pixel tree | 74.68 | 375 | 256.2 / 0.94 | 14,332 | 2047 | 70.4 |
| Discovered-feature tree | 54.46 | 527 | 1833.5 / 6.64 | 12,531 | 1535 | 58.7 |
| Fixed vocabulary | 27.74 | 461 | 232.2 / 2.39 | 1,782 | 38 | 34.2 |
| Replace | 57.11 | 519 | 186.9 / 2.01 | 1,557 | 40 | 29.8 |
| Replace + Compose | 52.11 | 523 | 333.6 / 4.34 | 1,993 | 39 | 35.3 |
| Full RCA | 57.96 | 524 | 256.2 / 4.04 | 1,993 | 41 | 35.2 |
| MLP reference | 29.78 | 414 | 226.7 / 3.35 | 50,890 | 74 | 741.1 |

### Search efficiency

Candidate and modification numbers are seed means. The last column divides the selected checkpoint's validation CE improvement from the prior by the full training time. An accepted modification can add a patch, remove a patch, or reduce the description by rewriting repeated code.

| RCA variant | Candidates scored | Accepted modifications | Candidates / modification | Selected patches | Validation CE gain / training s |
|---|---:|---:|---:|---:|---:|
| Fixed vocabulary | 459,906 | 23.3 | 19,835 | 18.7 | 0.038 |
| Replace | 458,908 | 35.0 | 14,854 | 19.7 | 0.022 |
| Replace + Compose | 430,960 | 30.7 | 14,329 | 19.0 | 0.026 |
| Full RCA | 438,859 | 33.3 | 13,169 | 19.7 | 0.025 |

### Compute profile

Full RCA averaged 58.0 seconds of training. Feature execution and table preparation took 28.6 seconds, gate generation and specialist fitting 17.1 seconds, expression proposals and beam retention 1.2 seconds, edit scoring 7.4 seconds, and program maintenance 2.7 seconds. The batched matrix operation alone took 1.5 seconds, about 2.5% of training time. Further speeding up the multiplication would have little effect on this workload. Feature replay, binning and the fitting passes have higher leverage.

The full search spent 67–69 of 100 rounds without accepting a program change and scored roughly 12,000–14,000 candidates per accepted change. Candidate accounting includes global gate/table pairs, gate-specific constants, gate-specific refits and deletion trials. Many alternatives share predictions or similarly partition data, so the count measures scoring work and proposal efficiency. It gives little information about how many distinct useful moves the grammar offered.

### Search budget and structural growth

On seed 17, the 240-round trajectory reproduced the first 100 rounds of both composition modes exactly, apart from timing. The 100-round full RCA model was selected at round 48. Its replacement was selected at round 192 after a long plateau, and the checkpoint stayed unchanged through round 240. The extra budget raised validation accuracy from 62.73% to 66.59% and moved cross-entropy from 1.035 to 0.999. The selected program grew from 18 to 22 patches and from 1,702 to 2,196 description units. Conditional candidate evaluations increased from 422,965 to 1,020,828. A single extended seed establishes that improvement beyond the plateau was possible. The seed distribution of the gain remains unmeasured.

| Search rounds | Conditional candidates | Picked round | Validation accuracy | Validation CE | Description units |
|---|---:|---:|---:|---:|---:|
| 10 | 45,998 | 9 | 57.43% | 1.217 | 1,099 |
| 25 | 111,922 | 24 | 58.94% | 1.128 | 1,427 |
| 50 | 220,851 | 48 | 62.73% | 1.035 | 1,702 |
| 100 | 422,965 | 48 | 62.73% | 1.035 | 1,702 |
| 150 | 634,837 | 136 | 65.93% | 1.002 | 2,316 |
| 240 | 1,020,828 | 192 | 66.59% | 0.999 | 2,196 |

With deletion disabled, the seed-17 model reached 66.39% and 0.999 CE in 100 rounds, versus 62.73% and 1.035 with deletion enabled. It also used 29 patches and 3,065 description units. The validation objective was 1.115 without deletion and 1.107 with deletion, so the default model remained preferable at the specified penalties. The extended run reached comparable predictive loss with 869 fewer description units than the no-deletion checkpoint. These trajectories show a real trade-off between immediately simplifying the program and keeping components available for later edits.

### Abstraction and reuse

Full RCA and Compose produced identical predictive checkpoints on seeds 17 and 31. No macro met the support and compression criteria on either seed or the 240-round run of seed 17. The selected seed-17 program contained five distinct regional differences with the same operator structure. Eight varying coordinate and extent arguments left that proposed definition with a net cost of ten units over inlining.

On seed 53, full RCA learned one eight-argument macro at round 15. It subtracts the means of two rectangles. Rewriting 16 calls reduced the description by 12 units, with unchanged predictions at that round. Later search used the macro as a candidate operator. It proposed 2,029 direct calls, of which 1,186 survived the feature eligibility screen and 839 were invalid bindings. Five subsequently accepted patches contained a macro call. The selected checkpoint retained 14 calls, including calls nested in averages and differences. This demonstrates a change in the proposal vocabulary as well as compression of existing expressions. The abstracted run evaluated 456,708 candidates in 40.4 seconds. Compose evaluated 433,010 candidates in 39.6 seconds. The changed vocabulary also produced a lower seed-53 validation accuracy, 64.19% versus 66.17%. These measurements give no evidence that abstraction saved search time or improved prediction at this budget. [Macro program and feature plot](../../results/full/figures/seed-53/learned_features.pdf)

### Tree with the same feature pool and a comparable description budget

A validation-only diagnostic fit trees at five leaf caps. Each budget included the tree, every expression the tree used and the definitions it called. The tree used the same discovered feature pool as the main feature-tree baseline and its fit also depended on the upstream RCA search. The reported budget is an estimate of deployment size.

| Seed | Full RCA units | Full RCA validation acc. / CE | Matched tree units | Matched tree validation acc. / CE |
|---|---:|---:|---:|---:|
| 17 | 1,702 | 62.73% / 1.035 | 1,462 | 79.21% / 0.684 |
| 31 | 2,389 | 67.58% / 0.979 | 2,160 | 82.41% / 0.574 |
| 53 | 1,889 | 64.19% / 1.011 | 1,884 | 80.77% / 0.629 |

The matched trees averaged 80.80% validation accuracy versus 64.83% for full RCA. The 15.96 percentage-point gap survived charging the expressions and macros used by the trees. This places the largest observed shortfall in the way the prototype fits and combines a decision list of single-gate specialists. The comparison changes the model family and optimizer together. [Matched-tree trials](../../results/tree_budget.json)

### A wider edit at the plateau

From each selected full program, a validation-only diagnostic compared the best constant specialist behind one scalar cut and behind the conjunction of two scalar cuts. Candidate parameter fitting and screening used fitting data. Each family scored 128 candidates on structural data and selected its winner by the same penalized objective, including estimated short-circuit work for conjunctions. The pair family screened up to 4,096 pairs on fitting data, so the match is for structural score trials. The probe leaves the main models frozen.

| Seed | Singleton validation CE gain | Conjunction validation CE gain | Conjunction accuracy gain | Conjunction validation coverage |
|---|---:|---:|---:|---:|
| 17 | −0.00236 | +0.00850 | +0.05 pp | 3.71% |
| 31 | −0.00049 | +0.01741 | +0.25 pp | 6.98% |
| 53 | −0.00093 | +0.01246 | +1.21 pp | 3.90% |

A broader single-step move helped on all three validation splits. This experiment measures one extra move from each checkpoint. Repeated conjunction search, multilayer routing, and crossing a barrier that requires two individually unprofitable edits remain open.

### Program inspection

The seed-17 full checkpoint used 18 patches. Median effective coverage was 4.0% of validation images and the largest branch covered 12.4%. Two branches covered under 1% after newer gates took precedence. The prior handled 0.18%. Thus the 2.5% per-gate fitting support constraint still permits small effective regions as the list grows.

One learned gate checks whether the mean in a narrow rectangle at rows 11–19 and column 12 exceeds 0.640 on the normalized intensity scale. Its raw validation coverage was 11.9%, and its effective coverage was 10.8%. The branch indexes an eight-row table using a nested contrast among four spatial means. This is evidence of automatically discovered spatial computations. The scalar still compresses a four-region comparison into one ordering, which constrains the decision boundaries a branch can learn.

The [program walkthrough](../../results/full/figures/program_walkthrough.txt) shows the routed examples and table structure. The [feature figure](../../results/full/figures/learned_features.pdf) shows each selected expression's response to isolated white pixels and the distribution of values on validation digits. The impulse map is an input probe, so interactions in a nonlinear expression are represented separately by the observed digit distributions.

## Next experiments

1. **Change the routing model.** Compare ordered patches with depth-two conjunction gates, shared leaves, and local two-edit lookahead, at the same number of scored proposals and a measured time budget. Use the same discovered scalar features and fitting split for all variants. Count work displaced by each patch and track held-out gain from each accepted edit.
2. **Train fewer rejected specialists.** Profile feature replay and fitting before optimizing matrix multiplication. Reuse binned cells, fitting-set class indicators and smoothed counts for unchanged expressions. Compare against a version that screens on a small fitting pilot and evaluates only the shortlist on the full structural partition.
3. **Measure the value of learning a library.** Build a candidate abstraction corpus from deployed expressions and repeatedly useful beam expressions. Give a recurring parameterized structure credit for later accepted instantiations, and charge the actual definition plus call sites. Compare independent proposal budgets with and without the learned call enabled. A held-out-task transfer experiment can test whether the library makes subsequent search cheaper.
4. **Control model capacity and search intensity jointly.** Vary the complexity and routed-work penalties using new training-side splits, and compare CE, description units, wall time and inference latency against an equal-size feature tree. Repeat the long and deletion-disabled profiles on multiple seeds before interpreting their trajectories as typical.

## Artifacts

- [Reproduction and executable prediction commands](RCA_V1_README.md)
- [Learning curves by wall time, candidates scored and program description](../../results/full/figures/learning_curves.pdf)
- [Extended budget and deletion comparison](../../results/full/figures/scaling_diagnostics.pdf)
- [Training phase profile](../../results/full/figures/training_profile.pdf)
- [Executable full RCA checkpoint with the learned macro](../../results/full/53/full/program.json)
- [Abstraction audit of selected programs](../../results/full/figures/abstraction_audit.json)
- [Validation-only conjunction probes](../../results/conjunctions)
