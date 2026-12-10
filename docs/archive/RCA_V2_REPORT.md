# RCA v2 experiment

Local branching and residual-guided proposals improved discrete routing on MNIST. At the same deployment description budget, guided RCA reached 69.30% mean validation accuracy and a conventional fit-only tree reached 70.26%. A native fit-only entropy policy was the strongest learned routing policy in the main benchmark. Local state updates preserved the selected program and reduced routing CPU time by 41.5% on the execution ablation seed. In a separate, genuinely held-out sequence study, a discovered coordinate relationship increased scalar task solves from 5/21 to 16/21. Its savings covered only a fraction of donor-program synthesis cost.

## Experimental controls

The MNIST experiment holds scalar computations fixed while the router learns its structure. Each seed replays the RCA v1 discovery trajectory and takes only its final 56-expression beam. The beam is taken from the end of search, independently of the validation-selected v1 checkpoint. This produced 56 shared columns per seed, a subset of the larger pools used in the archived v1 feature-tree experiments. Each v2 method for a seed uses the same columns and the same quantile cuts. The cuts are fit on 36,000 original training images. The router uses 12,000 separate examples for structural scoring and 12,000 for validation. Feature discovery already used the fitting and structural sets. Structural scoring is a downstream selection partition, while validation stays separate from feature and edit proposals.

The MNIST seeds are 17, 31, and 53. The v1 results are historical context. Changes in bank size, routing rules, and training protocol prevent treating the v1–v2 difference as an isolated architecture effect. The official MNIST test split already informed prior RCA research, so v2 test results on it are retrospective benchmark measurements. The v2 runner freezes the training records, checkpoints, source, and feature-bank fingerprints before opening test labels. The generated-task study uses fresh, disjoint example sets and reserves target tasks from library induction.

## What the router learns

The graph uses immutable typed nodes. A cut reads an integer scalar and returns a Boolean. A conjunction short-circuits its second cut. A conditional chooses a categorical distribution or a binned lookup. Paths address local edits, and the JSON format can represent multiple edges to a shared node. Existing image expressions supply arithmetic and reusable scalar computations. The MNIST router inherits any macros used by its fixed feature bank. The routing experiments learn conditional branches and smoothed constant distributions. Lookup execution is available in the representation.

The core protocol takes an edit site, the examples reaching it, an incumbent prediction and its losses. Each local optimizer proposes a gate and fitted distributions. The structural scorer calculates the change in cross-entropy on the affected examples and normalizes by the size of the full structural partition. The acceptance objective charges graph description length and estimated routed work, with the same weights as v1. The validation objective selects the stored checkpoint. With \(N\) structural examples and rows \(L\) affected by an edit, the exact local score is

\[
\Delta J = \frac{1}{N} \sum_{i\in L}
\bigl[\ell_{\mathrm{old},i} - \ell_{\mathrm{new},i}
 - \mu (w_{\mathrm{new},i}-w_{\mathrm{old},i})\bigr] - \lambda\Delta C.
\]

The penalties are \(\lambda=3	imes10^{-5}\) and \(\mu=2	imes10^{-5}\). Feature recipes and quantizer cuts are fixed upstream during routing and are charged separately in deployment descriptions.

A local split combines composition and replacement in one proposal. It adds a Boolean decision and fits both children from class counts. A branch whose children initially duplicate the incumbent would leave predictions unchanged while increasing description cost. A joint edit can earn a predictive gain at the same time it adds the branch. The ordered-list control wraps the old root with one fitted positive branch and leaves the old prediction as fallback. Uniform local search chooses an eligible region and cut uniformly from the same fit catalog. Residual-guided search prioritizes regions by fitting loss and cuts by fitting loss reduction. The conjunction variant reserves up to one quarter of the shortlist for pairs screened on fitting examples. Both the paired and single-cut moves are scored against the same structural objective.

The native entropy control uses the same IR and histogram machinery. It grows the leaf with the highest fitting-set information gain, fits smoothed categorical leaves, and uses validation only to select a checkpoint. This recovers best-first entropy-tree growth as a restricted optimization protocol. The separate scikit-learn baselines fit the same bin columns and select a capacity on validation. One uses fitting labels and the other also uses the structural labels to fit. The conventional fitter can reach 512 leaves and its minimum leaf support differs from the native entropy control. The description-matched tree diagnostic applies one external tree's fitted topology to the shared graph encoding for a more direct size comparison.

## CPU work

Integer bin/class addresses support local histograms. Candidate posteriors are fitted by counting, and one feature–class prefix histogram scores every atomic threshold in a region. Conjunctions use explicit row masks and a bounded pair screen. Histograms and fit catalogs are cached at unchanged sites. After an accepted edit, incremental execution updates loss, predicted class and work only on rows reaching the edited site in each partition. The full-replay control recomputes probabilities and routed work over all three partitions after each accepted change. The no-cache control rebuilds per-site histograms and fit catalogs but retains the shared bin arrays. The cost-aware heuristic weights residual mass by the square root of estimated scan size and penalizes repeated attempts. This is a fixed heuristic. Learning an edit-category policy remains open.

The fixed-candidate profile uses up to 160 rounds and 5,120 structural candidate scores. Fit screens are logged separately, and the entropy control uses fit screens without consuming structural scores. In the separate wall comparison, timings start at routing initialization with the bank already prepared. The strict comparisons use the latest permitted checkpoint within five seconds, since an in-progress round can finish after the cap. The repeated five-second runs use one worker. The main suite uses two workers, with one numerical thread per process.

End-to-end inference includes replay of every scalar used by the program on the input batch. It computes those scalar columns before routing, so modeled work saved by short-circuiting cannot be interpreted as measured savings in image feature execution. The graph itself short-circuits on integer columns and routes each row to one specialist. CPU and wall time for discovery, binning, and routing are kept separate. Process high-water RSS includes imports and arrays held by the worker.

Histogram-based split scoring has precedent in CPU-oriented tree systems. RCA v2 uses the class count statistic for conditional program edits and native entropy controls. [Ke et al., LightGBM](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)

## MNIST results

The smoke run completed all seven methods on 4,000 training-side examples. The main table reports mean metrics for three full-size seeds. Fit and validation columns use the same named partitions for every method, including the pooled tree. Test accuracy spreads are sample standard deviations on the common 10,000-example retrospective split. Cross-entropy uses natural logarithms. [Main curves](../../results/v2/main/learning_curves.pdf) · [Per-run metrics](../../results/v2/main/per_run.csv) · [Checkpoint traces](../../results/v2/main/history.csv)

| Method | Fit accuracy / CE | Validation accuracy / CE | Retrospective test accuracy ± seed SD / CE |
|---|---:|---:|---:|
| Ordered list | 42.94% / 1.517 | 42.67% / 1.524 | 43.07% ± 4.45 pp / 1.503 |
| Local, uniform | 63.06% / 1.082 | 62.99% / 1.096 | 63.29% ± 5.96 pp / 1.103 |
| Local, residual | 69.10% / 0.917 | 69.30% / 0.935 | 69.42% ± 5.36 pp / 0.932 |
| Local, conjunctions | 70.08% / 0.898 | 69.88% / 0.921 | 70.27% ± 5.71 pp / 0.912 |
| Native entropy tree | 71.86% / 0.837 | 71.06% / 0.885 | 71.46% ± 6.37 pp / 0.870 |
| scikit-learn tree, fit | 77.92% / 0.660 | 74.64% / 0.811 | 74.77% ± 5.95 pp / 0.801 |
| scikit-learn tree, pooled | 77.58% / 0.668 | 75.02% / 0.780 | 74.72% ± 5.65 pp / 0.787 |

### Time, memory and deployed size

Mean routing times exclude upstream feature preparation. The shared bank took 48.86 seconds wall and 30.57 seconds CPU on average to discover, plus 1.15 seconds wall and 0.74 seconds CPU for quantization and replay. These stages were measured in separate processes. Peak RSS is the largest observed training-process peak across the three seeds. Raw-image inference medians are measured in each worker and then averaged across seeds. Portable RCA artifacts contain JSON graph and feature recipes. The conventional joblib artifact sizes exclude the shared bank. The conventional tree units in this table charge branches and leaf values under its baseline encoding. The same-budget diagnostic below charges both families in the native encoding.

| Method | Routing wall / CPU s | Peak RSS MiB | Inference µs/example, batch 1 / 64 / 1,024 | Graph + features units | Saved KiB |
|---|---:|---:|---:|---:|---:|
| Ordered list | 4.19 / 2.66 | 167 | 461.9 / 15.63 / 5.35 | 619 | 20.8 |
| Local, uniform | 7.15 / 4.76 | 180 | 1975.3 / 55.40 / 9.42 | 3,652 | 117.8 |
| Local, residual | 8.25 / 4.90 | 172 | 1536.7 / 72.00 / 14.69 | 3,277 | 103.9 |
| Local, conjunctions | 10.72 / 5.75 | 171 | 1972.1 / 52.55 / 9.72 | 3,335 | 104.6 |
| Native entropy tree | 5.30 / 2.92 | 191 | 3628.5 / 62.18 / 16.09 | 3,851 | 121.5 |
| scikit-learn tree, fit | 5.76 / 3.09 | 159 | 4812.2 / 62.90 / 13.87 | 8,926 | 46.9 |
| scikit-learn tree, pooled | 6.88 / 4.03 | 164 | 3419.5 / 44.14 / 9.16 | 8,965 | 50.1 |

### Scored work and structural growth

Counts and graph sizes are seed means. Native entropy reports fit-side screens and accepted splits, because it uses no structural scores. Branch counts refer to the selected checkpoint. Search scripts and CSVs also record score and validation objectives, phase times, and objective gain per CPU second.

| Method | Fit cut screens | Fit pair screens | Structural scores | Accepted | Chosen branches | Structural scores / accepted |
|---|---:|---:|---:|---:|---:|---:|
| Ordered list | 92,685 | 0 | 1,957 | 15.0 | 15.0 | 131.6 |
| Local, uniform | 50,145 | 0 | 4,969 | 126.7 | 126.3 | 39.4 |
| Local, residual | 54,182 | 0 | 4,971 | 126.3 | 122.7 | 39.6 |
| Local, conjunctions | 43,684 | 8,652 | 4,172 | 100.3 | 100.3 | 41.9 |
| Native entropy tree | 89,293 | 0 | 0 | 160.0 | 146.3 | — |

### Local edits versus ordered patches

At no more than 1,000 structural scores, the ordered list reached 42.67% mean validation accuracy. Uniform local branching reached 51.64%, residual-guided local branching 62.73%, and conjunctions 64.43%. The same constant specialist family and feature bank anchor this comparison. Ordered patches consumed fewer scores by the end of the main runs because the available positive edits ran out. The local search can partition either side of a prior split and can assign two new child distributions in one move.

In the full budget, residual priority improved retrospective test accuracy over uniform local search by 6.13 percentage points at almost identical structural score counts. Conjunctions added 0.85 points on average. Usefulness varied by seed. The three selected conjunction programs contained 41, 50, and 34 pair gates. The conjunction variant screened thousands of fit pairs, so structural score counts alone understate its work.

The native entropy tree delivered the strongest result among the learned graph variants, 71.46% mean retrospective accuracy. It grew by best-first fit information gain, with fewer routing CPU seconds than residual-guided or conjunction search. This is evidence that the generalized executable representation can express a useful conventional learner. It also sets a direct challenge for richer RCA edit policies: the fit-only tree growth rule retained the lead over the current residual and conjunction policies.

### Comparison at the same description budget

The diagnostic fits conventional log-loss trees with the same bank, fitting partition, minimum leaf size, depth cap, and leaf smoothing as the guided router. It translates each fitted conventional tree into the native graph solely for evaluation. The native graph and used-feature descriptions are charged identically. All 33 translations reproduced the independently reconstructed probabilities to within \(1.11\times10^{-16}\).

| Seed | Guided description | Guided validation acc. / CE | Matched tree description | Matched tree validation acc. / CE |
|---|---:|---:|---:|---:|
| 17 | 2,936 | 70.88% / 0.904 | 2,932 | 72.96% / 0.852 |
| 31 | 3,489 | 63.88% / 1.084 | 3,473 | 63.97% / 1.084 |
| 53 | 3,407 | 73.13% / 0.817 | 3,401 | 73.84% / 0.801 |

The matched trees had a 0.96-point mean validation advantage, 70.26% versus 69.30%. The archived v1 experiment had a much larger matched-budget gap under its earlier feature and size protocol. In v2, a local editable graph can approach conventional tree accuracy at comparable size on the same bank. The larger 512-leaf references reached about 75% accuracy and establish the remaining capacity headroom for this feature bank. [Same-budget tree trials](../../results/v2/tree_budget.json)

### Execution and cache ablations

| Seed 17 guided variant | Routing CPU s | Rows updated or replayed after edits | Histogram cells scanned | Validation accuracy / CE |
|---|---:|---:|---:|---:|
| Cached, incremental | 4.58 | 425,683 | 19,879,384 | 70.88% / 0.904 |
| Histogram and fit catalog cache disabled | 5.33 | 425,683 | 44,157,512 | 70.88% / 0.904 |
| Full graph replay after each accepted edit | 7.84 | 6,720,000 | 19,879,384 | 70.88% / 0.904 |
| Cost-aware site priority | 5.69 | 468,417 | 22,938,160 | 73.61% / 0.855 |

The first three variants reached identical selected programs and scored the same 4,924 candidates. Local updates cut rows touched by about 16-fold and routing CPU time by 41.5%. The local histogram and fit-catalog cache reduced routing CPU by 14.0% relative to the uncached control. Wall measurements for these one-seed diagnostics overlapped with other jobs. The cost-aware heuristic changed the trajectory and scored 5,105 candidates. Its one-seed fixed-budget gain is a separate finding from pure execution savings.

After incremental application and histogram reuse, structural scoring became the largest timed category. It includes proposal construction and full graph description checks as well as exact score statistics. Subtree description deltas and cheap bounds before materializing large numbers of program candidates are promising targets for the next CPU pass. [Phase profiles](../../results/v2/diagnostic/cpu_profile.pdf)

### Strict five-second wall comparison

Each cell selects the lowest regularized validation objective reached within five seconds of routing initialization. Graph units in this checkpoint table exclude the shared feature recipes. This measures the benefit of the search policy after the bank exists. [Wall-budget curves](../../results/v2/wall/learning_curves.pdf) · [Matched checkpoints](../../results/v2/wall/matched_budget_checkpoints.csv)

| Method | Strict ≤5 s validation accuracy / CE | Graph units | Mean CPU s at selection |
|---|---:|---:|---:|
| Ordered list | 42.67% / 1.524 | 266 | 0.63 |
| Local, uniform | 63.32% / 1.083 | 2,348 | 4.29 |
| Local, residual | 69.45% / 0.930 | 2,255 | 4.07 |
| Local, conjunctions | 70.02% / 0.918 | 2,108 | 4.25 |
| Native entropy tree | 71.47% / 0.876 | 2,871 | 2.69 |
| Cost-aware local | 69.76% / 0.931 | 2,347 | 3.89 |

Native entropy had the best five-second accuracy and cross-entropy. Conjunctions led the structural-score policies at that budget. Cost-aware selection improved accuracy by 0.31 percentage points over ordinary residual priority and produced slightly higher mean cross-entropy. Its fixed-budget gain on one seed did not carry over to mean timed cross-entropy.

### Learned executable examples

On seed 17 the conjunction program learned a root that combines two composed spatial tests. The true branch takes 7,813 of 12,000 validation images, then branches on a second independently discovered spatial expression. A deeper conjunction sends 1,128 images to a region with mean predicted probability 76.2% for digit 6. The example is a route trace of automatically selected computations. The graph records 25 interned shared nodes. [Readable route trace](../../results/v2/main/program_example.md) · [Portable graph and feature recipes](../../results/v2/main/17/conjunction/program.json)

## Controlled synthesis and transfer

A separate bounded typed synthesizer represents integer, Boolean, and sequence expressions. It constructs and searches executable programs from typed primitives, ranks by output error, and uses cached execution and semantic deduplication. The learner receives input/output examples and the requested output type. Task oracle code is used to generate labels and saved for audit. Each task has 96 fitting, 96 structural-scoring, 128 validation, and 256 final examples. Inputs are sampled independently with disjointness checked. The donor, target, and controlled task solutions are all fixed before the experiment.

In three runs per controlled task, the primitive index and shift controls solved 3/3 each. The sequence contrast solved 3/3, a scalar comparison solved 2/3, and scalar addition solved 1/3. Nested arithmetic and XOR of two learned comparisons solved 0/3 at 2,400 proposals, even though the grammar can express both. This study shows typed executable composition and also exposes the difficulty of finding complementary intermediate computations from a scalar end objective.

The transfer study uses fresh seeds 19, 37, and 61 and caps each client at 384 proposals. Independently learned donor programs supply recurrent operator skeletons. Syntactic abstraction replaces differing literals with typed slots. Relational abstraction additionally infers shared constants, ties, and fixed offsets from observed argument columns. Domain checks enumerate valid values for relational bindings. The reserved related scalar tasks use positions absent from the donor tasks. Changed-gap and changed-operator tasks probe whether the prior survives a distribution shift.

| Related scalar arm | Exact held-out solves | Mean proposals | Mean training CPU |
|---|---:|---:|---:|
| Initial primitives | 5 / 21 | 353 | 17.66 ms |
| Syntax-only library | 5 / 21 | 358 | 17.41 ms |
| Relational direct calls | 16 / 21 | 199 | 8.95 ms |
| Identical proposals expanded to ordinary expressions | 16 / 21 | 199 | 9.20 ms |

Two of the three seeds discovered a scalar abstraction equivalent to `read(i) - read(i - 2)`. It reduced two independent position slots with 256 bindings to one slot with 14 valid bindings. Fourteen of the 16 exact relational scalar solutions used a macro. On the third seed, alternative expressions for solved source tasks failed to yield the recurring skeleton. Related sequence transfer moved from 3/12 to 4/12 exact solves. At a changed coordinate gap, relational and cold search solved 0/9 and syntax-only solved 1/9. The affine relationship therefore helped sampling within its observed task family and offered little benefit outside it.

The expansion control replayed the same learned proposal stream and matched counts and predictions across all 45 target/seed pairs. It isolates the benefit of the proposal constraint from the availability of a named instruction or a shorter printed expression. The scalar transfer saved about 8.7 ms of search CPU per related client. Donor synthesis cost 0.54–0.75 CPU seconds per seed plus induction, so the seven related clients per seed did not repay the measured upstream cost. Macros are proposed at the root of an expression; expanded descendants can become beam parents without preserving nested call provenance. Three seeds and small constructed families limit the generality of this positive transfer result.

[Transfer curves](../../results/v2/transfer/transfer_curves.pdf) · [Exact metrics](../../results/v2/transfer/summary.json) · [Executable learned macro](../../results/v2/transfer/programs/37_heldout_contrast_1_relational.json)

## Limits and revised hypotheses

1. **Treat established local learners as the starting point for structural search.** Local branching erased most of the size-matched gap associated with the earlier list architecture, and native entropy growth led the current graph variants. Start at a native entropy checkpoint, then test whether fitted lookup specialists, revisiting internal splits, shared subgraph edits or two-edit lookahead can earn extra held-out gain at the same size and CPU budget. Each primitive or optimizer should publish the same scored local-edit contract.
2. **Measure the effect of CPU savings at each stage.** Preserve exact incremental scoring while replacing repeated whole-graph description checks with local dependency accounting. Compare eager and route-lazy scalar execution with end-to-end inference measurements. Measure the entire image pipeline before claiming a speed advantage over conventional CPU learners.
3. **Charge for learning the library.** The inferred coordinate relation changed what the synthesizer was likely to propose on related tasks. Future experiments should vary the number and diversity of related tasks, report the client count required to amortize source learning, and preserve enough unconstrained exploration to handle changed relationships.
4. **Test composition beyond this routing family and DSL.** MNIST search grows leaves and proposes conjunctions, and the generated tasks use a separate synthesizer. General node replacement, learned aggregation, multi-edit lookahead across learned graph components, and transfer through one shared optimizer remain unverified. The failures on nested numeric and Boolean tasks make intermediate credit assignment a higher priority than adding more primitives.

## Reproduce

The [RCA v2 instructions](RCA_V2_README.md) recreate the banks, training suites, CPU ablations, size-matched comparison and generated-task experiments. They also show how to execute both kinds of exported program. [Archived v1 experiment](RCA_V1_REPORT.md)
