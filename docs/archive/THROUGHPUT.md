# RCA statistical learning throughput audit

The raw MNIST regression persists in a same-host comparison. Final v8.2 reached **89.61%** official test accuracy in 30.01 process CPU seconds. V8.5 reached **88.87%** in 30.56. V8.5 fit fewer pilot candidates and sent more candidates to paired verification. Its validation-objective gain per paired decision was lower over the whole interval. Candidate generation itself was cheap. Full incumbent execution during context preparation, comparative execution, and work triggered by progressive fitting dominated the current CPU bill. The fresh v6.1, v6.5 and v7 reproductions also exceeded 91% official test accuracy. Their older structural-scoring protocol limits causal comparisons with the v8 family.

The audit adds a replay, external profiling, and a diagnostic using the existing consolidation switch. The production learner is unchanged. [Reproduction commands](../archive/benchmarks/throughput/README.md) · [Frozen records](../results/throughput/README.md)

## Protocol and historical quality

New clean runs used one numerical-library thread, raw uint8 MNIST, seed 59, an empty library and a fitted prior. The common partitions have 48,000 fitting, 4,000 comparison, 2,000 promotion and 6,000 validation rows. The existing cooperative guard checks RSS below 1 GiB, with a wall safety cap of 240 seconds. The clock covers training-data loading and task-dependent learning. Generic JIT warmup is separate. The v8, v8.1 and v8.2 implementations came from archives verified against prior checksums in scratch directories. V8 used one slot. The historical hooks supplied checkpoint fractions and copied counters. V8.5 used default prioritized learning and its native checkpoint implementation, which scores fit observations during training. The earlier versions score that partition retrospectively. Test evaluation used the common current runtime after all clean executables froze.

The v6 through v7 archives use 48,000 fitting, 6,000 structural-score and 6,000 validation rows. Structural scoring can directly admit edits. Validation chooses the returned checkpoint. The newer process uses separate stronger promotion observations and fewer rows per comparison. Older wall allowances also produced different measured CPU times. Earlier source snapshots recovered for this audit match all 126 published file checksums across seven configurations. The archived and fresh end-to-end measurements appear below. The restored final v8.2 tree is the exact starting point of v8.5. It differs from the earlier archived v8.2 MNIST source in scalar-MSE consolidation calibration. [V6.1](archive/V61.md) · [V6.5](archive/V65.md) · [V7](archive/V7.md) · [V8.2](archive/V82.md)

### Archived raw MNIST

V5.9 shows the archived fixed-head representation size and has no comparable regularized objective. The latency column uses warm batch-512 CPU time.

| Version | CPU / wall s | Fit / validation / test accuracy | Test CE | Test objective | Bytes | CPU µs/image | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v5.9 fixed head | 1.74 / 1.98 | 88.61% / 88.87% / 88.76% | 0.3910 | — | 112,828 | 13.60 | 349 |
| v6 | 29.75 / 29.82 | 88.72% / 87.98% / 88.83% | 0.3787 | 0.4012 | 43,532 | 5.76 | 623 |
| v6.1 direct | 29.80 / 29.85 | 92.17% / 91.03% / 91.75% | 0.2811 | 0.3169 | 71,368 | 8.45 | 852 |
| v6.1 bounded | 29.03 / 29.98 | 90.78% / 89.92% / 90.66% | 0.3206 | 0.3487 | 55,844 | 9.85 | 331 |
| v6.5 | 28.89 / 29.86 | 91.00% / 89.90% / 90.77% | 0.3079 | 0.3336 | 52,804 | 6.93 | 383 |
| v7 | 27.30 / 29.82 | 91.00% / 90.58% / 91.02% | 0.2992 | 0.3228 | 49,660 | 7.32 | 383 |
| v8 | 29.96 / 72.40 | 87.49% / 87.22% / 87.76% | 0.3935 | 0.4229 | 58,200 | 12.21 | 403 |
| v8.1 | 29.73 / 131.81 | 89.74% / 88.65% / 89.23% | 0.3441 | 0.3823 | 74,240 | 14.58 | 321 |
| v8.2 | 29.95 / 60.88 | 89.76% / 88.68% / 89.51% | 0.3291 | 0.3708 | 81,984 | 15.51 | 451 |
| v8.5 archive | 30.97 / 89.50 | 88.61% / 87.55% / 88.73% | 0.3749 | 0.4157 | 81,500 | 13.69 | 450 |

### Matched raw MNIST

| Version | CPU / wall s | Fit / validation / test accuracy | Test CE | Test objective | Bytes | CPU µs/image | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v8 | 29.94 / 30.64 | 88.45% / 87.67% / 88.49% | 0.3670 | 0.3940 | 54,448 | 9.72 | 323 |
| v8.1 | 29.99 / 31.38 | 89.57% / 88.92% / 89.12% | 0.3515 | 0.3924 | 79,588 | 15.38 | 323 |
| v8.2 | 30.01 / 30.16 | 89.80% / 88.78% / 89.61% | 0.3341 | 0.3787 | 85,904 | 17.81 | 443 |
| v8.5 | 30.56 / 30.73 | 88.88% / 87.62% / 88.87% | 0.3669 | 0.4080 | 80,264 | 14.22 | 472 |

V5.9 screened 2,277 feature signatures and retained 192 inputs to a fixed head in 1.74 CPU seconds. Its finite feature schedule and fixed-head fit have different units and objective from executable-structure search. The v5.5 profiles measure Boolean and integer exact synthesis. They give context for semantic indexing and leave contextual fitting and independent statistical verification outside their scope. [V5.9 record](../results/v59/direct/training.json) · [Exact synthesis profiles](../results/v55/README.md)

## Fresh pre-v8 end-to-end measurements

The old entry points ran in scratch directories with one numerical-library thread and the original seed-59 protocol. V6 through v7 used the original 30-second **wall** budget and stopped at its deadline. V5.9 used the original fixed grid or raw-pixel search schedules. All four v5.9 schedules finished before 30 seconds. The archived v6 cost model is the primary v6 rerun. The second row for v6 uses freshly calibrated costs, so it also exposes sensitivity to calibration and the wall deadline. Official test evaluation followed artifact freeze and used each version's own runtime. Bytes are stored JSON for v5.9 and lowered executable bytes for v6 onward. [Source checksums and frozen results](../results/throughput/legacy/README.md)

| Version | CPU / wall s | Fit / validation / test accuracy | Test CE | Test objective | Bytes | CPU µs/image | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v5.9 fixed head | 1.83 / 1.96 | 88.61% / 88.87% / 88.76% | 0.3910 | — | 112,828 | 13.62 | 349 |
| v5.9 pixels | 1.53 / 1.54 | 84.36% / 83.87% / 84.95% | 0.5450 | — | 89,263 | 1.13 | 258 |
| v5.9 rectangles | 10.16 / 10.70 | 84.04% / 83.55% / 84.62% | 0.5532 | — | 89,564 | 17.16 | 283 |
| v5.9 convolution | 14.32 / 15.46 | 84.79% / 84.47% / 85.29% | 0.5066 | — | 108,172 | 18.42 | 298 |
| v6 frozen costs | 29.01 / 29.90 | 87.99% / 87.43% / 88.53% | 0.3949 | 0.4151 | 40,144 | 4.92 | 615 |
| v6 recalibrated | 29.62 / 29.95 | 89.30% / 88.95% / 89.52% | 0.3613 | 0.3890 | 45,408 | 8.06 | 603 |
| v6.1 direct | 29.92 / 29.95 | 92.16% / 91.28% / 91.53% | 0.2798 | 0.3146 | 68,016 | 10.39 | 835 |
| v6.1 bounded | 28.36 / 29.81 | 91.68% / 90.95% / 91.59% | 0.2925 | 0.3219 | 59,156 | 10.26 | 339 |
| v6.5 | 29.36 / 29.84 | 91.50% / 90.63% / 91.30% | 0.2895 | 0.3184 | 60,036 | 7.11 | 384 |
| v7 | 29.68 / 29.86 | 91.58% / 91.05% / 91.56% | 0.2837 | 0.3096 | 54,624 | 6.12 | 389 |

The v5.9 primitive-only grid control was also freshly scored from its own frozen program. Fit, validation and test accuracy were 85.12%, 84.67% and 86.17%, with test CE .5143, 97,913 stored bytes and 11.27 CPU µs/image at batch 512. Its head fit consumed .152 CPU seconds inside the shared 1.83-second v5.9 grid run. Each v5.9 head retained 192 features. The grid and raw-search branches use different feature-ranking and selection paths. The original 86.17% primitive and 88.76% composed controls are preserved. [Primitive evaluation](../results/throughput/legacy/v59-rerun/direct/primitive-evaluation.json) · [Raw-search results](../results/throughput/legacy/v59-search-rerun/report.json)

### Candidate throughput and runtime bottlenecks

Candidate cells show total (rate per process CPU second). A v5.9 signature is a feature evaluation, v6 and v6.1 report pilot screens, and v6.5 and v7 count entries to the pilot fit path. The phase timers can overlap. Phase labels follow the historical instrumentation. [Counter tables](../results/throughput/COUNTERS.md) · [Normalized records](../results/throughput/summary.json) · [Pre-v8 checkpoints](../results/throughput/legacy/CHECKPOINTS.md) · [Validation curves](../results/throughput/legacy/learning.png)

| Version | Feature signatures | Pilot screens | Pilot-fit entries | Verification attempts | Accepted edits | Largest timed phases |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| v5.9 fixed head | 2,277 (1,242.4) | — | — | — | — | categorical head fit 0.57 s, image primitives 0.52 s |
| v5.9 pixels | 10,128 (6,602.9) | — | — | — | — | head fit 0.69 s, local data and partitions 0.32 s |
| v5.9 rectangles | 43,238 (4,257.2) | — | — | — | — | full feature execution 6.96 s, parameter proposals 1.11 s |
| v5.9 convolution | 75,709 (5,287.1) | — | — | — | — | full feature execution 7.09 s, parameter proposals 3.73 s |
| v6 frozen costs | — | 2,808 (96.8) | — | 211 (7.3) | 53 (1.8) | expression execution 7.65 s, full fitting 4.90 s |
| v6 recalibrated | — | 2,956 (99.8) | — | 225 (7.6) | 57 (1.9) | expression execution 8.46 s, full verification 5.01 s |
| v6.1 direct | — | 4,501 (150.5) | — | 342 (11.4) | 86 (2.9) | full fitting 6.47 s, statistical fitting 4.33 s |
| v6.1 bounded | — | 3,943 (139.0) | — | 303 (10.7) | 76 (2.7) | full fitting 6.75 s, statistical fitting 4.44 s |
| v6.5 | — | — | 3,681 (125.4) | 299 (10.2) | 65 (2.2) | structural verification 7.77 s, full fitting 6.90 s |
| v7 | — | — | 3,343 (112.6) | 300 (10.1) | 59 (2.0) | full fitting 9.34 s, structural verification 6.78 s |

V6.1 screened about 139 to 150 proposals per CPU second. V6.5 and v7 registered 125 and 113 pilot-fit entries per second, compared with 54 for v8.5 in the later matched run. The v6.5 and v7 phases spent several CPU seconds each on full fitting and structural verification. V7 spent another 4.79 seconds in consolidation search and accepted two consolidation edits. The earlier executions ran on a single structural split. V8.5 added paired comparisons and separate promotion evaluations, with different fit and verification work per candidate. The measured advantage of older end-to-end outcomes therefore survives reproduction, while the counters alone leave its cause unresolved.

### Exact synthesis, fitted-kernel and execution replays

The standalone **v5.5** engine solved all 25 held-out Boolean repeats at 5.44 CPU ms median. Over .1572 CPU seconds it admitted 19,550 expression-bank candidate events (about 124,387/s), examined 5,850 inverse anchors, and verified 25 complete candidates. The expression bank took .1385 CPU seconds, 88.1% of the total. Peak RSS was 95.6 MiB. This workload uses exact verification on independent 64/64/64-row partitions. [V5.5 runtime and profile](../results/throughput/legacy/v55/README.md)

The **v6.5** fixed grouping replay used 48 recipes, 48,000 fitting rows and 6,000 structural rows, with five fit repetitions per process. Both routes produced identical logits, rankings and decisions. [Grouped fitting records](../results/throughput/legacy/v65-fixed/fixed_agreement.json)

| Grouped fitter | Median fit CPU ms | Complete CPU / wall s | Peak MiB |
| --- | ---: | ---: | ---: |
| Observation-based reference | 216.23 | 1.720 / 1.720 | 327.5 |
| Compiled grouped fit | 45.30 | 1.123 / 1.141 | 327.0 |

The **v7** inversion replay covered five tasks and three seeds per search order. Candidate counts are per seed. Total CPU and parameter-fit CPU are medians in milliseconds. For the conditional case backward derivation reduced fitting time and left the complete-candidate count at 22. The unconstrained product and unsupported contrast paid their search overhead without an end-to-end gain. [Per-seed inversion results](../results/throughput/legacy/v7-inversion/inversion.json)

| Mechanism | Complete candidates per order | Forward / backward total CPU ms | Forward / backward fit CPU ms |
| --- | ---: | ---: | ---: |
| Known multiplier | 21 | 6.46 / 6.91 | 2.71 / 3.24 |
| Interacting product | 231 | 68.15 / 70.87 | 28.02 / 32.91 |
| Boolean gate | 22 | 10.10 / 8.89 | 6.10 / 3.32 |
| Conditional gate | 22 | 13.61 / 9.10 | 9.03 / 3.23 |
| Unsigned contrast | 231 | 67.87 / 68.58 | 27.10 / 26.56 |

The archived **v6–v7** fixed executables were also evaluated on 6,000 validation images in the same portable interpreter. Each value is the median of five passes or lowerings. Only v7's native-module digest matches its original executor here. These timings measure frozen inference and cost accounting. [Portable runtime records](../results/throughput/legacy/portable-runtime.json)

| Archived program | Plain CPU µs/image | Profiled CPU µs/image | Lowering CPU ms |
| --- | ---: | ---: | ---: |
| v6 | 7.05 | 8.08 | 1.644 |
| v6.1 direct | 10.01 | 11.69 | 1.520 |
| v6.1 bounded | 9.21 | 10.03 | 1.199 |
| v6.5 | 6.59 | 5.79 | 1.635 |
| v7 | 7.07 | 5.22 | 1.738 |

### Pre-v5.5 archival measurements

These retired editions retain recorded workloads and timings. The workspace does not have their runnable training implementations. The units are those of the original reports.

| Edition | Recorded measurement | Missing training entry point |
| --- | --- | --- |
| v1 | Full MNIST RCA scored 438,859 candidates in 57.96 wall seconds per seed on average. | Original `run.py` and its MNIST feature search and learner. [V1 report](archive/RCA_V1_REPORT.md) |
| v2 | Residual-guided MNIST routing took 4.90 CPU seconds on average, following 30.57 CPU seconds of shared-bank discovery. | `rca_v2.mnist` and its feature-bank and routing implementation. [V2 report](archive/RCA_V2_REPORT.md) |
| v3 | Bidirectional exact synthesis solved 21/27 fresh tasks at .168 CPU seconds per task on the archived v4 panel. | `rca_v3.experiment` and its exact learner. [V3 report](archive/RCA_V3_REPORT.md) · [Matched v4 panel](archive/RCA_V4_REPORT.md) |
| v4 | Fixed-bank inverse synthesis solved 12/27 fresh tasks at .140 CPU seconds per task. | `rca_v4.experiment` and its archive/inverse implementation. [V4 report](archive/RCA_V4_REPORT.md) |
| v5 | Persistent recursive search solved 102 mixed-curriculum tasks in 8.05 CPU seconds (12.67 exact tasks/s). | `rca_v5.study`, `rca_v5.batch` and `rca_v5.requirements`. [V5 report](archive/RCA_V5_REPORT.md) |

## Candidate funnel and learning productivity

The [counter tables](../results/throughput/COUNTERS.md) give cumulative counts and rates per process CPU second, including construction, signatures, screening, fitting, verification, execution, development, consolidation and abstraction. A dash means unrecorded or unavailable. The [CSV](../results/throughput/counters.csv) and [normalized records](../results/throughput/summary.json) retain provenance. The archives record 4,829 pilot screens and 363 verifications in v6.1 direct, 3,328 pilot-fit events and 273 verification attempts in v6.5, and 3,039 and 273 in v7. The v6.1 screen and v6.5+ pilot-fit counters use different stage boundaries. Later paired verification can also stop early.

| Matched run | Pilot fits | Fit rows | Shortlisted | Paired decisions | Early rejections / full pairs | Comparative rows | Edits / promotions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v8 | 3,573 | 5,476,197 | 1,172 | 1,171 | 862 / 208 | 1,313,792 | 69 / 69 |
| v8.1 | 1,611 | 2,030,176 | 534 | 531 | 208 / 323 | 1,488,864 | 102 / 46 |
| v8.2 | 1,972 | 1,995,082 | 494 | 494 | 197 / 297 | 1,382,816 | 91 / 42 |
| v8.5 | 1,633 | 3,157,623 | 643 | 641 | 348 / 293 | 1,369,120 | 113 / 75 |

The decomposition below uses the validation objective of the initial and final chronological protected programs. It divides by the exact time difference and uses one paired decision per candidate. The last factor describes net trajectory gain per comparison. It does not estimate the causal value of a comparison.

| Run | Δ validation objective / CPU s | Pilot fits / CPU s | Paired decisions / pilot fit | Δ validation objective / paired decision |
| --- | ---: | ---: | ---: | ---: |
| V8 | .06384 | 120.85 | .3277 | .001612 |
| V8.1 | .06430 | 54.37 | .3296 | .003588 |
| V8.2 | .06408 | 66.45 | .2505 | .003849 |
| V8.5 | .06182 | 54.19 | .3925 | .002907 |

Versus v8.2, v8.5 had about 18% fewer pilot fits per CPU second, passed 57% more of them to comparison, and had about 25% less validation-objective gain per paired candidate. In the final 20-to-30-second interval, v8.5 improved validation objective by .03779 versus .01415 for v8.2, at 29.11 versus 40.37 pilot fits per CPU second. V8.5's weaker finish included an earlier deficit. The gap to archived v7 also involves bigger programs and different selection and promotion practices. [Throughput and learning curves](../results/throughput/learning.png) · [Exact interval factors](../results/throughput/productivity.json)

## What the priority mechanism actually does

The agenda sets per-item utility to gain / (cost + 1e-8). Priority is u / (u + scale) + (now − last) / cycle. The scale is the median of up to 31 recent positive gain rates, floored at .001, or 1 before any positive rate. The cycle is max(.035, agenda cost × max(4, min(16, eligible count))). On completion the item retains .75 of its prior gain and cost and adds the current nonnegative credit and elapsed CPU respectively. The agenda updates typical service cost with .9 times the previous estimate plus .1 times elapsed CPU. V8.5 reserves every fourth service for ordinary exploration when eligible. Other services use the agenda score. [Agenda equations](../archive/rca/agenda.py) · [Learning loop](../archive/rca/approximate.py)

Ordinary construction tries up to 12 recipe positions per work unit. It advances typed Cartesian ranks and interleaves available acquired operands with fixed grammar forms. Three of every four ordinary services target the root, with the fourth sampling a local site. The local sampler weighs reachable error and favors the root and less-investigated sites. The image priority worker proposes two sampled rectangles and three shuffled reads, can include up to two recently activated operands, cycles through 4, 8 and 12 bins, and periodically offers a conditional. It can refit existing lookups. The one-dimensional coordinated semantic matcher does not run on raw images. [Typed recipes](../archive/rca/frontier.py) · [Priority and site selection](../archive/rca/approximate.py)

Within a work unit, candidates share a local requirement on 512 fitting rows. Cached probabilities and grouped statistics can be reused there. Pilot predictions rank by contextual loss or an available quadratic surrogate plus one-millionth of expression description units. At most three distinct observed behaviors enter the shortlist. The bounded exact seen cache skips repeats keyed by sample generation, root revision, site and Move. The same sketch may recur on another root or sample. For ordinary non-analytical candidates the first-ranked survivor normally refines. Later candidates can skip refinement if the estimated gain exceeds 3% of baseline loss. Progressive fits look at 2,048 and optionally 8,192 rows. Paired comparison uses looks at 256, 512, 2,048 and all 4,000 rows, with unfavorable early rejection and independent promotion on 2,000 rows. [Pilot, refinement and comparison](../archive/rca/approximate.py) · [Paired stopping rule](../archive/rca/evidence.py)

For site sampling, the weight is (sum of current losses in the routed rows + .5) times the site-role multiplier, times 4 for the root, divided by (1 + prior services of the path)^.55. The multipliers are 1 for an expression, .7 for a predicate, .25 for a lookup key and .10 for a raw key operand. Routes with fewer than 16 pilot rows are skipped. The following throughput comes from the separate phase-timer run. Service CPU includes screening, refinement and comparison. The paired gain column sums measured gains of the winning edits on their own comparative contexts. These gains do not telescope to held-out improvement and favor early opportunities where the incumbent is weak. [Per-origin and per-method ledger](../results/throughput/phase/profile.json)

| Proposal origin | Service CPU s | Pilot fit calls | Pairs | Accepted | Accepted / pairs | Sum of winning paired gains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 8.79 | 718 | 212 | 50 | 23.6% | .3822 |
| Priority | 9.37 | 359 | 171 | 52 | 30.4% | 1.5153 |
| Consolidation | 6.37 | 234 | 132 | 0 | 0% | .0000 |

The associative family produced 95 accepts from 311 pairs, with 8.88 CPU seconds in comparison calls and 1.614 summed winning gain. Conditional proposals yielded 6 from 22, .50 seconds and .284 gain. Replacement yielded 1 from 50, .30 seconds and a gain below .001. Consolidation yielded 0 from 132 despite just .49 seconds inside comparison calls. It made 194 progressive fit calls. Ordinary and priority work made 132 and 131 progressive fits. Thus comparison CPU alone would miss most of the consolidation expenditure. The directed image worker produced larger observed gains per CPU second. Context and trajectory differences prevent interpreting that ratio as an intrinsic quality advantage for each nominated candidate.

## CPU and memory profile

The clean v8.5 run used 30.56 process CPU seconds. Its legacy inclusive phase record shows 10.15 seconds of progressive fitting, 9.21 comparative, 8.67 local context, 2.44 pilot fitting, and 1.97 checkpoint validation. Context preparation can occur inside progressive fitting. Do not add the inclusive totals.

A separate 30.62-second run added call-site and exclusive phase timers without continuous Python call profiling. Its final test accuracy was **88.85%**, close to the clean run's 88.87%. This is a comparable trajectory-level check, not identity. The heavy Python call trace finished at **81.57%** on the same allowance. It identifies expensive Python call paths, without supplying representative CPU shares for clean learning. [Clean phases](../results/throughput/current/training.json) · [Phase timers](../results/throughput/phase/profile.json) · [Heavy Python profile](../results/throughput/profile/python.pstats)

| Exclusive measured activity | Process CPU s | Interpretation |
| --- | ---: | --- |
| Cost-profiled native execution | 11.26 | Whole candidate or reference execution with cost accounting, plus promotion and validation |
| Plain native execution | 9.71 | Full incumbent resets, ranking and candidate stability observations |
| Native lowering | 2.34 | Python lowering, instruction construction and conversion, including calls outside the learner's plan cache |
| Language maintenance | 1.57 | Retaining and indexing program terms after promotion |
| Cross-entropy | 1.33 | Predictive loss work and associated NumPy operations |
| Scheduler bookkeeping | .55 | Exclusive scheduling time with discovery and retrieval charged separately |
| Other paired comparison work | .46 | Python and NumPy work beyond nested dispatch, loss and cost measurements |
| Quantile binning / key preparation | .36 / .26 | Separate exclusive times for quantiles and surrounding key work |
| Probability calculation | .26 | Softmax |
| Hypothesis generation | .20 | Exclusive generation, with retrieval charged separately |
| Signature acquisition / fingerprinting | .01 / .08 | Aligned signature access and coding, excluding nested native dispatch |
| Compiled grouped Newton | <.10 | Compiled accumulation, excluding surrounding processing |

In the phase-timed run there were 1,311 cost-profiled native calls and 1,000 plain native calls. Within the comparison phase the kernel ran 1,229 times over 1,055,392 rows. In local-context preparation alone, 356 incumbent replays processed 1,251,328 rows. An additional 336 replays occurred inside pilot ranking. Lowering ran 1,514 times at all points, including 356 in local-context preparation and 336 in ranking. The clean learner's cached plan counter records 640 lowerings because it does not include those calls to the partition's native backend. The current clean comparison cache recorded 1,470 full-fallback candidate blocks, 192 incremental blocks, and 429 full profile cache hits. Candidate-block requests, actual profiled invocations and pilot fit calls are different units. [Native execution](../archive/rca/native.py) · [Partition reset and incremental fallback](../archive/rca/incremental.py)

From 1 to 5 CPU seconds the profiled trajectory spent 2.54 of 4.24 seconds in plain and profiled native execution. From 20 to 30 it spent 7.12 of 9.83 seconds there. The protected programs grew from 9,436 to 85,028 bytes. Working samples rotate every eight development investigations, replacing part of the representative prefix and clearing working fit contexts and partition caches. Within a fixed size, the local context cache holds one current site/root pairing. A root revision triggers native reset at a different fitting size, even when the new context is used only to judge an already completed additive modification. Program size amplifies these costs. The clean run's final comparison profiling needed 1.29 million native rows including references. Peak process RSS was 472 MiB in the clean run versus 451 MiB in the phase-timed run. Sampled RSS went from about 288 MiB to 433 MiB in the latter, with about 17.8 MiB of tracked live partition-cache payload at the final checkpoint. Payload counts omit inputs, bytecode, Python objects, allocator retention and JIT state. The aggregate memory and allocation peaks do not identify a single owner for the remaining RSS. [CPU and memory plots](../results/throughput/profile.png) · [Sample rotation and context invalidation](../archive/rca/approximate.py)

The replay's separate allocation trace found about 3.1–3.3 MB of peak tracked allocations during the fixed fitting batch, excluding pre-existing arrays, native state and untracked allocator costs. A developed routed site retained a 3,001,152-byte image slice. Two consecutive accesses to the same scoped inputs returned equal values backed by separate buffers of that size. This follows from constructing a context on advanced-indexed rows and then independently indexing inside the scoped view. It confirms redundant copies for that path. It does not identify their share of program-wide RSS.

Checkpoint validation was timed inside the allowance. The audit wrote its artifact JSON after training. Standalone encode cost for the developed program was about 6 ms per compact JSON snapshot. The earlier v8.5 longitudinal run counted .137 CPU seconds of live checkpoint serialization accumulated before its 30-second record. This excludes that record’s own write. Large source trees and session dumps still merit separate accounting from deployed bytecode size. [Allocation and serialization probes](../results/throughput/interventions.json) · [Longitudinal accounting](archive/V85.md)

## Fixed-work controls

Each replay held the ordered observations, incumbent, 24 root-extension recipes, fitted comparative candidates and objective calibration fixed. Eighteen recipes yielded a pilot expression. The 25 fixed complete candidates include those fitted updates and seven opposite-direction corrections to check the early-rejection path. Fitting uses ordered prefixes of one 8,192-row sample. Verification uses 6,000 fixed structural rows from the original training-side pool. This comparative-only replay never loads the official test split. Each clock is the median of three process CPU timings. [Recipe fixture](../results/throughput/fixture.json) · [Completed corrections](../results/throughput/candidates.json)

| V8.5 incumbent | Native bytes | Shared 512 pilot CPU ms | Rebuild context per pilot CPU ms | Single 8,192-row fit CPU ms | Progressive fit CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early | 10,948 | 8.9 | 29.9 | 35.9 | 58.9 |
| Middle | 38,500 | 15.0 | 129.9 | 89.9 | 232.7 |
| Developed | 80,264 | 22.4 | 278.1 | 162.3 | 452.9 |

Context sharing preserved all fitted expressions and their ranking. A benchmark-only batch kernel sharing per-row residual and curvature across candidates produced identical grouped corrections and ranking. Its complete early/middle/developed batches took 10.4/10.4/19.9 ms. The results justify measuring larger prefiltering batches, with limited evidence that rewriting the existing grouped kernel would solve the throughput problem. Archived v6.5 already accelerated its fixed grouped fit from .2204 to .0439 CPU seconds on 48 candidates. Total fixed replay cost moved only from 1.977 to 1.035 seconds, with identical numerical results. The older v6.1 fixed replay cut fit-update CPU from .942 to .071 seconds and total replay CPU from 3.10 to 1.95, without changing replay rankings or decisions. Those wins apply to their tested work. [Current replay](../results/throughput/replay-current.json) · [V6.5 fixed fit](../results/v65/fixed_agreement.json) · [V6.1 replay](../results/v61/replay_agreement_bounded.json)

For the developed incumbent, progressive fitting processed **18,432** fitting rows versus **196,608** for fitting every recipe once on 8,192 observations, yet used **2.8×** the CPU. It also changed the fitted tables and all three of the top-ranked choices. In a narrower intervention holding the exact schedule, update and score fixed, reusing the unchanged incumbent and evaluating only the additive correction in the stability test cut CPU from **438 to 64 ms**. All 24 outcomes, including no-fit outcomes, were identical. This isolates repeat evaluation of the unchanged part of the candidate as a major cost for this workload. It does not quantify the speedup for routed or non-additive edits. [Root reuse intervention](../results/throughput/interventions.json)

| V8.5 incumbent | Native full CPU s | Native progressive CPU s | Native full / progressive candidate rows | Full vs progressive decisions |
| --- | ---: | ---: | ---: | ---: |
| Early | .305 | .253 | 150,000 / 109,792 | 25 / 25 |
| Middle | 1.041 | .750 | 150,000 / 106,352 | 25 / 25 |
| Developed | 2.283 | .858 | 150,000 / 56,480 | 25 / 25 |

Rankings on candidates that completed both comparisons agreed. The developed full-route replay used native fallback on all blocks, in both shared and native controls. Dropping branches alone still left a COUNT instruction, so the static cost path stayed ineligible. A second explicit projection replaced routed conditionals with a fixed branch and COUNT with zero. It changed the diagnostic incumbent and shows what the static path can do on an eligible workload. On that projected developed root, incremental comparison ran all 25 blocks without native candidate fallback. CPU fell from 2.031 to .290 seconds, all rankings and decisions agreed, and the maximum paired objective difference was 3.0e-13. On the actual developed root, disabling cost accumulation while keeping native execution produced identical logits and changed the full fixed native call batch from 2.146 to 1.965 seconds. Most of the cost came from executing the program, rather than adding cost counters inside it. [Replay curves](../results/throughput/replay.png) · [Static projection](../results/throughput/interventions.json)

V8.2 and v8.5 produced the same fitted results and objective rankings on the common recipes. On the developed incumbent, shared pilot CPU was 23.5 ms under v8.2 and 22.4 under v8.5. Progressive fitting was 457.5 and 452.9 ms respectively. The native and grouped fitting modules have the same source hashes across the matched late versions. V8.1 measured a faster developed replay at 14.6 ms for the shared pilot and 281.8 ms for progressive fitting on this host. Restored v8 took 15.8 and 376.5 ms on the same developed workload. The earlier partition behavior differs and the timings are serial observations from a shared host. The result compares concrete paths without isolating effects of individual cache changes. The data do not support a slower arithmetic kernel as the source of the v8.5 versus v8.2 end-to-end gap. [V8.2 replay](../results/throughput/replay-v82.json) · [V8.1 replay](../results/throughput/replay-v81.json) · [V8 replay](../results/throughput/replay-v8.json)

## Principal bottlenecks and next checks

**Established on the measured workloads.** Current signature collection and cheap proposal generation did not dominate. V8.5 processed fewer pilot candidates per CPU second than v8.2 despite faster early-reject comparisons in the trace. It spent more total work on fitting rows, incumbent setup and refinement, and chose an overall less productive comparative funnel. Profiling and the exact additive intervention both identify repeated native execution as the largest actionable cost. Staged comparison still saves substantial work on fixed candidates. The same evidence does not support replacing it indiscriminately with exhaustive comparison.

The existing consolidation switch gave a second causal intervention at the level of a whole search policy. With consolidation disabled, the 30.62 CPU-second v8.5 trajectory reached **90.01%** test accuracy and **.3673** test objective, compared with **88.87%** and **.4080** in the clean default. It processed 1.98 million fitting rows versus 3.16 million, with 114 versus 113 accepted edits. Because removing a scheduler activity changes all subsequent choices, this does not measure a fixed per-candidate speedup or establish that consolidation should always be disabled. It supports the phase ledger's diagnosis that reconstruction work competed with short-budget discovery. The historical long trajectory shows consolidation can become productive later. [Consolidation-off control](../results/throughput/consolidation-off/README.md) · [Longitudinal v8.5](archive/V85.md)

**Unresolved.** The recovered v7 run led v8.5 by 2.69 percentage points. How much of that lead would survive with the newer comparative and promotion split remains unknown. Priority scheduling, resource sharing, evidence policy, and program shapes also differ. The timing data cover one seed's search paths. A finer attribution requires matched repeated runs that control selection, fit policy and verification.

1. **Reuse the unchanged executable contribution before widening fitting looks.** Add a checked fast path for the additive stability test, then confirm exact fitted structures, objective order and protected decisions on frozen work. Extend to other routes only after confirming operation order and correct masks. Share a prepared incumbent per root and observation scope, with a controlled test of cache refresh on sample rotation.
2. **Give expensive refinement a cheaper admission check.** Measure proposed, screened and verified counts by origin at the same CPU budget. Start with consolidation groups whose exact transformations are already known, and test whether an early contextual screen can reject weak approximate groups before acquiring expensive fit observations. Recheck on long runs where consolidation can matter.
3. **Keep cheap screening broad while ranking by real gains.** Run a controlled replay of wider pilot batches using the same recipes and fits. Retain the current progressive verification policy for strong survivors. Check whether additional cheaply screened candidates improve the number of useful nominations, since the batch intervention showed mixed timing and exact numerical agreement.
4. **Reduce evaluation and allocation work by scope.** Cache ordered routed input buffers where justified, avoid unnecessary native lowering of static subtrees, and test incremental output and cost reconstruction separately. Warm fixed execution runs should compare plain native, native with profiling, and valid incremental paths on the same bytes and row scopes.
5. **Revisit implementation language after replay targets are stable.** Rust could lower overhead in Python AST traversal, hashing, lowering, and library record maintenance. Those were measurable costs, especially in the call trace. The low-overhead profile put all lowering at 2.34 of 30.62 CPU seconds. The grouped arithmetic and interpreter loops already run in compiled code. Porting the same schedule would leave repeated program execution, routing-driven fallback, observation work and candidate quality intact. Changing those behaviors is a methodological or algorithmic improvement independent of implementation language.

[Clean and profiled checkpoint metrics](../results/throughput/CHECKPOINTS.md) · [Counter definitions](../results/throughput/COUNTERS.md)
