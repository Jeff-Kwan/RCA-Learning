# RCA v8.5 construction audit and coverage experiments

## Frozen reference

The [final v8.2 source manifest](../../results/v85/v82-source.json) records the pre-change tree hash and a hash for every source file. The [source archive](../../results/v85/v82-source.zip) is for replay in a scratch directory. Executables, languages and experimental records remain in their historical result directories. The [composition snapshot patch](../../results/v82/composition_source_snapshot.patch) restores the slightly earlier tree used to produce the original composition comparison.

### Failed-root conditional replay

Three failed v8.2 conditional models received the same 22 derived integer operands and 64 raw reads. The two useful derived operands were present throughout. Moving those two operands from the end to the front was the sole intervention. No gate, branch choice, or fitted parameters were supplied. Six visits per arm generated 114 gate sketches and investigated 24 complete moves. [Archived procedure and records](../../results/v82/composition_intervention/README.md).

| Seed and failed arm | Target gate sketches, first / last | Complete moves with correct gate operands and branch sources, first / last | Held-out MSE, first / last |
| --- | ---: | ---: | ---: |
| 59, supplied template | 2 / 0 | 2 / 0 | .20016 / 29.22705 |
| 59, template and distractors | 2 / 0 | 2 / 0 | .20016 / 34.02005 |
| 60, supplied concrete | 2 / 0 | 2 / 0 | .20658 / 26.08808 |

The gate routine formed unordered pairs within a 12-element derived slice, advanced the slice by ten positions on alternating visits, and nominated eight cyclic pair positions from each visit's slice. Derived operands at positions 20 and 21 shared only the third shift's slice (zero-based visit 5) and occupied its first pair position. Visit 5 nominated positions 40–47, so it skipped that pair. With the target pair first, visit 0 included it and emitted both orientations. Raw reads participated in threshold and branch screening, while two or more derived operands excluded all raw–derived and raw–raw comparison pairs from this shortcut. Directed branch fitting could rank separate numerical sources on either side of a proposed gate. Its four completed-move shortlist came after the missed gate stage. Changes to branch fitting or comparative scoring could therefore leave this failure unchanged. [Source archive](../../results/v85/v82-source.zip).

### Wider pure interactions

Across three seeds, both forward completion and backward semantic docking tried four of 48 shuffled anchors and all 47 alternative partners per anchor. The true pair had no eligible anchor in these draws. Every arm inspected all 48 operand signatures and scored 188 anchor–partner combinations. XOR's true operands had exactly zero fitting-set marginal correlation. Its held-out errors were .4990, .5103 and .5051. The numerical products' absolute fitting-set marginal correlations were at most .0184 and their held-out MSEs were 2,266.27, 2,349.50 and 2,355.98. Completing each bound partner efficiently left the unbound anchors unexplored. [Frozen operator study](../../results/v82/docking/README.md).

Replay both references from the repository root with the numerical dependencies installed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
rca_root="$PWD"
rca_reference="$(mktemp -d)"
python -m zipfile -e results/v85/v82-source.zip "$rca_reference"
ln -s "$rca_root/benchmarks" "$rca_reference/benchmarks"
ln -s "$rca_root/results" "$rca_reference/results"
cd "$rca_reference"
patch -p1 < results/v82/composition_source_snapshot.patch
python -m benchmarks.v82.composition_intervention --primary results/v82/composition --output "$rca_reference/pair"
python -m benchmarks.v82.docking_diagnostics --output "$rca_reference/docking"
cd "$rca_root"
python -m benchmarks.v85.reference --replay "$rca_reference" --output /tmp/rca-v82-coverage-reference.json
```

The scratch run reproduced all six conditional and all twelve pure-interaction records, excluding measured CPU times. [Archived and replayed measurements](../../results/v85/reference/coverage.json).

## v8.2 restriction audit

The categories follow the brief. **A** is mathematical admissibility, **B** is bounded work and memory, **C** is a search-order preference, and **D** is an artificial exclusion or lost continuation. Several mechanisms combined legitimate resource bounds with missing continuation.

| Area | Frozen behavior | Class and effect |
| --- | --- | --- |
| Types and arguments | Expression signatures checked kinds, independent branch types and vector widths, rectangle bounds, and literal domains. | **A.** These constraints define valid executables. |
| Operation families | The agenda selected one family per service. Arithmetic, associative, and logical items recurred. On repeated misses, other items could expire until a later observation-generation revision. Agenda service history survived normal root changes at stable keys. | **B/C** for one bounded service and productivity order. **D** where expired work had no ordinary cursor continuing the forgotten family. |
| Raw inputs | Ordinary reads cycled through shuffled columns in small batches. Conditional docking relied on the first 64 columns of that order. Rectangle seeding used random sizes capped at 10, with perturbation around prior rectangles. | **B/C** for batching and useful local proposals. **D** for columns beyond the conditional prefix never entering that shortcut's fixed pool. |
| Definition retrieval | Indexed structural retrieval used four active events, bounded candidate scans, and updates gated by library revision. Selective completion stopped after its pilot quota. | **B/C** for indexes and scoring. **D** for compatible definitions beyond the served prefix when no further library revision advanced retrieval. |
| Template instantiation | Most bindings were sampled from bounded literal domains or current/observed operands. An acquired event usually ended after one concrete service or up to eight template services, sometimes after no new instantiation. | **A** for invalid offsets and types. **B/C** for per-work sampling. **D** for uncovered admissible arguments with no continuation. |
| Intermediates | A 96-entry cache preferred keeping acquired-provenance nodes. A proposal saw at most 20 learned nodes and six nearby nodes, or four known nodes for simpler cases. Discovery retained selected executable sources under 48 units. | **B/C** for cache and locality. **D** where eviction, acceptance, or the size filter removed the only route to bind an intermediate. |
| Anchor selection | Pure-interaction controls fixed four anchors. The active arithmetic shortcut preferred incumbent anchors when available, while logical docking used up to two anchors and a moving numeric choice. | **C** for early anchor priority. **D** when an unbound anchor outside the prefix had no ordinary traversal across its compatible partners. |
| Operand pairing | Conditional sketches chose eight pairs from 12-element slices and switched to derived-only comparison pairings where possible. Ordinary compositions also generated a bounded random sample of pairs per service. | **B/C** for current-service budgets. **D** for systematically omitted mixed pairs or valid pairs repeatedly missed by the inner schedule. |
| Gates and branches | Joint docking allowed different branch sources and compared affine branch losses on each side. Forward branch proposals emphasized a four-source marginal shortlist. Other affine-gate recipes fitted the same source on opposite sides. | **C** for independent branch loss ranking. **D** where a template required a single source, or a shortlist was the sole route to a valid branch pair. |
| Partial work | A 24-entry LRU retained docking visit counters by trajectory, role, path, type, and family. It could survive a root revision. | **B** for bounded cached context. **D** if eviction erased the only record of an unfinished recipe and renewed work repeated its prefix. |
| Complexity | The typed AST had no global depth constant. Ordinary construction reused shallow source patterns. The intermediate filter and proximity and elite prefixes limited available nesting ingredients. | **D** for structurally expressible compositions with no persistent generic construction route. Native support and valid term semantics remain **A**. |
| Consolidation | Global observation indexed distant leaf groups of arbitrary size. The learner admitted at most five prioritized groups and commonly dropped two-slot arithmetic reconstruction while retaining direct transformations. | **B/C** for grouped observation and bounded service. **D** where the same shortlist or slot gate made a valid group unreachable under an unchanged root. |
| Candidate shortlisting | A 14-move batch fed a three-candidate progressive shortlist. Equal pilot signatures within this context kept one candidate. A bounded deduplication cache reset at 1,024 entries. | **B/C** for finite-sample screening and paired-verification workload. Pilot equivalence supplies no proof of executable identity. The earlier construction exclusions happened before this shortlist. |
| Context invalidation | Effective contexts were scoped by root, site, and aligned rows. Observation rotation cleared fitting contexts and partitions, while root changes renewed structural opportunities. | **A/B** for refreshing stale fitted evidence and bounded caches. **D** where invalidation erased observation-independent search progress or recreated an identical exhausted investigation. |
| Agenda capacity and developmental state | Up to 48 opportunities could be retained, with exhausted items eligible for removal. A full live queue rejected new work. Optional development forks maintained full independent trajectories. | **B** for a bounded agenda and protected executables. **D** when rejected discovery work had no regenerable recipe or waiting progress, or separate programs multiplied search lifecycles. |

## A1. Finite typed prefixes

An independent enumerator defined 117 admissible structures across unary absolute value, ordered subtraction, commutative absolute difference, an independently bound conditional, nested absolute subtraction, and an acquired offset template. All 117 reached production screening on aligned observations with zero duplicate constructions within any selected prefix. The conditional covered 64 independent gate-and-branch bindings. The nested family required 19,862 decoder positions to reach 16 structures, a concrete cost of a sparse generic ordering. The experiment screened structurally distinct candidates that shared finite observational signatures. Reversed commutative pairs and out-of-domain offset bindings are reported explicitly. [Finite-prefix checks and reproduction](../../results/v85/coverage-prefix/README.md).

## A2. Continue past a late useful pair

The bounded replay starts with the frozen pair-last operands and uses the production Cartesian unranking to screen all 462 distinct ordered comparisons of the 22 derived operands. Each comparison can fit different branch sources selected from all 86 supplied inputs and derived computations. The existing batched branch moments rank them and the common affine branch fitter completes up to four candidates per 19-sketch service. This controlled replay fixes the comparator family and operand supply, and lets data determine the gate, both branch choices, and the coefficients. [Frozen executables and retrospective metrics](../../results/v85/coverage/README.md).

| Failed v8.2 arm | Held-out MSE at 114 sketches | Held-out MSE at 462 sketches | Bytes, start → selected | Full CPU s |
| --- | ---: | ---: | ---: | ---: |
| 59, supplied template | 29.22705 | .20016 | 62,600 → 456 | .162 |
| 59, template and distractors | 34.02005 | .20016 | 189,188 → 456 | .238 |
| 60, supplied concrete | 26.08808 | .20658 | 14,200 → 456 | .086 |

All three replays still failed at the historical 114-sketch boundary. The useful pair entered at sketch 441 and both orientations reached comparative evaluation in the batch ending at sketch 456. The full sweep performed 79,464 separable branch scores and 100 complete comparisons in each context. The frozen models reproduce the old pair-first losses exactly. The finite continuation turns a missed nomination into a recoverable late discovery when the operands are supplied. Autonomous learning must still acquire the ingredients and allocate enough gate work.

## A3–A4. Wider pure interactions and order

The fixed spaces contain every distinct unordered pair for XOR (1,128) and every distinct ordered pair for a product with an affine-fitted right operand (2,256). Both methods start with all 48 reads, in the old seeded raw order, and use the same mathematical fitting and fitting-only selection as the original mechanism diagnostic. The priority arm interleaves an ordinary entry with an anchor-wise semantic match. Its finite harness marks screened pairs so later nominations do not repeat the expensive fit. Both arms reach every pair. [Protocol and frozen evidence](../../results/v85/coverage/README.md).

| Case / seed | First useful pair rank, ordinary / priority | CPU ms until its screening batch finishes, ordinary / priority | Final held-out loss, both |
| --- | ---: | ---: | ---: |
| XOR 59 | 536 / 334 | 18.6 / 3.9 | .00000 |
| XOR 60 | 1,042 / 307 | 49.2 / 6.3 | .00000 |
| XOR 61 | 1,077 / 1,112 | 63.2 / 20.1 | .00000 |
| Product 59 | 1,064 / 362 | 214.5 / 64.8 | .06232 |
| Product 60 | 2,077 / 328 | 361.6 / 68.7 | .06327 |
| Product 61 | 2,112 / 1,973 | 415.9 / 382.9 | .06343 |

The reported product rank is the first orientation containing the two useful variables. The final selected product has the orientation needed for the affine offset. Priority reached the useful pair sooner in CPU time in this replay, even when XOR seed 61 needed more pair inspections. End-of-coverage CPU was .039–.066 s for ordinary XOR and .028–.051 s for prioritized XOR, and .398–.445 s for ordinary products and .371–.492 s for prioritized products. The priority arm attempted 2,256 repeated nominations in each case and fit each admissible pair at most once. These controls demonstrate identical eventual pair coverage and measure two search orders in a narrow space. They leave the time needed for an autonomous search across the full interleaved grammar to the learning experiments.

### Full learner on the same 48-read tasks

With an empty starting language and a four-CPU-second allowance, the full learner solved XOR at seed 59 (zero held-out error and a 164-byte executable). Seeds 60 and 61 selected the 52-byte prior with .5000 held-out error. The two failed runs still sent 287 and 68 predicate fits to verification. Seed 60 promoted none, and seed 61 promoted one developing edit before validation selected the prior. Those counts cover all predicates. The trace cannot locate the exact target pair's first failing stage in these two runs.

The product test MSEs were 151.6107, .06402 and 98.3159, with 43, 124 and 55 affine-product candidates respectively sent to verification. The 808-byte seed-60 executable captured the interaction and approached the .0625 noise variance. Seed 59 retained a multiply whose arguments both reference the target inputs inside a larger 38,576-byte program. It reached useful local composition while the whole executable stayed far from the reference. Seed 61 finished without a product of the two target inputs in the selected result. The failed seeds spent 1.057 and .942 CPU seconds in local-context construction, native preparation, and language maintenance, versus .242 seconds on seed 60. They conducted 518 and 613 ordinary screens, versus 1,496 on seed 60. These measured expenditures establish where time went and leave the cause of the seed dependence open. The fixed-operator coverage result therefore measures available construction, and the full learner measures how much useful construction makes it through scheduling, fitting and selection within this budget. [Full-learner records and exact source](../../results/v85/interactions/README.md).

## C. Autonomous construction with acquired inputs

All main-study models started from a fitted prior and used the archived 3,072 / 1,024 / 1,024 / 512 fitting, comparative, validation and promotion partitions. The 4,096 held-out observations were opened after the executable and language artifacts for all 31 arms were frozen. Each arm used 3.81–3.88 process CPU seconds of a four-second allowance. The ordinary and priority controls shared the fitting and verification machinery and the same starting definitions within a mode. Ordinary runs could still bind the supplied template through the generic frontier. Both modes could construct ordinary offsets and independent arguments. The concrete condition supplies derived motif definitions and the template condition supplies an offset relationship whose arguments are discovered by construction. [Frozen study, exact source, and validation curves](../../results/v85/acquisition/README.md).

| Starting language, priority enabled | Novel binding held-out MSE, seeds 59 / 60 / 61 | Conditional held-out MSE, seeds 59 / 60 / 61 |
| --- | ---: | ---: |
| Empty | 61.4819 / 11.1939 / 13.5865 | 76.6736 / 72.0284 / 73.9146 |
| Concrete | .1951 / .2015 / .2016 | .1996 / .2032 / .2056 |
| Template | .1955 / .2006 / .2026 | 31.4969 / 30.3793 / 17.1600 |
| Template and distractors | .1950 / .2038 / .2015 | .2019 / 30.6201 / 73.4031 |

The nine assisted novel-binding arms recovered the exact motif and crossed the predeclared validation MSE threshold of .25 at the first recorded checkpoint between .803 and 3.207 CPU seconds. The empty controls never crossed it. At seed 59, ordinary-only empty and template arms both retained the novel-binding prior (held-out MSE 63.6686). The ordinary template arm still instantiated 58 bindings. This places its observed bottleneck after registration of the template and supports prioritization as an accelerator at this budget. Exact template use is recorded through structural capture and available provenance. An expression matching a supplied definition can also be synthesized from primitives, so the recorded provenanced deployments are a lower bound on structurally matching executable uses.

On the conditional, both generic enumeration and the shortcut nominated the concrete motif comparison in every seed. The candidate pair reached comparative verification. All three selected an exactly aligned gate and were below .30 validation MSE by .820 CPU seconds. The first archived v8.2 concrete docking seeds had held-out MSEs .1993, 26.0881 and 23.661, establishing a descriptive improvement under different single-trajectory scheduling. [Historical comparison](../../results/v82/composition/README.md).

For the three template-only conditional runs, both derived target operands entered the stable registry. At seeds 59 and 60, neither ordinary nor shortcut gate screening nominated the joint target within the budget. At seed 61, the aligned pair reached comparative scoring at 1.267 CPU seconds and was retained in local replacements. The first retained edit used both correct raw sources at path `(0, 0, 1)` in the current additive program. It fit a local residual with slopes .584 and −.311, so it improved that context without supplying a whole-program reconstruction. Later aligned gates were also local. The learner selected an 8,448-byte result with 17.160 MSE. Thus some failures remain at pair timing and one occurs after pairing, when an exact local gate fails to organize the whole executable. In the template-plus-distractors condition, seed 59 solved through the shortcut, seed 60 registered both ingredients without a joint nomination, and seed 61 did not register both. The seed-59 ordinary conditional arms scored 79.2305 with the empty language and 78.0393 with the supplied template.

The seed-67 reuse diagnostic separated empty, previously bound concrete, and previously bound plus autonomously acquired templates. Their held-out MSEs were 56.9445, 64.0082 and 76.1714. The autonomous condition recorded 144 activations, zero retained provenanced operands, and no joint target gate. This single comparison is evidence of negative transfer under the seed-67 budget. The retained language came from the earlier donor study, so no new donor acquisition cost was charged. [Archived donor record](../../results/v82/cumulative/README.md).

### Focused replication on the final core

The final recorded core repeated the 59 and 60 conditional cases at 3.83–3.92 CPU seconds per arm. Concrete definitions retained exactly aligned gates and were the only arms to cross .30 validation MSE. Seed 59 first crossed at the final checkpoint, and seed 60 crossed at .810 CPU seconds. Template-only seed 59 registered both target operands without nominating the pair. Template-and-distractors seed 59 produced a paired gate with .6521 held-out agreement up to branch order and never compared that gate with both required branch sources. At seed 60 neither parameterized condition registered both target constituents. The earlier solved distractor arm at seed 59 did not recur here. The two source snapshots and timing-driven schedules differ, so this comparison establishes concrete transfer robustness and sensitivity of template composition in this sample, with neither difference causally assigned to an individual change. [Focused replication](../../results/v85/acquisition-final/README.md).

| Starting language | Final-core conditional MSE, seeds 59 / 60 |
| --- | ---: |
| Empty | 69.5373 / 61.5895 |
| Concrete | .26975 / .20355 |
| Template | 41.6811 / 71.7984 |
| Template and distractors | 50.5354 / 59.7879 |
| Empty, ordinary schedule | 101.9615 / unrun |
| Template, ordinary schedule | 102.3213 / unrun |
