# RCA v4 autonomous function archives

**Persistence enabled a result that standalone exploration missed.** On a prescribed sequence from two-way through four-way parity, persistent v4 solved all six four-way cases, including three with new input contexts. The same v4 learner solved none when its archive reset between tasks. On independent tasks, v3 remained stronger than the v4 hybrid, solving 21/27 versus 11/27. The evidence supports carrying forward useful computations through a curriculum. It provides much weaker support for undirected exploration as a way to find those computations on demand.

## Design and experimental controls

The design borrows target-independent variation and occupancy-based retention from quality-diversity search. The archive uses cheap behavioral cells and smaller semantic representatives. It does not implement the full MAP-Elites algorithm. Combining components with little independent utility is related to cooperative coevolution. Indirect communication through the requirement index is analogous to stigmergy. Compatibility between a typed function and a computational requirement is the useful biological analogy. The implementation is an ordinary single-threaded program. [MAP-Elites](https://arxiv.org/abs/1504.04909) · [Cooperative coevolution](https://pubmed.ncbi.nlm.nih.gov/10753229/) · [Stigmergic coordination](https://doi.org/10.1126/science.269.5224.686)

For a task, the state is a structurally scored working program $P$, a bounded archive $L$, and an index $Q$ of unresolved requirements. The archive keys executable definitions by their type and fit behavior. Integer and sequence signatures are fixed-width. Boolean signatures are packed. On an exact inverse match, the candidate output is constructed and independently scored. If a matching component is absent, the requirement stays in the index while its owner remains live. Insertions test pending needs, publish new needs, and remove requirements associated with any evicted expression. Signatures have an explicit input context in the task streams. Persistent definitions are re-executed when the context changes.

The objective is mean prediction loss plus 0.0001 per unfolded description unit and 0.00001 per distinct executed syntax node. The statistical arm uses categorical cross-entropy. Symbolic tasks use mean absolute error. Fitting screens proposals, structural scoring determines which edits replace the working program, and validation picks the saved checkpoint. Test data is evaluated after freezing. The current requirements concern the root output and fixed-operand inverse joins. The working program does not yet recursively publish requirements at arbitrary interior sites.

The central loop has four steps.

1. Enumerate a small target-independent typed bootstrap bank. Reuse previously acquired proposals and live definitions when the profile permits them.
2. Construct a new typed expression by composition or subtree replacement, or attempt a directed partial match. Hybrid profiles allocate about 80% of post-bootstrap scheduling draws to exploration.
3. Offer the expression to the archive, resolve matching requirements, and score complete proposed edits on structural data. Intermediate archive admission is independent of target loss.
4. On a task transition, retain a bounded repertoire, beginning with the selected program and its subexpressions. Optionally learn executable or relational templates from earlier accepted solutions.

Diverse retention samples up to six potential eviction victims, preferring to free a slot in a more populated cell. Cells use type, a compactness tier, and eight observed signs or Boolean outputs. Random retention samples one victim. The exploration machinery is otherwise shared. The archive keeps one smallest representative of an observed signature and can still lose a useful alias or an underrepresented function. Reinforcement, learned schedulers, and recursive self-modification were left outside this implementation. The RCA integration here is persistent executable definitions with expiring semantic messages and independently scored edits, built on the v3 signature and typed-program machinery.

## Experiments A–C — Standalone learning

The main suite used a 0.50-second CPU ceiling, a six-second wall guard, and a 26-unit description ceiling. V4 modes shared an archive capacity of 2,600. The v3 comparator is the unchanged bidirectional implementation with the same vocabulary and time and description ceilings. Its own size-bounded expression bank has different memory accounting. Three historical seeds replay the two recovered v3 tasks. Seeds 149, 211, and 307 generate nine new tasks each. Each fresh task uses 96 fitting, 96 structural, 128 validation, and 512 final examples. Final values range from −48 to 48, versus −12 to 12 in training-side sets. The narrow tracks vary eight of the sixteen positions. The other fresh families include conjunctions, conditional arithmetic, sequence transformations, nested arithmetic, and full-width parity.

| Method | Original replays | Fresh exact solutions | Mean fresh CPU s | Mean fresh wall s |
|---|---:|---:|---:|---:|
| V3 bidirectional | 6 / 6 | 21 / 27 | 0.168 | 0.74 |
| V4 fixed bank + inverse | 6 / 6 | 12 / 27 | 0.140 | 0.62 |
| V4 random retention | 0 / 6 | 3 / 27 | 0.473 | 1.98 |
| V4 diverse retention | 0 / 6 | 2 / 27 | 0.479 | 2.20 |
| V4 random retention + inverse | 6 / 6 | 11 / 27 | 0.336 | 1.61 |
| V4 diverse retention + inverse | 6 / 6 | 11 / 27 | 0.339 | 1.56 |

The hybrids gained little from the particular archive policy. Their original replays were solved during the bootstrap, and their fresh solve totals were equal. V3's bounded recursive construction helped on three-way parity and its direct masked searches helped on conditionals. V4's pending-message design continuously recombined arrivals but spent substantial effort on incompatible intermediates. Fixed-bank v4 solved more fresh cases than the hybrids because it devoted its post-bootstrap steps to directed attempts. All standalone methods failed all six four-way parity cases despite the size limit admitting the 23-unit reference programs.

Removing the size-five bootstrap made both targeted stepping-stone families fail in all six isolated cases per arm. Increasing archive capacity from 256 to 1,200 to 5,200 likewise left both hybrid policies at 0/6 on narrow three- and four-way parity. For diverse hybrid, the mean archive-plus-requirement estimate grew from 1.1 to 3.3 to 14.0 MiB across these settings. The largest archive stopped at about 4,157 members on average. Lower capacities evicted roughly 1,800 entries per task. More storage did not address the low probability of generating a needed combination. On the four-family vocabulary control, the minimal library yielded 6/12 for hybrid and 12/12 for v3. The corresponding standard-vocabulary totals were 7/12 and 12/12.

Single-run process peaks for the same narrow three-way case were 36.8 MiB for v3, 38.4 MiB for fixed-bank v4, 44.3 MiB for diverse exploration, and 45.4 MiB for the hybrid. The hybrid accounted for about 7.8 MB directly in archive containers and arrays and another 0.45 MB in pending requirements. This excludes AST descendants and temporary bootstrap allocations. The whole-suite process peak reached about 51 MiB, which includes interpreter overhead and earlier runs. Inference on exact fresh solutions averaged roughly 0.07 microseconds per example for hybrid at batch size 512, with about ten unfolded units per selected program. This timing measures the small NumPy DSL on these synthetic cases.

[Synthesis comparison](../../results/v4/synthesis_comparison.pdf) · [Per-run compute, memory, and accuracy](../../results/v4/synthesis.csv)

### A real target-blind stepping stone and a negative control

The prelude used only inputs. No target was exposed to archive construction. Later tests gave the learner an unseen arithmetic or XOR objective; the prelude's CPU time was charged to the same half-second budget as cold search. On seeds 211 and 307, an arithmetic expression created by exploratory composition survived the prelude and appeared as a carried child in a correctly matched edit. On seed 211, its standalone fitting MAE was 14.71 on the newly revealed task. The combined expression's fitting MAE was zero, and the selected program was exact on wider inputs. This is a trace of construction before purpose was known, followed by semantic reuse.

The target-blind archive nevertheless solved only 2/6 cases. Cold search solved 4/6. Neither policy solved most XOR trials. The example establishes that the mechanism can work and that maintaining the archive has a real opportunity cost. [Prelude runs](../../results/v4/prelude/test.json) · [Reusable child traces](../../results/v4/examples/target_blind_reuse.json)

## Experiment D — Persistence changes which problems can be solved

A 20-task stream starts with seven contrast donors, proceeds through related and changed-gap clients and an unrelated minimum, then runs two-, three-, and four-way narrow parity before an unrelated conditional. Each context has three streams. Shared-context tasks can reuse identical training inputs within the same narrow/full domain. The new-context streams redraw the inputs and vary their scale after the donors. The cached arm accepts stored vectors only when its explicit context is unchanged. All arms have the same per-task time allowance. The time table charges task-side data preparation, library transfer, induction, and model search.

| Policy | Shared exact / 60 | Shared CPU s per stream | New exact / 60 | New CPU s per stream |
|---|---:|---:|---:|---:|
| Reset | 51 | 1.23 | 51 | 1.23 |
| Persistent functions | 57 | 0.66 | 57 | 0.68 |
| Persistent, cache same inputs | 57 | 0.68 | 57 | 0.67 |
| Persistent, executable calls | 57 | 0.74 | 57 | 0.73 |
| Persistent, relational proposals | 57 | 0.65 | 57 | 0.64 |
| Persistent, calls and relations | 57 | 0.65 | 57 | 0.65 |

The six additional solves per context were all three- and four-way parity cases. Across both contexts, each persistent arm solved all six four-way cases, and reset solved 0/6. Seed 149 in the new-context stream provides a concrete trace.

| Stage | Compatible children of the accepted XOR | Fit loss | Task CPU |
|---|---|---:|---:|
| Two-way | Two independently generated bootstrap comparisons | 0 | 35 ms |
| Three-way | Carried two-way expression and a newly generated comparison | 0 | 37 ms |
| Four-way | Carried three-way expression and a newly generated comparison | 0 | 39 ms |

The carried three-way program, evaluated alone on the four-way task, had fitting error 43.75%. The new comparison alone had error 56.25%. Their matched composition was exact on final inputs. The successful chain reused a prior solution as a component. It did not have to discover two complementary complex branches simultaneously.

Reusing signatures was less valuable than reusing definitions. The shared-context cache avoided 843 re-executions across its three streams, with essentially unchanged mean carry time of about 31 ms per stream. It produced zero signature hits under changing input contexts, as intended. Duplicate admission, index rebuild, and registration work remained. The unrelated conditional failed across all stream arms. Persistence helped progression but did not provide a general cure for branch-construction failures. [Cumulative CPU and solves](../../results/v4/stream_curves.pdf) · [Stream measurements](../../results/v4/stream/test.json) · [Executable four-way parity](../../results/v4/examples/narrow_parity4.json)

## Experiment E — Execution and construction are distinct

The abstraction arms reuse the v2 anti-unifier on previously solved integer programs. The executable-call arm serializes a matching template and binding after selection, charging the definition and call for standalone deployment. It does not alter proposal order. The relational arm restricts bindings with inferred shared constants, ties, and offsets, then offers valid expanded expressions before carrying or constructing the larger bank. The combined arm does both and executes named calls through the same interpreter.

Abstraction did not add exact solves beyond persistence on this workload. Relational proposals reduced the amount of carry reevaluation and slightly lowered total CPU, from about 0.66 to 0.65 s on shared contexts and 0.68 to 0.64 s on new contexts. The executable-call arm took roughly 0.73–0.74 s including induction and call discovery. The combined arm exported 33 named calls per context across the three streams. The reported standalone named calls averaged 10 description units, including their definition. A direct two-read subtraction uses five units. Any representation saving therefore depends on sharing a definition across clients. There is no measured inference speed advantage from the named call. Changed-gap contrast clients still solved in every arm, with ordinary search available when acquired proposals missed. [Named abstraction example](../../results/v4/examples/relational_call.json)

## Experiment F — Statistical use of the same archive

For a synthetic noisy classification benchmark, a Boolean gate returned by the same ecosystem chooses one of two fitted categorical distributions. Fit labels determine smoothed class counts in each branch. Scoring and validation may reject the corresponding gate-table edit. Directed statistical search publishes matching requests on fourteen projected fitting rows and checks the full fitting and structural loss. The comparators are v2 native entropy growth and validation-selected scikit-learn trees on the same original inputs quantized by fitting-only cuts. They can fit in fewer CPU seconds. The test domain uses a wider range of input values and independent label noise. The seed-specific column permutation keeps feature locations out of the learner.

| Label flip | V4 hybrid CE / accuracy | V4 fixed bank CE / accuracy | V2 entropy CE / accuracy | scikit-learn CE / accuracy |
|---|---:|---:|---:|---:|
| 0% | 0.005 / 100.0% | 0.005 / 100.0% | 0.535 / 76.2% | 0.590 / 74.4% |
| 10% | 0.472 / 82.1% | 0.478 / 81.9% | 0.623 / 69.0% | 0.673 / 66.8% |
| 20% | 0.608 / 69.5% | 0.608 / 69.5% | 0.653 / 64.6% | 0.676 / 62.2% |

At 10% noise the hybrid used 0.330 CPU s, compared with 0.184 s for the fixed bank and 0.027 s for native entropy. Diversity-only search reached 0.623 CE on that setting. Most of the advantage came from directed matching over compositional features and refitting the two distributions. The controls identify an advantage over trees with the given raw input representation. A tree with matching discovered features would be the next stronger comparator. This offers one statistical use of the function archive and independent edit acceptance. It leaves multi-branch statistical optimization and MNIST integration untested. [Statistical comparison](../../results/v4/statistical_curves.pdf) · [Executable probability gate](../../results/v4/examples/noisy_gate.json)

## Revised hypotheses

- **A curriculum currently supplies useful partial computations more reliably than neutral exploration.** Mix reusable subtasks with tasks that do not reveal all prerequisites, and test whether progression still works when only one earlier operand is available.
- **Target-independent retention needs a better notion of compatibility.** Behavioral occupancy yielded no aggregate gain here, and larger archives spent more memory without solving deeper problems. Test bounded pair generation against demand-specific usefulness and explicit type budgets.
- **Preserve the cheap direct learner.** For new tasks, v3 remains the baseline to beat. An economical next step is to attach persistent definitions and event-triggered joins to its bounded constructive search, with the empty-library behavior as the control.
- **Charge library benefits to the mechanism that supplies them.** Reusing program definitions mattered more than caching vectors here. Execution abstractions and search abstractions should retain separate accounting for induction, storage, deployment, and predictive gain.

[Reproduction instructions](RCA_V4_README.md) · [Executable library](../../results/v4/examples/persistent_library.json) · [Evidence and learned examples](../../results/v4/examples)
