# RCA v5.5 research report

The results below come from the archived v5.5 study. The maintained benchmark harness runs v5.5 on the same synthetic workloads.

## Result

A single typed semantic index, compact executable retention, and bounded inverse matching replaced the v5 staged optimizer and explicit coordination machinery in the default learner. V5.5 solved all **240/240** fresh held-out objectives. It matched the best baseline on fresh ordered streams and mixed curricula, improved every other suite's exact score, and reduced training CPU on the principal comparisons. Its broad Boolean joins use more peak workspace than the previous implementations.

[Frozen evaluation criteria](archive/RCA_V55_ACCEPTANCE.md) · [Full metrics](../results/v55/summary.csv) · [Per-family results](../results/v55/families.csv) · [Frozen run verification](../results/v55/verification.json) · [Reproduction and executable API](../archive/README.md)

## Matched fresh evaluation

Each cell lists exact held-out goals and total training CPU seconds over the complete suite, with unsuccessful runs included.

| Fresh workload | Original v3 | Persistent v3 | V5 memoized | V5.5 |
|---|---:|---:|---:|---:|
| Standalone | 24/30 · 4.00 s | 24/30 · 4.16 s | 27/30 · 4.10 s | **30/30 · 2.38 s** |
| Ordered streams | 57/60 · 2.68 s | 60/60 · 2.16 s | 59/60 · 2.19 s | **60/60 · 0.37 s** |
| Mixed curricula | 75/105 · 8.36 s | 95/105 · 5.47 s | 105/105 · 6.49 s | **105/105 · 2.02 s** |
| Overlapping Boolean roots | 0/9 · 1.49 s | 0/9 · 1.22 s | 5/9 · 0.80 s | **9/9 · 0.49 s** |
| Overlapping integer roots | 0/9 · 1.97 s | 0/9 · 1.97 s | 1/9 · 1.95 s | **9/9 · 0.44 s** |
| Depth sweep | 18/27 · 2.18 s | 18/27 · 2.22 s | 18/27 · 3.00 s | **27/27 · 1.26 s** |

Fresh seeds were 1009, 1103, and 1201. Historical seeds were 401, 503, and 607. Shared fit, structural scoring, and validation data had 80, 96, and 112 rows. The separately generated and evaluated final sets had 512 rows and a wider input range. All main models were frozen before final evaluation. At every test point only the benchmark harness could access the reference implementation. The core took typed observations and a library. External objectives supplied only final input/output observations.

All four comparators used the same per-task ceilings of 0.52 s for standalone and curricula, 0.32 s for ordered streams, and 0.12, 0.26 and 0.52 s for the depth sweep. Three concurrent roots shared a 0.65 s ceiling. The single-objective v3 engines divided that budget evenly and processed roots sequentially. The depth targets use two to four comparisons and fit the 28-unit bound. A run can exhaust its available search before reaching its CPU ceiling.

At equal fresh accuracy, V5.5 took **5.9× less CPU** than persistent v3 on the ordered streams, and **3.2× less** than v5 memoized on mixed curricula. On the latter, exact solutions per CPU second rose from **16.2 to 51.9**. Native standalone took **1.7× less CPU** than v5 while solving three additional cases. The overlapping integer comparison reached nine solutions in about 22% of v5's CPU time.

On historical inputs, V5.5 solved 27/27 standalone, 60/60 ordered, 105/105 mixed, 18/18 overlapping and 27/27 depth tasks. The v5 recursive baseline reached 24/27, 60/60, 102/105, 9/18 and 22/27. The fresh mixed curriculum table hides no family loss. Each of the ordered, shuffled, missing-prerequisite, hard-first and misleading orders scored 21/21. Fresh nested and mixed arithmetic, conditional and sequence tasks all solved. V5.5 solved 9/9 at each depth CPU ceiling. This saturation limits claims about general difficulty scaling.

![Exact solutions versus compute, depth ceilings, and memory trade-offs](../results/v55/learning_and_compute.png)

## Architecture

The three production modules contain 790 source lines, including public serialization, template binding, compilation and inference. The historical v5 path to comparable functionality spans 1,166 lines in four v3 and v5 modules before its v2 representation dependency. V5.5's production entry point imports NumPy and standard-library modules. The benchmark harness imports historical learners for comparison.

- **Executable representation.** Typed immutable expressions carry their description length and structural hash. The same syntax supports literal parameters, template binding, typed subtree replacement, and nested composition. A prepared execution order evaluates distinct subexpressions once per input batch. The portable JSON format stores expressions and library definitions.
- **Learning engine.** A context-local typed index connects retained expressions, lazily evaluated primitive fronts, inverse requirements and candidate verification. Smallest representatives can replace observational aliases in the index while dependent ASTs keep their original immutable operands.
- **Library.** The ordered archive holds independently verified roots and reusable subexpressions with provenance. A bounded retention policy prioritizes existing uses for subexpressions. Each root owns the full immutable DAG needed to execute it. Eviction affects retrieval eligibility. Every context computes fresh signatures.

The central loop reevaluates compatible archived definitions, checks exact inverse matches, and widens candidate generation only for unresolved goals. It tries cheap numeric inverses before building a Boolean gate bank. Then it uses masked conjunction, disjunction, minimum and conditional requirements, and a bounded memoized join for deeper compositions. Verification runs on fit, structural and validation observations. The validated incumbent objective is the mean of structural and validation MAE plus 0.0001 per description unit. Only an exact incumbent on all three partitions updates the archive. An unresolved goal can return an approximate executable incumbent from the bounded fallback.

The indexed exact signals use ordinary operator semantics. For XOR, the required operand signature is the target XOR the fixed operand's signature. Large Boolean dictionaries use vectorized packed joins with lexicographic sorting and exact complementary-key retrieval. Smaller dictionaries use a streaming packed-integer lookup. For addition and subtraction, two deterministic linear projections modulo 2³² preserve complement relations and avoid allocating a full output array for each virtual recipe. A projection match proposes a syntax tree. The engine checks its full outputs in all three splits, including fit, before marking it solved. Masks and feasibility checks eliminate impossible candidates before full verification.

| Earlier mechanism | Decision and evidence |
|---|---|
| V3 typed DSL, inverse semantics, masked searches and independent verification | Kept the semantics in a standalone representation and a single directed pipeline. |
| Separate v3 search followed by v5 construction under a reserved fraction of CPU | Merged into one scoped bank with cheap inverse matching before wider construction. The matched staged-order ablation tests doing the costly work first. |
| V5 recursive recipe memo and persistent definitions | Kept and simplified. A recipe stores operand indices until a signature hit. Learned syntax persists across independent contexts. |
| Blackboard routes, subscriptions and scheduling | Excluded. V5's memoized control matched the board with much lower multi-objective CPU and state, and v5.5 reaches broader exactness through direct matching. |
| Duplicate builders, per-hole failure caches and repeated full-array pair execution | Excluded from the default. Batched primitive evaluation, compact signatures, incremental lookup, and coarse-grained phase accounting replace those paths. |
| Exploratory populations, diversity bookkeeping and learned scheduling | Excluded following v5's negative allocation ablations. |
| Parameterized abstraction induction | Kept out of default learning following v5's additional CPU and weaker score. The language supports explicit parameter binding and the archive supports executable reuse. There is no automatic abstraction pass in this release. |

## Ablations and resource trade-offs

All rows below use the historical panel. Entries list exact count and seconds. The ablations intentionally hold fixed the CPU ceilings and the examples.

| Configuration | Standalone /27 | Mixed /105 | Overlap /18 | Depth /27 |
|---|---:|---:|---:|---:|
| Default | 27 · 2.43 | 105 · 1.89 | 18 · 1.03 | 27 · 1.22 |
| Staged candidate order | 27 · 2.17 | 105 · 2.18 | 18 · 1.08 | 27 · 1.20 |
| First-arrival representative | 27 · 2.38 | 102 · 2.01 | 18 · 1.20 | 27 · 1.16 |
| Two structurally distinct aliases | 27 · 2.44 | 105 · 2.03 | 18 · 1.29 | 27 · 1.16 |
| Two aliases with eight extra observations | 27 · 2.64 | 105 · 2.53 | 18 · 1.20 | 27 · 1.35 |
| Full-array pair computation | 25 · 2.81 | 105 · 2.44 | 17 · 2.10 | 25 · 1.36 |
| Reset library before each task | 27 · 2.35 | 105 · 2.94 | 18 · 1.03 | 27 · 1.08 |
| Reexecute shared expressions per candidate | 27 · 2.41 | 105 · 1.67 | 18 · 1.17 | 27 · 1.15 |
| Two definitions and 2 MiB workspace | 19 · 0.89 | 94 · 2.39 | 6 · 0.56 | 24 · 0.57 |

The unified order helped mixed streams, while staged order ran faster on this standalone timing sample. The benefit of a particular order or cross-candidate execution memo remains workload-dependent. The latter memo is useful when alternatives share an older expression, and its net gain remains unestablished. Shared evaluation of a single deployed DAG is separate. Resetting cost 1.56× more CPU in the mixed panel at equal exactness. The memory-limited run finished some suites earlier with lower predictive quality.

The first-arrival policy lost three historical mixed tasks. The one-smallest policy recovered them. Two alternatives, whether based on structural diversity or cheap scoring-side checks, did not improve historical held-out exactness over the default. They charged more CPU on the mixed and overlapping workloads. Finite observational aliasing remains a source of false equivalence. Ties among same-size representatives can still mask a useful dependency.

Keeping the default workspace and reducing archive capacity to two preserved every exact result and raised mixed-curriculum CPU from 1.89 s to 2.35 s. Reducing workspace alone to 2 MiB scored 19/27 standalone, 96/105 mixed, 6/18 concurrent and 24/27 depth. Thus most of the quality loss from the combined constraint came from shrinking the working join index. With the default, maximum observed archive use on fresh mixed tasks was 21 definitions and 197 summed description units.

The GF(2) control built an echelon basis over the same Boolean dictionary. It took about 1.2–2.4 ms once the dictionary was built, which took 3.1–4.6 ms. Its rank was 80 in each diagnostic, but only two of six recovered combinations were compact enough to deploy. The other four required 36–47 Boolean operands, well beyond the 28-unit bound. Bounded pair matching solved all six under independent training-side verification. This comparison separates quickly fitting any linear combination from discovering a compact generalizing program.

[Profile of the algebraic control](../results/v55/profiles/algebra.json) · [All historical ablations](../results/v55/summary.csv)

## Acquired executable reuse

Each hard-first training-side trace began with an empty archive. The learner found a four-component program by matching composed signatures and retained an 11-unit compound within it. The next external task changed both the target and the observations. For example, on seed 503 the newly useful compound was:

```python
B = (read(0) < read(3)) ^ (read(4) < read(1))
client3 = (read(6) < read(7)) ^ B
```

The donor and client fitting contexts were `a1441d2c494f3bbc` and `872043f26cf0ba6e`. Each model was independently verified during learning and solved its held-out task. The archive stored the executable AST for `B`, which was then evaluated on the client's inputs.

A targeted replay ran three donor/client pairs five times under all three matched conditions, with execution order rotated. All arms solved **15/15** client attempts within the 0.12 s ceiling. Median learning CPU was **0.217 ms** with the shared compound, **4.599 ms** after withholding its standalone retrieval entry, and **11.031 ms** from an empty archive. The donor AST remained executable in the removal condition. Individual intact timings ranged from 0.201 to 0.326 ms and removal from 3.808 to 6.731 ms. This measures a **21×** median speedup on the selected transfer cases. The repetitions measure timing variation on three distinct tasks.

[Executable witness and learned definitions](../results/v55/transfer/witnesses.json) · [Transfer removal results](../results/v55/transfer/test.json)

## CPU, memory and inference profile

The uninstrumented fresh cumulative training wall times for v5 and v5.5 were 6.51 s and 2.02 s for mixed curricula, close to their measured CPU totals. The imports were measured separately in seven fresh processes per engine. Median import CPU was 105 ms for v3, 97 ms for persistent v3, 118 ms for v5, and 87 ms for v5.5. V5.5's range was 74–94 ms, and full median process startup was 134 ms versus 161 ms for v5. Short standalone jobs therefore have a material startup component. An already-running process amortizes that cost over the stream.

A paired diagnostic instrumented one Boolean and one integer concurrent group with relaxed timing. It attributes time to Python functions independently of the uninstrumented speed results. The inherited integer control spent 4.91 instrumented seconds in recursive matching including its callees, of which 3.87 s was requirement derivation. Its candidate frontier executed tens of thousands of full-array operations. V5.5's projected integer join spent 1.82 instrumented seconds inclusive and closed all three roots. The new bottleneck remains scanning and probing virtual numeric recipe pairs. In the Boolean diagnostic the inherited constructor generated 27,007 virtual recipes and took 0.393 instrumented seconds inside the recipe generator. V5.5's bulk packed join took 0.163 seconds inclusive and closed the same three roots. Instrumented readings are inflated and inclusive times overlap. The uninstrumented benchmark table is the speed comparison.

The fresh mixed panel's maximum indexed payload estimate was **2.97 MiB** for V5.5 versus **4.14 MiB** for v5. Per-group peak estimates reached **6.45 MiB** on fresh overlapping Boolean roots and **4.77 MiB** on the corresponding integer roots. V5's respective peaks were 5.14 and 5.82 MiB. The largest V5.5 standalone Boolean join reached **23.86 MiB**, against **5.41 MiB** for v5. Process high-water RSS was **172.3 MiB** for V5.5 versus **158.9 MiB** for v5 across the fresh panels. Workspace limits use conservative indexed-payload accounting. The process also holds library objects, NumPy buffers, modules and interpreter state. The RSS is a per-process high-water mark and can carry forward across suites.

On fresh mixed programs, median inference was **13.95 µs per example** for a one-row call, **0.477 µs** at batch size 32 and **0.036 µs** at 512. Corresponding v5 times were **17.93**, **0.555**, and **0.043 µs**. Median program description size was 17 units for both. Fresh standalone inference was slower for V5.5 at these batch sizes as it solved additional larger programs. Inference measurements compile each program once, then take medians over repeated batch calls. Source hashes, phase totals, candidate counts, CPU time to verified checkpoints and wall times are recorded in the artifacts.

[Repeated startup measurements](../results/v55/profiles/startup.json) · [Function-level profiles](../results/v55/profiles/instrumented.json) · [Phase and candidate totals](../results/v55/profiles/phase_totals.json)

## Limitations and next research

The fresh suite saturates at 240 exact goals. It demonstrates regression coverage at the tested type and complexity bounds. Broader generalization and performance outside these grammars remain open. Full-width Boolean performance came with a substantial workspace cost. V5.5 has bounded two-child matching and masked single-level constructions. Longer compositions, multiple interacting conditional edits, and larger observation scopes remain possible failure modes. The legacy noisy-statistics path passed a separate run of 45 frozen evaluations at three noise levels. Statistical learning was kept outside the V5.5 core.

The next benchmark should hold the representation bound fixed while increasing input width, concurrent root count, and nonunique constraints. The strongest CPU opportunity is a small-footprint join that preserves full-width Boolean accuracy without requiring a dense pair buffer. Revisit library eviction and bounded alternative representatives on fresh cases that expose systematic observational aliasing. Keep parameterized induction separate until it earns CPU or description-size savings over direct executable retention.

[Legacy noisy-statistics compatibility results](../results/v55/legacy-statistical/test.json)
