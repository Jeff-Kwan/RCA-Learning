# RCA v5 research report

## Results

RCA acquired a reusable intermediate from a difficult task and used it on independently sampled future tasks. Removing that compound from the library increased the later learning cost about 22-fold in the targeted replay. The simpler memoized recursive learner matched the persistent blackboard at **102/105** held-out solutions. With concurrent Boolean objectives it reached the same score with **36% less CPU** and about **70% less indexed payload memory**. The results support retaining executable capabilities and extending the directed synthesizer.

All scores below refer to exact agreement on every final held-out example. Each task had 80 fitting, 96 structural-scoring, 112 validation, and 512 final observations. The independently generated final inputs span integers from −48 to 48, versus approximately −12 to 12 during learning. Seeds were 401, 503 and 607. The learners saw only input/output pairs for external tasks. Reference programs generated those pairs and were available to the offline evaluator. The training and final-evaluation commands ran separately, and the evaluator checked frozen source and model hashes before drawing final examples.

[Run instructions](RCA_V5_README.md) · [Metrics and profiling CSV](../../results/v5/summary.csv) · [Run verification](../../results/v5/verification.json)

## A · Persistent v3

| Method | Standalone exact | Mean CPU per 9 tasks | Ordered-stream exact | Mean CPU per 20 tasks | Four-way parity in stream |
|---|---:|---:|---:|---:|---:|
| Reset v3 | 21/27 | 1.068 s | 57/60 | 0.898 s | 0/3 |
| Persistent v3 | 21/27 | 1.125 s | 60/60 | 0.778 s | 3/3 |
| V4 hybrid | 11/27 | 3.089 s | 58/60 | 0.477 s | 3/3 |

The empty library delegates to the original v3 optimizer, including indexed semantic retrieval, masked constraints and bounded recursive construction. The standalone runs chose identical ASTs for original and persistent v3. The cumulative stream offered related tasks in a fixed order with fresh input contexts for each task. Persistence beat resets on exact solutions and cumulative CPU. V4 remained fastest on this particular stream and missed two tasks. Persistent v3 retained at most 26 definitions and 180 description units across these streams. Nine of its 60 final programs contained an exact structural reuse from a prior task.

## B · Does a blackboard help when goals overlap?

Every run began with three simultaneously open goals in one input context. Both controls built a shared v3 semantic bank and saw the same bounded typed recipe order, capped at 40,000 candidates and 0.65 CPU seconds per group. Ordinary recursive lookup memoized the executable recipes shared across roots. The blackboard indexed pending obligations and notified the subscribers when a candidate arrived. Each matched deterministic pair received the same structural and validation checks.

| Goal family | Memoized recursive exact | Blackboard exact | Mean CPU, recursive / board | Mean indexed payload, recursive / board |
|---|---:|---:|---:|---:|
| Boolean | 8/9 | 8/9 | 0.258 / 0.401 s | 4.67 / 15.84 MiB |
| Integer | 1/9 | 1/9 | 0.650 / 0.653 s | 6.53 / 34.45 MiB |

The board identified 1,292 cross-root duplicate Boolean subscriptions and 2,910 integer subscriptions. Each route retained its parent and fixed operand. Both Boolean arms constructed identical candidate counts in all three paired seeds. The integer board reached fewer candidates before its CPU deadline. Subscriber aggregation provided observable sharing, and the recursive control already shared the expensive constructed signatures. On Boolean runs, combined construction and coordination consumed 0.700 s across all recursive groups and 1.120 s on the board. Verification consumed about 3 ms in either arm. The payload estimates cover live semantic-index and pending-route records. Logged process RSS also includes imports, allocator overhead, and high-water marks carried over between arms in the same process.

A CPU-instrumented replay held the Boolean frontier at 27,007 recipes and closed all three roots in both arms. Recipe-generation time was nearly equal (0.492 versus 0.499 s inclusive). Recursive matching took 0.437 s including its callees. Blackboard notification took 1.150 s inclusive, of which 0.425 s was route registration. Profiler overhead inflates these absolute readings. The uninstrumented table is the timing comparison.

[Batch training records](../../results/v5/batch_final/trained.json) · [Held-out batch results](../../results/v5/batch_final/test.json) · [Instrumented CPU profile](../../results/v5/cpu_profile.json)

## C · Can hard tasks create their own prerequisites?

Each cell below contains held-out exact tasks out of 21. Each policy got up to 0.52 CPU seconds per task. The recursive and blackboard arms also had the same 40,000 typed-recipe ceiling. They used an identical first-stage v3 budget and the same broader frontier afterwards. Resetting the board isolates persistence within the new search policy.

| External task order | Reset v3 | Persistent v3 | V4 | Recursive | Reset board | Persistent board | Board + exploration |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordered | 15 | 21 | 18 | 21 | 21 | 21 | 21 |
| Shuffled | 15 | 15 | 8 | 18 | 21 | 18 | 18 |
| Missing prerequisites | 15 | 18 | 7 | 21 | 21 | 21 | 21 |
| Hard task first | 15 | 18 | 10 | 21 | 21 | 21 | 21 |
| Misleading earlier tasks | 15 | 18 | 6 | 21 | 21 | 21 | 21 |
| **Total** | **75** | **90** | **49** | **102** | **105** | **102** | **102** |
| Total CPU | 8.93 s | 6.47 s | 31.57 s | 8.05 s | 14.38 s | 8.08 s | 8.76 s |
| Exact tasks per CPU second | 8.40 | 13.92 | 1.55 | 12.67 | 7.30 | 12.63 | 11.64 |

Resetting v3 solved none of the 15 four-way tasks. Persistent v3 and v4 each solved the three with ordered prerequisites. Both persistent v5 coordinators solved 14/15, including all three hard-first and all three missing-prerequisite runs. The reset board solved 15/15 at higher CPU cost. In the mixed suite the persistent board solved 15/15 conditional, 15/15 sequence, 3/3 nested arithmetic and 3/3 comparison conjunction instances. Several of those families were already accessible to inherited v3. Experiment B's integer failures expose the limited coverage of the new frontier beyond parity.

The persistent board's mean held-out exact-row accuracy was 98.52% and its mean task MAE was 0.0148. Its median exported program contained 17 description units and ran at 0.085 µs per example in 512-row NumPy batches. It reused an exact retained subtree in 53 of 105 tasks, and its largest live library held 23 definitions and 200 summed description units. Median DAG cost, wall time, observed RSS, and task-level measures are in the CSV. MAE in the CSV omits cases without an executable program, while accuracy assigns those cases zero. The C process high-water RSS was about 175.5 MiB.

The board logged 303,325 published routes, 18 attempts after an output signature matched, 11 size-compatible completions, and 303,307 unresolved routes discarded at scope end. Inherited v3 and fast retrieval resolved many tasks before these routes were needed. The board spent 2.471 s in its combined construction and coordination phase and 0.004 s in matched-candidate verification. Its end-to-end wall time was 8.13 s. The matched recursive arm spent 1.932 s in the corresponding combined phase. For the single-goal stream the end-to-end totals were almost equal. These uninstrumented figures combine queue bookkeeping with recipe construction. The board also made 912 library reevaluations and spent 0.081 s in its warm path. Its v3 bank phase used 3.237 s and its semantic index accounted for 0.685 s across the runs. These phase counters can overlap.

![Cumulative learning, library complexity and multi-goal memory](../../results/v5/learning_curves.png)

The two v5 persistence curves lie on top of each other in the hard-first library-size panel.

### A derived capability that survived a context change

Seed 503 presented four-way parity as the first external task. Its bank and inherited inverse search returned no independently verified solution. At recipe tick 22,008 the blackboard published a requirement using XOR and a discovered fixed operand A. The required signature was the fitting target XOR A’s fitting output, identified as `0xadc59fb29893c6d08ecc` in fitting scope `a1441d2c494f3bbc`. The learner derived that signature from target observations.

At tick 24,408 a newly composed recipe met the requirement and notified the parent. In the following executable rendition, `read(i)` selects column `i` from each input and comparisons are element-wise.

```python
A = (read(6) < read(7)) ^ (read(2) < read(5))
B = (read(0) < read(3)) ^ (read(4) < read(1))
hard4 = A ^ B
client3 = (read(6) < read(7)) ^ B
```

The parent passed all structural and validation observations and scored 512/512 on its frozen held-out set. The library retained the 11-unit executable `B` through that verified parent. The next external task `client3` had a different target, different samples and fitting scope `872043f26cf0ba6e`. It used `B`, solved in 1.36 ms of CPU in the stream, and also scored 512/512. The following `client4` reused it under another context. The exact resolved child served a future client in two of three seeds. In seed 401 the later client used the acquired route's anchor instead.

To test causality, a separate replay used the same future training contexts and retained the donor's complete AST. It removed only the compound the later fit had used, kept the other archive entries, and ran inherited persistent v3 at each matched ceiling. At 0.10 s all arms solved 3/3. Mean CPU was **2.04 ms intact**, **44.74 ms with the compound removed**, and **63.20 ms with an empty library**. Budgets of 0.26 s and 0.52 s gave the same ordering and exact scores. This intervention measured the value of that registered definition on related tasks selected from training-side reuse traces. It establishes a CPU benefit on the selected cases. The prevalence of such benefits on arbitrary streams remains open.

[Executable programs and final library](../../results/v5/example/programs.json) · [Dependency and reuse trace](../../results/v5/example/dependency_trace.json) · [Removal replay](../../results/v5/retention/test.json)

## Scaling with target difficulty

A clean-start sweep used three additional seeds, ten available input columns at every difficulty, and matching budgets for reset v3 and the memoized recursive extension. All cells below are out of three held-out tasks.

| Number of comparisons under parity | Reset v3 at 0.22 s | Recursive at 0.22 s | Reset v3 at 0.52 s | Recursive at 0.52 s |
|---|---:|---:|---:|---:|
| 2 | 3 | 3 | 3 | 3 |
| 3 | 3 | 3 | 3 | 3 |
| 4 | 0 | 0 | 0 | 2 |
| 5 | 0 | 0 | 0 | 0 |

The longer budget helped on four-way parity even when the extra input columns increased the construction space. The direct five-way target uses 29 description units, above the 28-unit limit. The cold two-child frontier is shallower still. The five-way failure probes the architectural ceiling and should be interpreted in that context.

[Difficulty and CPU scaling curves](../../results/v5/depth_scaling.png) · [Held-out sweep results](../../results/v5/depth/test.json)

## Negative transfer, archive size, and scheduling

All three persistent v5 policies missed the same three shuffled tasks on seed 503: `hard4`, `base3`, and `client4`. The reset board solved all three. The persistent optimizer replays definitions before size-ordered enumeration. Its one-representative semantic index can keep a larger early expression and reject a shorter fit-equivalent expression before the shorter one can enter bounded composition. In a targeted replay of shuffled `base3`, switching only the deduplication policy so a shorter expression could replace the first arrival recovered seed 503. The first-arrival policy solved 2/3 and the size-aware and empty arms both solved 3/3. That isolates an aliasing failure for one task. The four-way and later-client failures remain open. A fit signature can alias different functions even at equal description length.

On hard-first streams an archive limited to two definitions still solved 21/21, taking 2.57 CPU seconds over the three seeds versus 1.37 s for the 96-cap arm. This small scaling check supports selective retention up to the observed live occupancy. It leaves larger archives untested. A separate 20-task-stream ablation added inherited relational-template proposals to executable definitions. Definitions alone solved 58/60 in 3.19 CPU seconds. Template proposals solved 57/60 in 5.17 s, including 0.059 s for induction and proposal work. That arm tried induced bindings before running the inherited search. The cost therefore includes downstream search effects of those early proposals. Any specialization benefit remains unverified.

Experiment D kept the construction mechanisms fixed. All policies solved 42/42 across the hard-first and missing-prerequisite streams. Occasional target-independent pair constructions and a fixed priority heuristic were separate ablations.

| Policy | Total CPU | Measured exploration CPU |
|---|---:|---:|
| Fixed directed order | 4.36 s | 0.000 s |
| Fixed order + 0.04 exploration probability | 4.78 s | 0.184 s |
| Fixed order + 0.12 exploration probability | 5.19 s | 0.550 s |
| Cost-priority order + 0.04 probability | 4.82 s | 0.182 s |

No improvement emerged from variation or the tested cost heuristic. The project deferred Experiment E, including noisy multi-site fitting and conventional statistical baselines. At these budgets the extra coordination layer had yet to produce a measurable advantage over ordinary recursion on the deterministic substrate.

## Architecture and learning signal

At each external task the state consists of an incumbent typed AST, an executable library, a fresh fitting context and a set of active construction routes. The library stores independently verified parent programs and their subexpressions. Each definition has executable syntax, output type derivable from syntax, size, and provenance. Input signatures are reevaluated in each new context. An acquired subexpression's evidence is its contribution to a verified parent. Final evaluation gives additional evidence for deployed compositions.

V3's inherited front end starts with its existing type- and size-bounded vocabulary, observational deduplication, masked requirements, indexed retrieval, and inverse rules. With a nonempty library, it tests retained terms and direct compositions on current observations and then proceeds with the inherited search. In v5 the front end receives up to the smaller of 56% of the task budget or 0.27 CPU seconds. Both v5 controls spend the remaining budget on the same deterministic typed two-child frontier, with packed Boolean signatures and compact integer or sequence keys. That stage supports XOR and oriented addition and subtraction. More general inverses, conditionals and partial constraints remain in the v3 front end.

For a fixed operand a, a parent route requires both that concrete operand and a matching complementary function b under a rule and side. Each route is a conjunction of these obligations, with alternate anchors, sides, or rules forming a disjunction. The hole is scoped to the current examples and output type. It has at most `U − 1 − C(a)` description units at parent budget U, so it cannot recursively require an equal-sized parent. In this implementation, newly published holes wait on the constructed recipe frontier. The two-child frontier is the depth limit for this scheduler. A context change discards all outstanding routes. Membership in a fitting signature bucket is a search affordance, with independent parent verification required before deployment.

```text
reevaluate archived ASTs and try inherited v3 on the new observations
if no verified exact solution:
    stream finite, type-compatible recipes under the remaining budget
    for every arriving signature and live root:
        memoized control probes the shared index for a compatible earlier child
        blackboard notifies matching routes and publishes new complementary needs
        verify completed candidates against independent structural and validation data
retain the verified incumbent and eligible subexpressions, then clear local requirements
```

The inherited incumbent objective is MAE plus 0.0001 per unfolded description unit. The late coordinator screens proposed edits with an additional 0.00001 per distinct executable AST node as an inference-cost proxy. This compares complete candidate programs under the same observations. A task can return its best approximate validated incumbent if the exact search exhausts capacity. Only fully verified programs update the persistent library. The current objective has no joint library-description penalty. Library cost is bounded by the retention cap and measured separately.

## Prior work and revised hypothesis

- Gamma and the Chemical Abstract Machine motivate matching compatible objects to local transformation rules. AlChemy explores emergent function populations. RCA v5 uses static construction rules and bounded executable AST search. [Gamma](https://www.sciencedirect.com/science/article/pii/016764239090044E) · [Chemical Abstract Machine](https://www.sciencedirect.com/science/article/pii/030439759290185I) · [Algorithmic Chemistry](https://www.santafe.edu/research/results/working-papers/algorithmic-chemistry-a-model-for-functional-self-)
- The shared state here is managed by a single scheduler and scoped subscriptions. Blackboard control and Linda motivated shared records. Propagator networks, Constraint Handling Rules, Rete and assumption-based truth maintenance motivate indexing arrivals, propagating constraint matches, and limiting when a conclusion applies. This prototype uses scoped hash tables and a finite one-hole dependency representation. [Hayes-Roth blackboard control](https://www.sciencedirect.com/science/article/pii/0004370285900633) · [Generative communication in Linda](https://www.cs.tufts.edu/comp/150FP/archive/david-gelernter/generative-linda.pdf) · [Propagator model](https://groups.csail.mit.edu/mac/users/gjs/propagators/) · [Constraint Handling Rules](https://www.sciencedirect.com/science/article/pii/S0743106698100055) · [Rete](https://www.sciencedirect.com/science/article/pii/0004370282900200) · [Assumption-based TMS](https://www.sciencedirect.com/science/article/pii/0004370286900809)
- The exploration arm tested occasional variation using the same typed constructors. It used the v4 result as a reason to keep exploration infrequent and charged the CPU spent on exploratory actions.
- Bidirectional synthesis already combines top-down semantic constraints with bottom-up construction. PowerPlay and learning-progress methods study when to pursue a self-chosen challenge. Peano studies the reuse of higher-level tactics. RCA v5 demonstrates that external demands can induce fitted executable intermediates that transfer to later related tasks. The learner still receives the external objectives and uses fixed allocation rules. [Duet](https://doi.org/10.1145/3434335) · [PowerPlay](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00313/full) · [Learning progress](https://doi.org/10.1111/tops.12196) · [Peano](https://arxiv.org/abs/2211.15864)

The next baseline should be persistent memoized synthesis with a compactness-aware, independently checked representative policy. Test that policy on fresh shuffled streams and measure whether a bounded alternative-representative budget improves both exactness and search cost. Then benchmark deeper and deliberately overlapping integer, sequence, and nonunique-inverse workloads across CPU ceilings. A coordination layer should earn its overhead by saving substantial independent child searches, which these experiments largely shared already through the semantic bank. Treat learned allocation and statistical feature requirements as separate hypotheses once a stronger exact-search substrate demonstrates broader transfer.

The study has three seeds, several repeated task families, a targeted diagnostic selected after observing a failure, and low-dimensional synthetic inputs. Exactness on finite widened test samples is behavioral evidence rather than a proof of symbolic equivalence. Results characterize the tested grammar and frontiers at these budgets.
