# RCA method

Canonical implementation is [`v9_py/src`](../v9_py/src/). This reference uses
Python-like pseudocode to explain the ordering and ownership of operations.
Use the [Python API and task runners](../v9_py/README.md) to execute RCA.

- [Meta-learner algorithm](#1-meta-learner-algorithm)
- [Available plugin modules](#2-available-plugin-modules)

## 1. Meta-learner algorithm

### Inputs and state

Task declares input, target and output types, separate fitting and verification
observations, primitive plugins, an objective, a cost model, an initial program,
a budget, optional acceptance constraints, and optional inherited language.
A partition has an identity and an ordered selection of row identities. Keep
observations, literal payloads, and semantic declarations immutable during a run.

**P** is the current executable program, its revision, verification rank, feasibility
and established constraints. **L** is the stable definition and type catalog with a
subset of acquired definitions available for construction. **E** contains discoveries,
observed behavior, local requirements, assessments and verified witnesses.
The run also owns a typed frontier, pending dependencies, investigation streams,
a verification queue, and an agenda with per-opportunity service history.

`Input`, `Value`, `Slot`, and `Application` form the shared typed syntax for programs and
hypotheses. Each definition distinguishes operand positions from parameter
positions. A hypothesis may be incomplete and may name a program occurrence.
Binding respects type, role, domain, repeated slots and nested schema scopes.
Definition IDs remain resolvable when their construction availability changes.
Structural identity uses declared literal keys and definition IDs. Observed
agreement can index computations without collapsing distinct structures.

### Outer loop

```python
def learn(task, policies, telemetry):
    start_wall_cpu_and_service_budget()
    state = initialize(task)
    while budget.available() and not policies.should_stop(state, task):
        agenda.refresh(chain(verification_offers(state), investigation_offers(state)))
        discard_streams_for_withdrawn_offers()
        opportunity = policies.select_investigation(state, task, agenda.eligible())
        if opportunity is None or not budget.available():
            break

        events = advance_applicable_work(opportunity)
        assessments = []
        for event in bounded_service(events):
            retain_closed_structures_and_record_evidence(event)
            if event.proposes_program_edit() and opportunity.is_discovery():
                enqueue_for_verification(event, origin=opportunity)
            elif opportunity.is_verification() or event.proposes_definition():
                assessments.extend(verify(event))
            if not policies.continue_investigation(opportunity, state, task, assessments):
                break
        develop(state, assessments)
        record_service_once(opportunity)
    return state
```

Initialization validates the incumbent and nonempty aligned partitions, assembles
the language, selects retained knowledge, and seeds the frontier with the input
and incumbent subexpressions. It chooses eligible inherited concrete trials.
Within the budget, it observes the incumbent on fit and verification, ranks it on
verification, and checks acceptance constraints. A fresh run owns fresh agenda,
queue, caches and cursors. The budget checks wall time, process CPU and completed
services. Mathematical work per event also informs scheduling. The numerical
payload cache has a separate byte allowance. Clock checks are cooperative.

Default stopping requires a feasible incumbent, an objective that declares its
current rank satisfactory, and all declared acceptance constraints established.
Budget exhaustion or no selected work returns the current state, including its
last committed program. Telemetry observes progress, resource use and outcomes
when enabled.

### Investigation selection and service

- Systematic construction rotates primitive definitions. Enumerate the newly
  available Cartesian operand tuples from typed buckets, with parameter slots
  in fitted positions. A recipe retains its cursor as the buckets grow. Interleave
  new tuples with unfinished completions. Construction can retain an intermediate
  of another type without attaching it as a program edit.
- Offer directed work at the root and typed operand occurrences. A parameter
  position is handled by its enclosing computation's completion. Snapshot
  propose/join methods and typed replacement seeds can serve a local requirement.
  Live on_evidence consumers use chronological typed bank slices. Give each
  consumer its own readiness and revision. An active pass can see newly published
  operands, and relevant growth can reopen exhausted work.
- An eligible propose_batch callback gets fresh incumbent-relative requests.
  Root proposals and round-robin contextual batches have their own offers.
  A plugin can preflight applicability and request the objective's fitting pilot.
  Unresolved nominations from a pilot batch are completed on the selected fitting
  scope for the site.
- Preparation may publish whole tiles of aligned fitting behaviors. Check
  structure, scope and row count before publishing a tile. Ordinary publication
  then retains these structures as ingredients.
- Reconstruction targets the observed behavior of an existing application with
  an objective-provided discrepancy requirement. Use the same replacement and
  completion machinery. A local discrepancy-and-cost rank at least as good as
  the region's rank permits nomination. Full verification uses the original
  objective.
- Other offers resume deferred bindings, retrieve retained knowledge, propose
  abstractions from new witness coverage, or verify queued edits.

Offers carry stable keys and revisions. They keep independent service histories.
Validity of an unfinished stream depends on the work it performs. For instance,
root construction can survive an incumbent revision, while contextual work may
depend on the surrounding program, target, observation source or language.
Withdrawal removes the live stream, and a changed offer revision can reopen
exhausted work.

The default scheduler computes the next decision index from the most recently
served eligible opportunity. It can give overdue promising verification an early
turn when its mean service cost is competitive. Then it reserves ordinary work
at even indices, verification at indices congruent to 1 modulo 4, and open
evidence-consumer work at indices congruent to 3 modulo 8. It then gives first
service to unserved work, or maximizes waiting times (1 + normalized verified
benefit per unit of charged work). Normalize by the largest eligible benefit
rate. Ties follow stable offer order. Defaults allow
one event per ordinary service, one queued edit per verification service, and a
mathematical allowance of 64 per capability result.

### Requirement, completion and publication

```python
def resolve(hypothesis, optional_requirement):
    if output_type_is_incompatible(hypothesis, optional_requirement):
        discard_the_attachment_and_local_requirement()
    validate_typed_structure_allowing_slots()
    if slots_remain():
        try_completion_through_an_acquired_schema_expansion()
        try_applicable_declared_fitting()
        enumerate_arguments_at_the_first_declared_enumeration_site()
        if unresolved_dependency_remains_without_progress():
            defer_with_applicable_operand_demands()
    else:
        observe_on_applicable_fitting_scope()
        retain_the_closed_structure()
        if attached_and_permitted():
            emit_program_edit_with_optional_fitting_priority()
```

The root requirement comes from the objective. At a non-root occurrence, the
local loss of a replacement is the fitting loss of the complete program with
that replacement substituted. Cache local requirements by the surrounding
computation with a hole, the fitting source, and the ordered scope. Compose declared
pullbacks when possible and preserve their loss, minimizer or surrogate
guarantees. Use contextual replay or actual substitution when a specialized
requirement is unavailable or unsuitable. Execution is lazy on routed subsets,
including inside acquired schemas. A partial operation may only be defined when
its actual parent routes the appropriate rows to it.

Fitting requests expose fitting rows and applicable fitting evidence. Ordered
prefix refinement is optional. `Definition`-specific fitters may bind parameters,
and candidate hypotheses may request still-missing operands. Acquired-schema
completion recovers bindings from an expansion and checks structural
reconstruction. Deferred work keys include the unresolved demands and context.
It advances through unseen compatible operands and, for a specific operand
demand, can propose or fit parameterized templates with closed operands. Each
demand keeps its own progress. Reject inadmissible or repeated non-progressing
bindings, and keep unsuccessful work in the expenditure.

Interpret capability findings, typed seeds and formed edits with the shared
result iterator. Keep publication order, batch charges and one edit per event.
Retain valid closed terms independently of their fit-side utility or later
commitment. Observed behavior and its payload have separate lifetimes. Evidence
is scoped by source, ordered rows and structure, with additional context keys for
local requirements. Row-local behavior can reuse aligned portions of prior
observations. Evicted numerical payloads can be recomputed from the original
source. Keep fitting indexes separate from verification and external evaluation
data.

### Verify and commit a program edit

At enqueue, deduplicate by current occurrence and replacement structure. Rank
with applicable fitting evidence when available and group edits by context,
scope and requirement identity. Description cost breaks fitting-rank ties.
Within a group, take the best comparable rank except on every fourth turn, when
the oldest edit goes first. If the group’s priority evidence is stale, use FIFO. Among groups,
take the first promising group for the current revision when available,
reserving every fourth verification service for the first ready group. A group
with remaining candidates goes to the back of the ready order.
On dequeue, rebase stale root edits and stale local edits whose occurrence is
still structurally unchanged or whose fitting priority evidence still applies. Deduplicate again after rebasing.

```python
def verify_program_edit(edit):
    candidate = substitute(current_program, edit.path, edit.replacement)
    if staged_comparison_is_applicable(candidate):
        for block in ordered_verification_blocks():
            measure(candidate, block)
            if comparison_contract_proves_no_rank_improvement():
                return rejected
    candidate_on_full_verification = observe_or_reassemble(candidate, verification)
    rank = objective.rank(
        objective.loss(candidate_on_full_verification, verification_targets),
        costs.description(candidate), costs.execution(candidate, verification),
    )
    feasible, established = check_declared_constraints(candidate)
    return assessment(candidate, rank, feasible, established)
```

Block verification requires an enabled observation width, a comparison
contract, concatenatable outputs, a feasible incumbent and row-local
execution. Survivors receive a full assessment. Fitting priority and partial
verification cannot authorize commitment. A program assessment must satisfy
mandatory constraints and preserve all already established constraints.
Select the best valid assessment. Commit only when the assessment refers to
the current revision, verification scope, and incumbent rank and improves
`(not feasible, rank)` lexicographically. Increment the revision, reconsider affected requirements and
queued edits, and retain verified witnesses and useful concrete syntax.
Attribute gain to the originating investigation when verification was scheduled
separately. Canonical task runners evaluate external held-out rows or MNIST
validation and official test rows separately from learning.

### Abstract and retrieve

Group verified witnesses by typed root, argument shape and repeated argument
patterns. Generalize shared structure into typed slots, preserving repeated
bindings. A plugin may propose a related schema with a declared parameter
relation. Deduplicate schema identity and bounded support. Validate each schema
by instantiating every witness binding and checking exact structural recovery.
For distinct witnesses, sum description savings of the bound instances and
subtract the extra definition description charge once.

Store validated support. Admit a new definition for positive compression with
adequate witness support, or under the provisional policy for independently
supported structure. The default provisional rule needs at least three
origins and either a declared relation or constrained schema structure supported
across at least three tasks. Acquisition does not require a separate predictive
improvement. A definition's mathematical validity and its observed contribution
to subsequent programs are separate.

Retain a bounded set of acquired definitions for new construction. Rank proven
definitions by credited improvements per spent work and give compatible trials
room to run. Dormant catalog entries can become available on later tasks.
Retrieval can replay a validated witness at its matching occurrence, enumerate
ordinary typed recipes restricted to an acquired definition, or test a retained
concrete computation on the new fitting rows. The same verification and
commitment pipeline applies to any resulting edit.

The [workflow](../v9_py/src/workflow.py) implements the loop and resolution.
See [policies](../v9_py/src/policies.py) and [agenda and budgets](../v9_py/src/scheduler.py)
for allocation, [computation](../v9_py/src/computation.py) for execution and pullbacks,
and [language](../v9_py/src/language.py) for catalog and retention behavior.

## 2. Available plugin modules

### Plugin contract

A task selects `PrimitivePlugin` instances and an `Objective` through the
[plugin contracts](../v9_py/src/plugins.py). `TypeDefinition` owns
literal and row semantics, including optional signatures and payload accounting.
`Definition` supplies typed execute/schema semantics and optional admissibility,
enumeration, pullback, preparation, proposal, join, completion and generalization
methods. `CapabilityRequest` exposes bounded, scoped fit-side data and computation
operations. Plugins return findings. The meta learner controls service allocation,
verification, commitment and admission. A task supplies a `CostModel` for program
and definition description charges and deployed execution costs.

### Computational primitives

| Module | Type, operations, and learning capabilities |
| --- | --- |
| [`boolean.py`](../v9_py/src/primitives/boolean.py) | Boolean literals and rows, not, conjunction (both), disjunction (either), and XOR. Derive Boolean losses from logical or conditional context. Use packed behavior signatures, loss-ranked complements, masked logical matching, XOR partners and pair joins. Retain structural alternatives in the bank. |
| [`integer.py`](../v9_py/src/primitives/integer.py) | Signed int32 rows and literals. Supply wrapping addition, subtraction and absolute difference, minimum, less-than and lazy selection. Prepare literals and vectorized pairs of scalar reads. Use inverse/additive matching, indexed pair recipes, and a packed routed join that matches branches on active rows. |
| [`sequence.py`](../v9_py/src/primitives/sequence.py) | sequence(width) supplies fixed-width int32 row vectors with indexed reads, window sums, zero-filled shifts, addition and subtraction. Enumerate legal index/window bindings and a finite shift proposal set. Prepare all input coordinate reads and eligible elementary scalar pairs. Use shared arithmetic matching for sequence terms. |
| [`real.py`](../v9_py/src/primitives/real.py) | Finite real rows, multiplication and affine terms. The optional `real_addition` supplies additive pullback, additive completion and pair proposals. `real_choice` supplies lazy Boolean-routed real selection. Complete affine and jointly linear coefficient bindings by the requirement's fitting method. A generalizer can propose a parameter relation for a common affine offset. |
| [`product.py`](../v9_py/src/primitives/product.py) | product(*components) packs aligned component batches using component-owned operations. A compatible objective can supply local component requirements through a pullback. The adapter can also declare independent component acceptance constraints. |
| [`image.py`](../v9_py/src/primitives/image.py) | Supply 28-by-28 uint8 image rows, bounded pixel coordinates and pixel reads. The optional rectangle plugin supplies valid bounds and rectangular sums. Directed coordinate and rectangle generators feed score feature proposals. |
| [`scores.py`](../v9_py/src/primitives/scores.py) | Supply ten-class score constants, quantile bins, score-table lookup with a fallback, score addition, and optional rectangle bins. Screen bounded pixel or rectangle batches by fitting loss. Keep up to three supported feature nominations per batch, optionally using a deterministic pilot of up to 512 rows. Refit nominated corrections on their selected fitting scope. Supports optional contextual corrections and lookup-key docking. |
| [`matching.py`](../v9_py/src/primitives/matching.py) | Shared support for primitive plugins. Build scoped raw behavior indexes, inverse and additive matches, pair codes and batched joins. Execute lazy conditionals on routed row subsets. The module is a helper, with no separate PrimitivePlugin registration. |

### Objectives and comparison

| Module | Type, operations, and learning capabilities |
| --- | --- |
| [`exact_boolean.py`](../v9_py/src/objectives/exact_boolean.py) | `ExactBoolean` uses per-row Boolean mismatch. Rank by `(any_mismatch, mismatch_fraction + 0.0001 * description + execution)`. Satisfaction requires zero mismatches. Supply a Boolean discrepancy requirement for reconstruction. |
| [`exact_match.py`](../v9_py/src/objectives/exact_match.py) | `ExactMatch` takes a declared type and aligned nonnegative row loss. Bundled helpers include Boolean mismatch, widened integer absolute differences and component-averaged product loss. Prioritize zero loss on every row, then rank the mean or verification-weighted loss plus the configured description weight and execution cost. Supply reconstruction and component requirements where applicable. |
| [`squared_error.py`](../v9_py/src/objectives/squared_error.py) | SquaredError(target_mse) ranks `(mean squared error, description + execution)` and declares satisfaction at the configured error threshold. Supply reconstruction and shifted requirements, centered scalar affine fitting, and joint linear least squares for declared coefficients. |
| [`categorical.py`](../v9_py/src/objectives/categorical.py) | Categorical provides stable cross-entropy on ten-class logits, smoothed initial class priors, fitting-pilot selection and grouped Newton corrections. Sum target-minus-probability residuals and diagonal curvature by key. Divide by curvature plus damping, clip and shrink, center across classes, and zero under-supported groups. Rank `(mean cross-entropy, description + execution)`. The objective declares no satisfaction threshold. |
| [`comparison.py`](../v9_py/src/objectives/comparison.py) | Shared objective helper. For declared monotone ranks on nonnegative row losses, fill unobserved rows with zero to bound the best attainable rank. Reject when that bound cannot improve on the incumbent. Also supply fitting-side ranks with zero description and execution charges. |
