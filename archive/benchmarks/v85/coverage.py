"""Measure construction coverage on frozen late-gate and pure-interaction spaces."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v82.baseline_composition import inputs, motifs
from benchmarks.v82.docking_diagnostics import SEEDS, variant, views
from benchmarks.v8.language_transfer import observations
from rca import docking
from rca.approximate import metrics, warmup
from rca.context import LocalRequirement, MIN_ROWS, Move, Site
from rca.frontier import cartesian_at
from rca.native import compile_native, set_operation_costs
from rca.representation import evaluate, from_data, term, to_data

HISTORICAL_PAIR = Path("results/v82/composition_intervention")
GATE_BATCH = 19
GATE_FITS_PER_BATCH = 4
PURE_CASES = ("xor_distractors", "product_distractors")


def pairs(size, *, ordered=True, distinct=True):
    """Use production Cartesian unranking within a frozen finite domain."""
    for rank in range(size * size):
        left, right = cartesian_at(rank, (size, size))
        if (distinct and left == right) or (not ordered and left > right):
            continue
        yield left, right


def gate_replay(arm, task, protocol):
    # The archive supplies availability and the unmodified failed checkpoint.
    # The pair at the end is treated like every other admissible pair.
    seed, condition = arm["seed"], arm["condition"]
    previous = read_json(HISTORICAL_PAIR / "protocol.json")
    source = Path("results/v82/composition")
    assert digest(source / "frozen.json") == previous["primary_frozen_sha256"]
    selected_arm = next(a for a in read_json(source / "frozen.json")["trials"]
                        if a["config"] == ["conditional", seed, condition, True])
    model = source / selected_arm["model"]["path"]
    assert digest(model) == selected_arm["model"]["sha256"]
    root = from_data(read_json(model)["program"])
    operands = tuple(map(from_data, arm["supplied_operands"]))
    derived = tuple(n for n in operands if n.op not in ("at", "read"))
    spec = protocol | {"seed": seed}
    x, y = observations(spec, task, 0)
    rows = np.random.default_rng(np.random.SeedSequence([769, seed])).permutation(len(y))[:512]
    comparative = observations(spec, task, 1)
    target_operands = frozenset(motifs(task))
    branch_sources = frozenset(term("at", i) for i in task["branches"])
    trace, checkpoints = Counter(), []

    start = process_time()
    context = LocalRequirement(Site((), root), root, x[rows], y[rows], compile_native(root).run(x[rows]), "mse")
    selected, best = root, metrics(root, *comparative, "mse")
    features = np.column_stack([context.signature(n).values for n in operands]).astype(float)
    target = context.scalar_target()
    admissible = len(derived) * (len(derived) - 1)
    all_pairs = iter(pairs(len(derived)))
    first_gate, first_branch, first_success = None, None, None
    for offset in range(0, admissible, GATE_BATCH):
        batch, masks = [], []
        for _ in range(min(GATE_BATCH, admissible - offset)):
            i, j = next(all_pairs)
            a, b = derived[i], derived[j]
            trace["gates_screened"] += 1
            target_pair = frozenset((a, b)) == target_operands
            if target_pair:
                trace["exact_pair_screened"] += 1
                first_gate = trace["gates_screened"] if first_gate is None else first_gate
            gate = term("lt", a, b)
            mask = context.signature(gate).values
            if MIN_ROWS <= np.count_nonzero(mask) <= len(mask) - MIN_ROWS:
                batch.append((gate, target_pair))
                masks.append(mask)
            else:
                trace["gates_with_insufficient_pilot_support"] += 1
        if batch:
            yes, no = docking._mask_costs(masks, features, target)
            true_source = yes.argmin(axis=1)
            false_source = no.argmin(axis=1)
            errors = yes[np.arange(len(batch)), true_source] + no[np.arange(len(batch)), false_source]
            trace["separable_branch_scores"] += 2 * len(operands) * len(batch)
            for index in errors.argsort(kind="stable")[:GATE_FITS_PER_BATCH]:
                gate, target_pair = batch[index]
                sources = operands[true_source[index]], operands[false_source[index]]
                correct_sources = target_pair and frozenset(sources) == branch_sources
                if correct_sources:
                    trace["target_gate_with_required_branch_sources"] += 1
                    first_branch = trace["gates_screened"] if first_branch is None else first_branch
                candidate = context.fit(Move("affine_branches", sources, guard=gate, origin="gate-replay"))
                trace["joint_fits_attempted"] += 1
                if candidate is None:
                    continue
                evidence = metrics(candidate, *comparative, "mse")
                trace["comparative_evaluations"] += 1
                if correct_sources:
                    trace["target_pair_and_branches_compared"] += 1
                if evidence["objective"] < best["objective"]:
                    best, selected = evidence, candidate
                    if correct_sources and first_success is None:
                        first_success = trace["gates_screened"]
        if offset in (0, 5 * GATE_BATCH) or offset + GATE_BATCH >= admissible:
            checkpoints.append({"gates": trace["gates_screened"], "cpu_seconds": process_time() - start,
                                "counts": dict(trace), "comparative": best, "program": to_data(selected)})
    return {"seed": seed, "condition": condition, "admissible_gate_sketches": admissible,
            "permanently_excluded_gate_sketches": admissible - trace["gates_screened"],
            "candidate_derived_operands": len(derived), "candidate_raw_reads": len(operands) - len(derived),
            "first_target_pair": first_gate, "first_complete_target_pair_batch_end": first_branch,
            "first_selected_target_pair_batch_end": first_success, "checkpoints": checkpoints,
            "counts": dict(trace), "cpu_seconds": process_time() - start,
            "program": to_data(selected)}


def interaction(case, seed, prioritized):
    x, y = variant(case, seed, 0)
    op, req, nodes, form, kind, affine = views(case, x, y)
    order = np.random.default_rng(np.random.SeedSequence([391, seed])).permutation(len(nodes)).tolist()
    target_positions = tuple(order.index(target) for target in (0, 1))
    symmetric = op == "xor"
    expected = len(nodes) * (len(nodes) - 1) // (2 if symmetric else 1)
    counts, seen, behavior = Counter(), set(), {}
    target_first, selected_target = None, None
    lookup = {node: index for index, node in enumerate(nodes)}
    lowest = float("inf")
    best = None
    ordinary = iter(pairs(len(nodes), ordered=not symmetric))
    start = process_time()

    def signature(node):
        if node not in behavior:
            behavior[node] = evaluate(node, x)
        return behavior[node]

    def inspect(anchor, alternatives, directed):
        nonlocal lowest, best, target_first, selected_target
        qualified = []
        target_rank = None
        for partner in alternatives:
            pair = tuple(sorted((anchor, partner))) if symmetric else (anchor, partner)
            if pair in seen:
                counts["repeat_nominations"] += 1
                continue
            seen.add(pair)
            qualified.append(nodes[order[partner]])
            if frozenset(pair) == frozenset(target_positions) and target_first is None:
                target_rank = len(seen)
        if not qualified:
            return
        left = nodes[order[anchor]]
        result = docking.match(op, req, signature(left), qualified, signature, operand=1, kind=kind,
                               directed=directed, affine=affine, counters=counts)
        counts["directed_work_units" if directed else "ordinary_work_units"] += 1
        if result and result[0].loss < lowest:
            hit = result[0]
            lowest, best = hit.loss, form(left, hit)
            if selected_target is None and {order[anchor], lookup[hit.node]} == {0, 1}:
                selected_target = {"scored_pairs": len(seen), "cpu_seconds": process_time() - start}
        if target_rank is not None:
            target_first = {"pairs_screened": target_rank, "completed_batch_pairs": len(seen),
                            "cpu_seconds": process_time() - start,
                            "source": "directed" if directed else "ordinary"}

    if prioritized:
        # One forward entry is always serviced before the next bounded
        # shortcut. Each shortcut screens the remaining partners of an anchor.
        for anchor in range(len(nodes)):
            left, right = next(ordinary)
            inspect(left, (right,), False)
            inspect(anchor, (partner for partner in range(len(nodes)) if partner != anchor), True)
    for left, right in ordinary:
        inspect(left, (right,), False)
    fit_loss = float(np.mean(req.loss(evaluate(best, x))))
    return {"seed": seed, "case": case, "prioritized": prioritized, "admissible_pairs": expected,
            "unique_screened_pairs": len(seen), "permanently_excluded_pairs": expected - len(seen),
            "target_operand_ranks_zero_based": target_positions, "first_target_pair": target_first, "first_selected_target_pair": selected_target,
            "distinct_operand_signatures": len(behavior), "counts": dict(counts),
            "cpu_seconds": process_time() - start, "fit_loss": fit_loss, "program": to_data(best)}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "protocol.json"
    if metadata.exists():
        raise FileExistsError(metadata)
    historical = HISTORICAL_PAIR / "frozen.json"
    source, _, data, task = inputs()
    pair_rows = [arm for arm in read_json(historical)["runs"] if arm["form"] == "pair-last"]
    write_json(metadata, {"historical_frozen_sha256": digest(historical), "task_protocol_sha256": digest(source),
                          "harness_sha256": digest(Path(__file__)),
                          "sources": {p.as_posix(): digest(p) for p in sorted(Path("rca").glob("*.py"))},
                          "environment": environment(), "gate_rows": [(a["seed"], a["condition"]) for a in pair_rows],
                          "gate_work": "19 sketches and up to 4 completed comparisons per batch; all ordered distinct derived pairs",
                          "branch_work": "All 86 raw and derived operands eligible independently on both sides",
                          "pure_cases": PURE_CASES, "seeds": SEEDS, "fit_selection": "Same as frozen v8.2 pure diagnostic",
                          "priority_control": "Same frozen finite pairs, one anchor-wise shortcut interleaved with ordinary pairs"})
    setup = warmup()
    set_operation_costs(read_json(Path("results/v8/language_transfer.json"))["setup"]["native"]["operation_cost_us"])
    gates = [gate_replay(arm, task, data) for arm in pair_rows]
    arms = [interaction(case, seed, prioritized) for case in PURE_CASES for seed in SEEDS
            for prioritized in (False, True)]
    frozen = output / "frozen.json"
    write_json(frozen, {"protocol_sha256": digest(metadata), "late_gate": gates, "pure": arms})
    record = read_json(frozen)
    assert record["protocol_sha256"] == digest(metadata)
    for arm in record["late_gate"]:
        heldout = observations(data | {"seed": arm["seed"]}, task, 4)
        for checkpoint in arm["checkpoints"]:
            checkpoint["heldout"] = metrics(from_data(checkpoint["program"]), *heldout, "mse")
        print(arm["seed"], arm["condition"], "late gate", arm["first_target_pair"],
              arm["checkpoints"][-1]["heldout"]["loss"], flush=True)
    for arm in record["pure"]:
        x, y = variant(arm["case"], arm["seed"], 1)
        predicted = compile_native(from_data(arm["program"])).run(x)
        losses = np.not_equal(predicted, y) if y.dtype.kind == "b" else (predicted - y)**2
        arm["heldout_loss"] = float(np.mean(losses))
        print(arm["seed"], arm["case"], arm["prioritized"], arm["first_target_pair"], arm["heldout_loss"],
              flush=True)
    write_json(output / "coverage.json", {"warmup": setup, "frozen_sha256": digest(frozen), **record})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
