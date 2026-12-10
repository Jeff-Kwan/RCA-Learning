"""Fixed-work MNIST fitting and comparison replay with frozen candidate recipes."""

import argparse
from collections import Counter
from hashlib import sha256
import inspect
from pathlib import Path
from statistics import median
from time import process_time
import tracemalloc

import numpy as np
from numba import njit

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
from .train import training_arrays
import rca
from rca.approximate import warmup
from rca.context import LocalRequirement, Move, Site, MIN_ROWS, expression_table, loss_values
from rca.evidence import paired_compare
from rca import fitting, native
from rca.incremental import Partition
from rca.representation import from_data, term, to_data


FIT_ROWS = (512, 2048, 8192)
REPEATS = 3


def freeze(fixture, trajectory):
    rng = np.random.default_rng(59185)
    roots = {name: read_json(trajectory / f"{index}-model.json")["program"]
             for name, index in (("early", "01"), ("middle", "02"), ("developed", "05"))}

    def static(node):
        if node.op == "choose":
            return static(node.args[1])
        return term(node.op, *(static(arg) if hasattr(arg, "op") else arg for arg in node.args))

    roots["developed-static-intervention"] = to_data(static(from_data(roots["developed"])))
    recipes = []
    for i, feature in enumerate(rng.choice(784, size=12, replace=False)):
        source = term("at", int(feature))
        recipes.append({"source": to_data(source), "bins": (8, 12, 16)[i % 3]})
    for i in range(12):
        row, col = map(int, rng.integers(0, 20, 2))
        h, w = map(int, rng.integers(2, 9, 2))
        recipes.append({"source": ["rect", row, col, row + h, col + w], "bins": (8, 12, 16)[i % 3]})
    write_json(fixture, {"fit_rows": FIT_ROWS, "fit_permutation_seed": 97159,
                         "score_permutation_seed": 20159, "roots": roots, "recipes": recipes,
                         "harness_sha256": digest(Path(__file__)),
                         "source_checkpoint_manifest_sha256": digest(trajectory / "frozen.json")})


def build(root, x, y, partition=None, current=None):
    partition = Partition(x, capacity=6 * 1024**2) if partition is None else partition
    current = partition.reset(root) if current is None else current
    return LocalRequirement(Site((), root), root, x, y, current, "categorical", partition,
                            exhaustive=len(x) > 512, updates=2 if len(x) <= 2048 else 3)


def fit_batch(root, x, y, moves, policy):
    contexts = {}
    counts, times = Counter(), Counter()

    def requirement(size):
        reusable = policy != "cold"
        if reusable and size in contexts:
            return contexts[size]
        t = process_time()
        ctx = build(root, x[:size], y[:size])
        counts["contexts"] += 1
        times["context_cpu"] += process_time() - t
        if reusable:
            contexts[size] = ctx
        return ctx

    def fitted(ctx, move):
        t = process_time()
        result = ctx.fit(move)
        times["fit_cpu"] += process_time() - t
        counts["fit_calls"] += 1
        counts["fit_rows"] += len(ctx.y)
        return result

    out = []
    for i, move in enumerate(moves):
        if policy in ("shared", "cold"):
            ctx = requirement(512)
            out.append(fitted(ctx, move))
        elif policy == "large-once":
            ctx = requirement(8192)
            out.append(fitted(ctx, move))
        else:
            ctx = requirement(512)
            result = fitted(ctx, move)
            if result is None:
                out.append(None)
                continue
            gain = ctx.baseline - ctx.quality(result)
            if i == 0 or gain <= .03 * max(ctx.baseline, 1e-8):
                for n in FIT_ROWS[1:]:
                    larger = requirement(n)
                    new = fitted(larger, move)
                    if new is None:
                        break
                    a = larger.value(new).astype(float, copy=False)
                    b = larger.value(result)
                    result = new
                    if np.mean(np.abs(a - b)) < .18 * max(.01, float(np.mean(np.abs(b)))):
                        break
            out.append(result)
    return out, dict(counts) | dict(times)


@njit(nogil=True)
def grouped_batch(q, p, codes, maximum):
    candidates, rows = codes.shape
    classes = q.shape[1]
    gradients = np.zeros((candidates, maximum, classes))
    hessian = np.zeros_like(gradients)
    counts = np.zeros((candidates, maximum), np.int64)
    residual = np.empty(classes)
    curvature = np.empty(classes)
    for i in range(rows):
        for c in range(classes):
            probability = p[i, c]
            residual[c] = q[i, c] - probability
            curvature[c] = probability * (1. - probability)
        for j in range(candidates):
            code = codes[j, i]
            if code >= 0:
                counts[j, code] += 1
                for c in range(classes):
                    gradients[j, code, c] += residual[c]
                    hessian[j, code, c] += curvature[c]
    return gradients, hessian, counts


def batched_fit(root, x, y, moves):
    t = process_time()
    ctx = build(root, x, y)
    context_cpu = process_time() - t
    t = process_time()
    keys = [ctx.key(move.source, move.bins) for move in moves]
    valid = [i for i, key in enumerate(keys) if key is not None]
    end = [None] * len(keys)
    observed = 0
    if valid:
        codes = np.asarray([keys[i][1] for i in valid], dtype=np.int32)
        size = max(keys[i][2] for i in valid)
        g, h, counts = grouped_batch(ctx.y, ctx.probabilities, codes, size)
        rows = fitting.newton_step(g, h)
        rows[counts < MIN_ROWS] = 0.
        for j, i in enumerate(valid):
            key, _, n = keys[i]
            delta = expression_table(key, rows[j, :n], np.zeros(y.shape[1]))
            end[i] = term("combine", root, delta)
        observed = codes.nbytes + g.nbytes + h.nbytes + counts.nbytes
    return end, {"context_cpu": context_cpu, "fit_cpu": process_time() - t,
                 "keys_grouped": len(valid), "batch_arrays_bytes": observed}


def benchmark(function, repeats=REPEATS):
    elapsed, context_cpu, fit_cpu = [], [], []
    for _ in range(repeats):
        start = process_time()
        output, counts = function()
        elapsed.append(process_time() - start)
        if "context_cpu" in counts:
            context_cpu.append(counts["context_cpu"])
            fit_cpu.append(counts["fit_cpu"])
    counts["cpu_seconds"] = median(elapsed)
    counts["all_cpu_seconds"] = elapsed
    if context_cpu:
        counts.update(context_cpu=median(context_cpu), fit_cpu=median(fit_cpu))
    return output, counts


def compare_sets(left, right, evaluate):
    a, b = [list(map(evaluate, exprs)) for exprs in (left, right)]
    ids = [i for i, (v, w) in enumerate(zip(a, b, strict=True)) if v is not None and w is not None]
    if not ids:
        return {"compatible": 0}
    rank = lambda data: sorted(ids, key=lambda i: (data[i], i))
    ra, rb = rank(a), rank(b)
    ar, br = [np.asarray([values[i] for i in ids]) for values in (a, b)]
    return {"compatible": len(ids), "structure_equal": sum(left[i] == right[i] for i in ids),
            "max_abs_loss_diff": float(np.max(np.abs(ar - br))),
            "top1_agrees": ra[0] == rb[0], "top3_overlap": len(set(ra[:3]) & set(rb[:3])),
            "all_rank_agrees": ra == rb, "scores_left": a, "scores_right": b}


def dispatch_check(full, callback, size):
    if "policy" in inspect.signature(paired_compare).parameters:
        return paired_compare(callback, size, policy="full" if full else "reject")
    return paired_compare(callback, size, full=full)


def verification(root, expressions, planned, x, y, *, execution, look):
    root_plan, plans = planned
    counts = Counter()
    partitions = {}

    def pair(block, expression, plan):
        scope = block.start, block.stop
        if scope not in partitions:
            p = Partition(x[block], capacity=2 * 1024**2)
            if execution == "shared" and hasattr(p, "reference"):
                before, cost_before = p.reference(root, plan=root_plan, reuse=True)
            else:
                before, cost_before = root_plan.run(p.x, profile=True)
                p.reset(root, before)
                p.current_cost = cost_before
            partitions[scope] = p, before, cost_before
            counts["native_anchor_calls"] += 1
            counts["native_anchor_rows"] += len(before)
        p, before, cost_before = partitions[scope]
        if execution == "native":
            output, cost = plan.run(p.x, profile=True)
            fallback = True
        else:
            candidate = expression
            if hasattr(p, "reference"):
                output, _, cost, fallback = p.measure(root, (), expression, candidate, plan=plan,
                                                       reuse=True, report_reference=True)
            else:
                output, _, cost, fallback = p.measure(root, (), expression, candidate, report_reference=True)
        counts["candidate_blocks"] += 1
        counts["native_or_fallback_blocks"] += fallback
        counts["native_or_fallback_candidate_rows"] += len(p.x) if fallback else 0
        prior = loss_values("categorical", y[block], before)
        delta = loss_values("categorical", y[block], output) - prior
        return delta, .002 * (cost - cost_before)

    tested = []
    for expr, plan in zip(expressions, plans, strict=True):
        fixed = .02 * (plan.size_bytes - root_plan.size_bytes) / 65536

        def complete(block):
            delta, cost = pair(block, expr, plan)
            # Apply the same constant storage offset to every paired row.
            return delta + fixed, cost

        comparison = dispatch_check(look == "full", complete, len(y))
        counts["rows"] += comparison.observations
        counts["calls"] += 1
        counts["complete"] += comparison.complete
        counts["early_" + comparison.decision] += not comparison.complete
        tested.append(comparison.as_dict())
    cache = Counter()
    for p, _, _ in partitions.values():
        cache.update(p.stats)
    return tested, dict(counts) | {"partition_counters": dict(cache)}


def agreement(left, right):
    n = len(left)
    complete = [i for i in range(n) if left[i]["complete"] and right[i]["complete"]]
    a, b = [[row["mean"] for row in rows] for rows in (left, right)]
    return {"decisions_agree": sum(x["decision"] == y["decision"] for x, y in zip(left, right, strict=True)),
            "accepted_program_decisions_agree": sum((x["decision"] == "favorable") == (y["decision"] == "favorable")
                                                    for x, y in zip(left, right, strict=True)),
            "compared": n, "both_complete": len(complete),
            "max_objective_delta_error_on_complete": float(max((abs(a[i] - b[i]) for i in complete), default=0.)),
            "rank_agreement_complete": sorted(complete, key=lambda i: (a[i], i))
            == sorted(complete, key=lambda i: (b[i], i))}


def observations(fixture, dataset):
    x, y = training_arrays(dataset)
    fit = np.random.default_rng(fixture["fit_permutation_seed"]).permutation(len(y[0]))[:8192]
    score = np.random.default_rng(fixture["score_permutation_seed"]).permutation(len(y[1]))
    return x[0][fit], y[0][fit], x[1][score], y[1][score]


def candidate_moves(fixture):
    return [Move("extend", from_data(row["source"]), bins=row["bins"]) for row in fixture["recipes"]]


def freeze_completed(fixtures, output, dataset):
    fixture = read_json(fixtures)
    x, y, _, _ = observations(fixture, dataset)
    finished = {}
    for label, src in fixture["roots"].items():
        root = from_data(src)
        choices, _ = fit_batch(root, x, y, candidate_moves(fixture), "shared")
        candidates = []
        for i, program in enumerate(choices):
            if program is None:
                continue
            candidates.append({"source_index": i, "direction": "fitted", "correction": to_data(program.args[1])})
            if i % 2 == 0:
                key, rows, fallback = program.args[1].args
                worse = expression_table(key, -np.asarray(rows), -np.asarray(fallback))
                candidates.append({"source_index": i, "direction": "opposite_correction", "correction": to_data(worse)})
        finished[label] = candidates
    write_json(output, {"fixture_sha256": digest(fixtures), "candidates": finished})


def tracked_memory(root, x, y, moves):
    # Preconstruct the fixed root and arrays outside tracing. The tracemalloc
    # domains separate retained native NumPy allocations from Python objects.
    tracemalloc.start()
    try:
        before = tracemalloc.take_snapshot()
        out, details = fit_batch(root, x, y, moves, "large-once")
        counts = {"fit": details}
        live, peak = tracemalloc.get_traced_memory()
        counts.update(traced_live_bytes=live, traced_peak_bytes=peak, fitted=len(out))
        after = tracemalloc.take_snapshot()
        increases = after.compare_to(before, "lineno")
        counts["largest_retained_increases"] = [
            {"trace": str(item.traceback[0]), "size_diff": item.size_diff, "count_diff": item.count_diff}
            for item in increases[:8]
        ]
    finally:
        tracemalloc.stop()
    pending = [((), root)]
    while pending:
        path, child = pending.pop()
        if child.op == "choose":
            plan = native.compile_native(root)
            partition = Partition(x)
            prediction = plan.run(x)
            partition.reset(root, prediction)
            slot = path + (1,)
            ctx = LocalRequirement(Site(slot, child.args[1]), root, x, y, prediction, "categorical", partition)
            a, b = ctx.behavior.x, ctx.behavior.x
            counts["routed_copy_probe"] = {
                "selected_rows": len(a), "bytes_per_image_slice": a.nbytes,
                "context_input_shares_original": bool(np.shares_memory(ctx.x, x)),
                "repeated_scope_reads_share_storage": bool(np.shares_memory(a, b)),
                "equal_input_values": bool(np.array_equal(a, b) and np.array_equal(a, ctx.x))}
            break
        pending.extend((path + (i,), part) for i, part in enumerate(child.args) if hasattr(part, "op"))
    return counts


def run(fixtures, completed, output, dataset, label, memory):
    fixture = read_json(fixtures)
    completion = read_json(completed)
    if digest(fixtures) != completion["fixture_sha256"]:
        raise ValueError("Candidate programs do not match the frozen recipe specification")
    x, y, comparative, target = observations(fixture, dataset)
    moves = candidate_moves(fixture)
    grouped_batch(y[:3], y[:3], np.zeros((1, 3), np.int32), 2)
    cases = {}
    for name, source in fixture["roots"].items():
        root = from_data(source)
        programs = [term("combine", root, from_data(row["correction"])) for row in completion["candidates"][name]]
        variants = {}
        observed = {}
        for mode in ("shared", "cold", "progressive", "large-once"):
            observed[mode], variants[mode] = benchmark(lambda: fit_batch(root, x, y, moves, mode))
        observed["batched"], variants["batched"] = benchmark(lambda: batched_fit(root, x[:512], y[:512], moves))
        scoring = lambda expr: (float(loss_values("categorical", target, native.compile_native(expr).run(comparative)).mean())
                                if expr is not None else None)
        fitting_agreement = {other: compare_sets(observed[base], observed[other], scoring)
                             for base, other in (("shared", "cold"), ("shared", "batched"),
                                                 ("large-once", "progressive"))}

        def prepare():
            return (native.compile_native(root), [native.compile_native(program) for program in programs]), {}

        plans, prep = benchmark(prepare)
        evidence = {}
        for mode, look in (("native", "full"), ("native", "progressive"),
                           ("shared", "full"), ("shared", "progressive")):
            comparison, stats = benchmark(lambda: verification(root, programs, plans, comparative, target,
                                                               execution=mode, look=look))
            evidence[f"{mode}-{look}"] = stats | {"comparisons": comparison}
        baseline = evidence["native-full"]["comparisons"]
        shared = {key: agreement(baseline, row["comparisons"]) for key, row in evidence.items()}

        def plain(profile):
            pred = [p.run(comparative, profile=profile) for p in plans[1]]
            return [r[0] for r in pred] if profile else pred, {"rows": len(pred) * len(comparative)}

        a, plain_time = benchmark(lambda: plain(False))
        b, profiled_time = benchmark(lambda: plain(True))
        dispatch = {"plain": plain_time, "profiled": profiled_time,
                    "max_abs_difference": float(max(np.max(np.abs(va - vb)) for va, vb in zip(a, b, strict=True)))}
        cases[name] = {"structure": structure(root), "compared_candidates": len(programs),
                       "bytes": plans[0].size_bytes, "fitting": variants,
                       "fitting_agreement": fitting_agreement, "lowering": prep,
                       "verification": evidence, "verification_agreement": shared, "execution": dispatch}
        if memory and name in ("early", "developed"):
            cases[name]["memory"] = tracked_memory(root, x, y, moves)
        print(label, name, plans[0].size_bytes, len(programs), flush=True)
    h = lambda arr: sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()
    write_json(output, {"version": label, "fixture_sha256": digest(fixtures),
                        "completed_sha256": digest(completed), "harness_sha256": digest(Path(__file__)),
                        "sources": {p.name: digest(p) for p in sorted(Path(rca.__file__).parent.glob("*.py"))},
                        "environment": environment(), "calibration_sha256": digest(COST),
                        "observations_sha256": [h(arr) for arr in (x, y, comparative, target)], "cases": cases})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "complete", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=Path("results/throughput/fixture.json"))
    parser.add_argument("--completed", type=Path, default=Path("results/throughput/candidates.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--trajectory", type=Path, default=Path("results/throughput/current"))
    parser.add_argument("--version", default="v8.5")
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.action == "freeze":
        freeze(args.output, args.trajectory)
    else:
        warmup()
        native.set_operation_costs(read_json(COST))
        if args.action == "complete":
            freeze_completed(args.fixture, args.output, args.data)
        else:
            run(args.fixture, args.completed, args.output, args.data, args.version, args.memory)


if __name__ == "__main__":
    main()
