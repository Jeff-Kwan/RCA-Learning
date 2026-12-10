"""Reconstruct a frozen numerical group and compare continued development."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST
from benchmarks.v8.development import observations
from rca import consolidation
from rca.approximate import learn_approx, metrics, warmup
from rca.context import LocalRequirement, Site
from rca.incremental import Partition
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, replace, term, to_data


SEEDS = (59, 60, 61)
DEVELOPED = Path("results/v81/trajectories/nested-59-greedy/model.json")


def supplied():
    reads = tuple(term("at", i) for i in range(12))
    first = term("absdiff", reads[0], reads[3])
    second = term("minimum", reads[1], reads[5])
    parts = [term("affine", operand, slope, .1 * i)
             for i, (operand, slope) in enumerate(((first, .22), (second, .36), (first, .39),
                                                  (second, -.12), (first, -.17), (second, .78),
                                                  (first, .15), (second, -.06)))]
    group = parts[0]
    for part in parts[1:]:
        group = term("combine", group, part)
    gate = term("threshold", reads[8], 2.)
    return term("choose", gate, group, term("affine", reads[9], -.4, 1.))


def data(case, seed, split, root):
    if case == "developed":
        x, y = observations("nested", seed, split)
        return x[:4096], y[:4096]
    rng = np.random.default_rng(np.random.SeedSequence([4581, seed, split]))
    x = rng.integers(-12, 13, (2048 if split < 4 else 4096, 12), dtype=np.int32)
    y = compile_native(root).run(x) + rng.normal(scale=.15, size=len(x))
    return x, y


def quality(initial, candidate, x, y, *, route=None):
    result = metrics(candidate, x, y, "mse")
    program = compile_native(candidate)
    if route is not None and len(route) and route.any():
        before = compile_native(initial).run(x)
        predicted = program.run(x)
        result["active_group_fraction"] = float(route.mean())
        result["routed_mse"] = float(np.mean((predicted[route] - y[route])**2))
        result["mse_to_incumbent_on_route"] = float(np.mean((predicted[route] - before[route])**2))
    return result


def locate(case, root):
    statistics = Counter()
    options = consolidation.opportunities(root, limit=12, stats=statistics)
    if case == "supplied":
        structural = next(op for op in options if op.path == (1,) and op.slots == ((),))
    else:
        viable = [op for op in options if op.kind in ("reconstruct", "related_gate", "shared_gate") and
                  op.group.kind == "real"]
        structural = max(viable, key=lambda op: (len(op.slots), op.estimated_savings))
    return structural, dict(statistics), len(options)


def route_for(root, x, op):
    path_rows = Partition(x, capacity=0).path_rows(root, op.path)
    if path_rows is None:
        return None
    mask = np.zeros(len(x), dtype=bool)
    mask[path_rows] = True
    return mask


def local_search(root, case, seed, op, mode):
    x, y = data(case, seed, 0, root)
    xc, yc = data(case, seed, 1, root)
    partition = Partition(x)
    context = LocalRequirement(Site(op.path, op.node, op.additive, consolidation=op),
                               root, x, y, partition.reset(root), "mse", partition)
    sources = tuple(term("at", i) for i in range(x.shape[1]))
    before = quality(root, root, xc, yc, route=route_for(root, xc, op))
    counters = Counter()
    start = process_time()
    ordinary = consolidation.plans(op, sources)
    if mode != "ordinary":
        additional = consolidation.semantic_plans(op, context, sources, directed=mode == "docking", counters=counters)
    else:
        additional = ()
    enumeration_cpu = process_time() - start
    trials = []
    selected, best = None, before["objective"]
    model = root
    route = route_for(root, xc, op)
    for plan in (*ordinary, *additional):
        then = process_time()
        candidate = consolidation.fit(op, plan, context)
        if candidate is None:
            continue
        amended = replace(root, op.path, candidate)
        elapsed = process_time() - then
        compared = quality(root, amended, xc, yc, route=route)
        trials.append({"method": plan.method, "fit_cpu_seconds": elapsed,
                       "source": [to_data(n) for n in plan.source] if isinstance(plan.source, tuple)
                       else to_data(plan.source) if plan.source is not None else None,
                       "compared": compared})
        if compared["objective"] + 1e-8 < best:
            model, selected, best = amended, plan.method, compared["objective"]
    runtime = process_time() - start
    return model, {"selected": selected, "comparison_before": before, "enumeration_cpu_seconds": enumeration_cpu,
                   "investigation_cpu_seconds": runtime, "plans": len(ordinary) + len(additional),
                   "evaluations": trials, "matcher": dict(counters), "partition": partition.report()}


def run(output, continuation_cpu):
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol.json"
    if protocol.exists():
        raise FileExistsError(f"Study already present in {output}")
    originals = {"supplied": supplied(), "developed": from_data(read_json(DEVELOPED)["program"])}
    set_operation_costs(read_json(COST))
    setup = warmup()
    set_operation_costs(read_json(COST))
    locations = {case: locate(case, root) for case, root in originals.items()}
    cases = (("supplied", n) for n in SEEDS)
    tasks = (*cases, ("developed", SEEDS[0]))
    modes = ("ordinary", "matched_forward", "docking")
    write_json(protocol, {"tasks": tasks, "modes": modes, "continued_cpu_allowance": continuation_cpu,
                          "continued_cases": [["supplied", 59, mode] for mode in modes if mode != "matched_forward"],
                          "developed_predecessor": {"file": str(DEVELOPED), "sha256": digest(DEVELOPED)},
                          "cost_sha256": digest(COST), "environment": environment(),
                          "selection": "Same fixed site and ordinary fits; retain only a native comparative objective improvement.",
                          "sources": {str(p): digest(p) for p in (Path(__file__), Path("rca/consolidation.py"),
                                                                 Path("rca/context.py"), Path("rca/docking.py"))},
                          "initial_programs": {case: to_data(root) for case, root in originals.items()},
                          "sites": {case: {"path": op.path, "group": to_data(op.group), "leaves": len(consolidation._bounds(op.group)),
                                           "index_statistics": stat, "nominated_groups": count}
                                    for case, (op, stat, count) in locations.items()}})
    all_arms = []
    for case, seed in tasks:
        root = originals[case]
        op, _, _ = locations[case]
        for mode in modes:
            model, details = local_search(root, case, seed, op, mode)
            episode = {"case": case, "seed": seed, "mode": mode, "local": details, "program": to_data(model)}
            if continuation_cpu and case == "supplied" and seed == 59 and mode != "matched_forward":
                inputs, targets = zip(*(data(case, seed, i, root) for i in range(4)), strict=True)
                result = learn_approx(inputs, targets, task="mse", initial_program=model, docking=True,
                                      abstract=False, consolidation=False, cpu_seconds=continuation_cpu,
                                      seconds=6*continuation_cpu, started=(perf_counter(), process_time()), seed=seed)
                episode["continued"] = {"program": to_data(result["program"]),
                                        **{k: result[k] for k in ("cpu_seconds", "wall_seconds", "history", "metrics", "counts")}}
            all_arms.append(episode)
    frozen = output / "frozen.json"
    write_json(frozen, {"protocol_sha256": digest(protocol), "arms": all_arms})
    records = read_json(frozen)
    if records["protocol_sha256"] != digest(protocol):
        raise ValueError("Mismatch in frozen experiment protocol")
    for arm in records["arms"]:
        root = originals[arm["case"]]
        op = locations[arm["case"]][0]
        x, y = data(arm["case"], arm["seed"], 4, root)
        route = route_for(root, x, op)
        arm["heldout_before"] = quality(root, root, x, y, route=route)
        arm["heldout"] = quality(root, from_data(arm["program"]), x, y, route=route)
        if "continued" in arm:
            arm["continued"]["heldout"] = quality(root, from_data(arm["continued"]["program"]), x, y, route=route)
    write_json(output / "reconstruction.json", {"frozen_sha256": digest(frozen), "setup": setup, "arms": records["arms"]})
    (output / "README.md").write_text(
        "# Semantic group reconstruction\n\n[Protocol and sites](protocol.json), [frozen executable arms](frozen.json), "
        "and [tested reconstruction and regrowth metrics](reconstruction.json). "
        "One fixture is supplied for identification, and the other is an archived v8.1 trained nested model.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v82/reconstruction"))
    parser.add_argument("--continued-cpu", type=float, default=1.)
    args = parser.parse_args()
    run(args.output, args.continued_cpu)


if __name__ == "__main__":
    main()
