"""Controlled structural frontier and continuing learning from one frozen program."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.records import digest, read_json, write_json
from benchmarks.v7.common import COST, structure
from benchmarks.v7.structure import nested
from rca import consolidation
from rca.approximate import learn_approx, metrics, warmup
from rca.context import LocalRequirement, Site
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, replace, subterms, term, to_data

ROOT = Path("results/v8")
SOURCE = Path("results/v65/structure-full/model.json")
SEEDS = (59, 60, 61)
ARMS = {
    "local": (10., {"population": 1, "consolidation": False}, "initial"),
    "compress": (5., {"population": 1, "consolidation_only": True}, "initial"),
    "regrow": (5., {"population": 1, "consolidation": False}, "compress"),
    "competing": (10., {"population": 4}, "initial"),
    "funded-regrow": (10., {"population": 1, "consolidation": False}, "compress"),
    "nested-long": (60., {"population": 4}, None),
}


def large_program():
    positive = term("threshold", term("at", 0), .5)
    root = term("scalar", -.03)
    for i in range(12):
        masked = term("choose", positive, term("affine", term("at", 1), (i + 1) / 100., 0.),
                      term("affine", term("at", 2), (i - 2) / 200., 0.))
        other = term("affine", term("at", i + 3), ((i % 7) + 1.) / 250., 0.)
        root = term("combine", term("combine", root, masked), other)
    return root


def large_observations(seed, split, reference):
    rng = np.random.default_rng(np.random.SeedSequence([810, seed, split]))
    x = rng.integers(-19, 20, (2048, 18), dtype=np.int32)
    return x, compile_native(reference).run(x) + rng.normal(0, .15, len(x))


def ordinary(split):
    rng = np.random.default_rng(np.random.SeedSequence([811, 59, split]))
    x = rng.integers(-5, 6, ((8192, 3072, 2048, 2048, 8192)[split], 8), dtype=np.int32)
    y = np.where(x[:, 5] > 1, 1.7 * x[:, 2], -.65 * x[:, 2]) + .32 * x[:, 7]
    return x, y + rng.normal(0, .65, len(x))


def nested_five(split):
    if split != 4:
        return nested(split)
    rng = np.random.default_rng(np.random.SeedSequence([811, 30, split]))
    x = rng.integers(-5, 6, (8192, 14), dtype=np.int32)
    second = np.where(x[:, 3] > 1, 1.5 * x[:, 5] - .5 * x[:, 2], -x[:, 5] + .25 * x[:, 2])
    other = .75 * np.abs(x[:, 5] - x[:, 2]) + .5 * x[:, 11]
    return x, np.where(x[:, 9] > 0, second, other) + rng.normal(0, .65, len(x))


def frontier(output, protocol):
    program = from_data(protocol["large_program"])
    summary, selected = {}, {}
    for seed in SEEDS:
        fit_x, fit_y = large_observations(seed, 0, program)
        score_x, score_y = large_observations(seed, 1, program)
        current = compile_native(program).run(fit_x)
        original = metrics(program, score_x, score_y, "mse")
        for scope in ("local", "global"):
            stats = Counter()
            start = process_time()
            groups = consolidation.opportunities(program, limit=32, scope=scope, stats=stats)
            alternatives = []
            for group in groups:
                site = Site(group.path, group.node, group.additive, consolidation=group)
                context = LocalRequirement(site, program, fit_x, fit_y, current, "mse", exhaustive=True)
                for result in consolidation.proposals(group, context):
                    alternate = replace(program, group.path, result.expression)
                    quality = metrics(alternate, score_x, score_y, "mse")
                    alternatives.append((alternate, {"kind": group.kind, "method": result.method,
                                                      "group_size": len(consolidation._bounds(group.group)),
                                                      "exact": result.exact, "score": quality,
                                                      "size_saved": original["size_bytes"] - quality["size_bytes"]}))
            name = f"{seed}-{scope}"
            best = min(alternatives, key=lambda a: a[1]["score"]["objective"], default=(program, None))
            selected[name] = to_data(best[0])
            summary[name] = {"initial": original, "candidate_count": len(alternatives), "index": dict(stats),
                             "cpu_seconds": process_time() - start,
                             "best_candidate": best[1], "candidates": [r for _, r in alternatives]}
    path = output / "organization_frontier_frozen.json"
    write_json(path, {"protocol_sha256": digest(output / "organization_protocol.json"), "programs": selected})
    for name, saved in read_json(path)["programs"].items():
        seed = int(name.split("-")[0])
        x, y = large_observations(seed, 4, program)
        summary[name]["heldout_baseline"] = metrics(program, x, y, "mse")
        summary[name]["heldout"] = metrics(from_data(saved), x, y, "mse")
        summary[name]["structure"] = structure(from_data(saved))
    write_json(output / "organization_frontier.json", summary)


def trajectories(output, protocol):
    saved = {"initial": protocol["continuation_program"]}
    frozen = {}
    for name, (cpu, options, predecessor) in ARMS.items():
        task = nested_five if name == "nested-long" else ordinary
        inputs, targets = zip(*(task(i) for i in range(4)), strict=True)
        initial = None if predecessor is None else from_data(saved[predecessor])
        run = learn_approx(inputs, targets, task="mse", seconds=5*cpu, cpu_seconds=cpu,
                           initial_program=initial, started=(perf_counter(), process_time()), name=name, **options)
        saved[name] = to_data(run.pop("program"))
        frozen[name] = run | {"model": saved[name], "initial": predecessor, "cpu_allowance": cpu}
        print(f"{name} CPU {run['cpu_seconds']:.2f}s wall {run['wall_seconds']:.2f}s "
              f"validation {run['metrics']['validation']}", flush=True)
    path = output / "organization_trajectories_frozen.json"
    write_json(path, {"protocol_sha256": digest(output / "organization_protocol.json"), "arms": frozen})
    results = {}
    for name, record in read_json(path)["arms"].items():
        task = nested_five if name == "nested-long" else ordinary
        x, y = task(4)
        final = from_data(record["model"])
        results[name] = {"holdout": metrics(final, x, y, "mse"), "organization": structure(final)}
        if record["initial"] is not None:
            start = from_data(saved[record["initial"]])
            results[name]["initial_holdout"] = metrics(start, x, y, "mse")
    write_json(output / "organization_trajectories.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("frontier", "trajectories"))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if digest(SOURCE) != read_json(SOURCE.parent / "frozen.json")["files"]["model.json"]:
        raise ValueError("Frozen continuation program changed")
    protocol = {"seeds": SEEDS, "script_sha256": digest(Path(__file__)),
                "continuation_source": str(SOURCE), "continuation_sha256": digest(SOURCE),
                "continuation_program": read_json(SOURCE)["program"],
                "large_program": to_data(large_program()),
                "arms": ARMS, "wall_safety_multiplier": 5, "cost_sha256": digest(COST)}
    path = args.output / "organization_protocol.json"
    if path.exists() and read_json(path) != protocol:
        # JSON turns tuples into arrays. Compare round-tripped protocol values.
        import json
        if read_json(path) != json.loads(json.dumps(protocol)):
            raise ValueError("Frozen organization protocol changed")
    else:
        write_json(path, protocol)
    warmup()
    set_operation_costs(read_json(COST))
    (frontier if args.part == "frontier" else trajectories)(args.output, protocol)


if __name__ == "__main__":
    main()
