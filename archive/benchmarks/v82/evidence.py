"""Freeze and measure full-native versus shared semantic comparative evidence."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
from benchmarks.v8.development import observations
from benchmarks.v8.organization import large_program
from rca.approximate import learn_approx, measured_metrics, metrics, warmup
from rca.consolidation import fit, opportunities, plans
from rca.context import LocalRequirement, Site
from rca.incremental import Partition
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, replace, term, to_data


ROOT = Path("results/v82/evidence")
SEEDS = (59, 60, 61)
BLOCKS = ((0, 256), (256, 512), (512, 2048), (2048, 4096))
CONTROLS = ("full_native", "shared")


def rows(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8216]))
    return rng.integers(-9, 10, (4096, 16), dtype=np.int32)


def freeze_cases():
    a, b, c = (term("at", i) for i in range(3))
    left = term("affine", a, .75, .2)
    right = term("affine", b, -.42, 1.)
    key = term("key", c, (-3., .5, 2.))
    table = term("lookup", key, (0., 2., -1., .6), 0.)
    pair = term("combine", left, right)
    shared = term("combine", term("mul", left, right), term("combine", left, table))
    gate = term("threshold", a, 0.)
    routed = term("choose", gate, shared, table)
    group = large_program()
    scope = opportunities(group)[0]
    selected = next(p for p in plans(scope) if p.expression is not None and p.method == "factor_gate")
    x = rows(SEEDS[0])
    original = compile_native(group).run(x)
    context = LocalRequirement(Site(scope.path, scope.node, scope.additive, consolidation=scope),
                               group, x, original, original, "mse")
    reconstructed = fit(scope, selected, context)
    settings = (
        ("additive", pair, (1,), [term("affine", b, -.15, .3), term("scalar", 0.)]),
        ("parameter-refit", shared, (1, 0), [term("affine", a, w, -.1) for w in (.65, .8)]),
        ("lookup-table", shared, (1, 1), [term("lookup", key, (0., 1., -1., .6), 0.),
                                          term("lookup", key, (0., 2., .3, .6), 0.)]),
        ("nested-arithmetic", shared, (0, 1), [term("affine", b, w, .1) for w in (.1, .85)]),
        ("routing", routed, (0,), [term("threshold", a, w) for w in (-1., 2.)]),
        ("shared-dependency", shared, (0, 0), [term("affine", a, w, .2) for w in (.6, .9)]),
        ("lookup-key-fallback", table, (0, 0), [a, b]),
        ("global-group", group, scope.path, [reconstructed, term("scalar", 0.)]),
    )
    return [{"case": label, "root": to_data(root), "path": path,
             "replacements": [to_data(n) for n in replacements]} for label, root, path, replacements in settings]


def case_targets(x, label, root):
    # Deterministic nontrivial comparative losses. The exact law need not match the edit generator.
    if label == "global-group":
        return compile_native(root).run(x) + .05 * x[:, 0]
    return np.where(x[:, 0] <= 0, .6 * x[:, 1], -.2 * x[:, 2]) + .05 * x[:, 3]


def measure_case(case, seed, x, reuse):
    root, path = from_data(case["root"]), tuple(case["path"])
    expressions = [from_data(node) for node in case["replacements"]]
    candidates = [replace(root, path, expression) for expression in expressions]
    preparation_start = process_time()
    root_plan, *candidate_plans = [compile_native(node) for node in (root, *candidates)]
    preparation = process_time() - preparation_start
    labels = case_targets(x, case["case"], root)
    partitions = [Partition(x[start:stop], capacity=2 * 1024**2) for start, stop in BLOCKS]
    runs = []
    start_time = process_time()
    for i, (candidate, expression, plan) in enumerate(zip(candidates, expressions, candidate_plans, strict=True)):
        predicted, previous = [], []
        cost_total = prior_cost_total = 0.
        full_requests = 0
        for (start, stop), partition in zip(BLOCKS, partitions, strict=True):
            prior, prior_cost = partition.reference(root, plan=root_plan, reuse=reuse)
            out, size, cost, full = partition.measure(root, path, expression, candidate, plan=plan,
                                                      reuse=reuse, report_reference=True)
            predicted.append(out)
            previous.append(prior)
            cost_total += cost * (stop - start)
            prior_cost_total += prior_cost * (stop - start)
            full_requests += int(full)
        outputs = np.concatenate(predicted)
        candidate_metrics = measured_metrics(outputs, labels, "mse", size, cost_total / len(x))
        prior_metrics = measured_metrics(np.concatenate(previous), labels, "mse", root_plan.size_bytes,
                                         prior_cost_total / len(x))
        runs.append((outputs, {
            "candidate": i, "metrics": candidate_metrics,
            "delta": candidate_metrics["objective"] - prior_metrics["objective"],
            "accepted": candidate_metrics["objective"] + 1e-8 < prior_metrics["objective"],
            "fallback_requested_blocks": full_requests,
        }))
    elapsed = process_time() - start_time
    counts = Counter()
    for partition in partitions:
        counts.update(partition.stats)
    stats = {"seed": seed, "preparation_cpu_seconds": preparation, "comparison_cpu_seconds": elapsed,
             "candidate_observations": len(x) * len(candidates), "counts": dict(counts),
             "cache_payload_peak_bytes_sum": sum(p.peak for p in partitions)}
    return runs, stats


def sources():
    tracked = (Path(__file__), Path("benchmarks/v8/development.py"), Path("benchmarks/v8/organization.py"),
               COST, *sorted(Path("rca").glob("*.py")))
    return {str(path.absolute().relative_to(Path.cwd())): digest(path) for path in tracked}


def replay(output):
    path = output / "replay_protocol.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(path, {"seeds": SEEDS, "observations_per_case": BLOCKS[-1][-1], "blocks": BLOCKS,
                      "sources": sources(), "cases": freeze_cases(), "agreement_tolerance": 1e-8,
                      "environment": environment()})
    protocol = read_json(path)
    results = []
    for seed in protocol["seeds"]:
        x = rows(seed)
        for case in protocol["cases"]:
            ordering = (False, True) if (seed + len(case["case"])) % 2 else (True, False)
            measured = {CONTROLS[int(reuse)]: measure_case(case, seed, x, reuse) for reuse in ordering}
            complete, reused = (measured[key][0] for key in CONTROLS)
            paired = []
            for (truth, prior), (cached, optimized) in zip(complete, reused, strict=True):
                paired.append({"full_native": prior, "shared": optimized,
                               "max_abs_output_difference": float(np.max(np.abs(truth - cached))),
                               "max_abs_objective_difference": abs(prior["metrics"]["objective"] -
                                                                   optimized["metrics"]["objective"]),
                               "decision_agreement": prior["accepted"] == optimized["accepted"]})
            order = {key: np.argsort([p[key]["metrics"]["objective"] for p in paired]).tolist()
                     for key in CONTROLS}
            results.append({"case": case["case"], "seed": seed,
                            "stats": {key: measured[key][1] for key in CONTROLS}, "paired": paired,
                            "ranking": order, "ranking_agreement": order["full_native"] == order["shared"]})
    write_json(output / "replay.json", {"protocol_sha256": digest(path), "results": results})
    print("Frozen evidence replay evaluated", len(results), "case/seed pairs", flush=True)


def train(output, seconds, wall, setup):
    path = output / "learning_protocol.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(path, {"seeds": SEEDS, "modes": CONTROLS, "cpu_allowance": seconds,
                      "wall_allowance": wall, "problem": "simple", "development": "greedy",
                      "verification": "reject", "sources": sources(), "environment": environment(),
                      "native_setup": setup})
    for seed in SEEDS:
        xs, ys = zip(*(observations("simple", seed, i) for i in range(4)), strict=True)
        for mode in CONTROLS if seed % 2 else tuple(reversed(CONTROLS)):
            name = f"{seed}-{mode}"
            result = learn_approx(xs, ys, task="mse", name=name, seed=seed, seconds=wall, cpu_seconds=seconds,
                                  development="greedy", verification="reject", reuse_evidence=mode == "shared")
            directory = output / name
            directory.mkdir()
            records = {
                "model.json": {"task": "mse", "program": to_data(result.pop("program"))},
                "language.json": {"definitions": result.pop("library"), "abstractions": result.pop("abstractions")},
                "training.json": result,
            }
            for file, value in records.items():
                write_json(directory / file, value)
            write_json(directory / "frozen.json", {"protocol_sha256": digest(path),
                                                   "files": {file: digest(directory / file) for file in records}})
            (directory / "README.md").write_text(f"# Evidence reuse {name}\n\n"
                                                "[Model](model.json) · [Training](training.json) · "
                                                "[Language](language.json) · [Checksums](frozen.json)\n")
            print(name, f"{result['cpu_seconds']:.3f}s CPU", result["metrics"]["validation"], flush=True)


def retrospective(output):
    path = output / "learning_protocol.json"
    protocol = read_json(path)
    models = {}
    for seed in protocol["seeds"]:
        for mode in protocol["modes"]:
            name = f"{seed}-{mode}"
            directory = output / name
            record = read_json(directory / "frozen.json")
            if (record["protocol_sha256"] != digest(path) or
                    any(digest(directory / file) != expected for file, expected in record["files"].items())):
                raise ValueError(f"Frozen evidence artifacts differ for {name}")
            models[name] = from_data(read_json(directory / "model.json")["program"])
    results = {}
    for name, model in models.items():
        seed = int(name.split("-")[0])
        result = read_json(output / name / "training.json")
        kept = ("metrics", "counts", "phases", "incremental", "cpu_seconds", "wall_seconds", "termination", "peak_rss_mib")
        results[name] = {field: result[field] for field in kept}
        results[name].update({"held_out": metrics(model, *observations(protocol["problem"], seed, 4), "mse"),
                              "structure": structure(model),
                              "history": [{k: row[k] for k in ("cpu_seconds", "validation")} for row in result["history"]]})
    write_json(output / "learning.json", {"protocol_sha256": digest(path), "held_out": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "train", "evaluate", "run"), default="run", nargs="?")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--cpu-seconds", type=float, default=4.)
    parser.add_argument("--wall-factor", type=float, default=8.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup = warmup()
    set_operation_costs(read_json(COST))
    if args.action == "replay":
        replay(args.output)
    if args.action in ("train", "run"):
        train(args.output, args.cpu_seconds, args.cpu_seconds * args.wall_factor, setup)
    if args.action in ("evaluate", "run"):
        retrospective(args.output)


if __name__ == "__main__":
    main()
