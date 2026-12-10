"""Train frozen, CPU-budgeted RCA v5.5 benchmarks and evaluate separately."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from rca.representation import compile_program, from_data
from rca.learner import Config, learn
from rca.library import Library
from .protocol import SEEDS, SUITES, data, groups, hashes
from .records import digest, environment, peak_rss_mib, read_json, write_json


def train(args):
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "frozen.json").exists():
        raise ValueError("Choose a new run directory.")
    config = Config(seconds=args.cpu or .52, workspace_mib=args.workspace,
                    representatives=args.representatives, alias_policy=args.alias_policy,
                    ordering=args.ordering, fast_pairs=not args.no_fast_pairs,
                    save_recipes=not args.no_cache)
    records = []
    libraries = []
    for suite in args.suites:
        for seed, group, budget, spec in groups(args.panel, suite, args.seeds, args.cpu):
            observations = data(suite, seed, group, spec, range(3))
            library = Library(args.capacity)
            if suite == "overlap":
                targets = tuple(y for _, _, y, _, _ in observations)
                results, cost = learn(observations[0][1], targets, (group,) * len(targets),
                                      library, config, seconds=budget)
            else:
                results = []
                for name, x, y, kind, _ in observations:
                    if suite == "standalone" or args.reset:
                        library = Library(args.capacity)
                    models, timing = learn(x, (y,), (kind,), library, config,
                                           seconds=budget, task=name)
                    results.append(models[0] | timing)
                cost = {"cpu": sum(r["cpu"] for r in results), "wall": sum(r["wall"] for r in results),
                        "counts": aggregate(results, "counts"), "phases": aggregate(results, "phases"),
                        "index_bytes": max(r["index_bytes"] for r in results)}
            key = {"suite": suite, "seed": seed, "group": group, "budget": budget}
            records.append(key | cost | {
                "rss_mib": peak_rss_mib(),
                "tasks": [model | {"name": sample[0]}
                          for model, sample in zip(results, observations, strict=True)],
            })
            libraries.append(key | {"definitions": library.snapshot()})
        print(f"v5.5 {args.panel} {suite} training complete", flush=True)
    write_json(folder / "trained.json", records)
    write_json(folder / "libraries.json", libraries)
    write_json(folder / "frozen.json", {
        "mode": "v55", "panel": args.panel, "suites": args.suites,
        "seeds": args.seeds, "cpu_override": args.cpu, "reset": args.reset,
        "sources": hashes(), "trained": digest(folder / "trained.json"),
        "libraries": digest(folder / "libraries.json"),
        "config": asdict(config), "capacity": args.capacity,
        "environment": environment(),
    })


def aggregate(rows, field):
    result = Counter()
    for row in rows:
        result.update(row[field])
    return dict(result)


def load_frozen(folder):
    manifest = read_json(folder / "frozen.json")
    if (manifest["mode"] != "v55" or manifest["sources"] != hashes()
            or manifest["trained"] != digest(folder / "trained.json")
            or manifest["libraries"] != digest(folder / "libraries.json")):
        raise ValueError("Expected a v5.5 benchmark frozen by the current harness.")
    return manifest, read_json(folder / "trained.json")


def grade(model, x, expected):
    if model is None:
        return {"exact": False, "accuracy": 0., "mae": None, "inference_us": {}}
    predict = compile_program(from_data(model))
    prediction = predict(x)
    correct = (prediction == expected).reshape(len(x), -1).all(axis=1)
    mae = np.abs(prediction.astype(np.int64) - expected.astype(np.int64)).mean()
    timings = {}
    for count in (1, 32, len(x)):
        subset = x[:count]
        repeats = 64 if count == 1 else 16
        reps = []
        for _ in range(5):
            start = perf_counter()
            for _ in range(repeats):
                predict(subset)
            reps.append((perf_counter() - start) * 1e6 / repeats / count)
        timings[str(count)] = median(reps)
    return {"exact": bool(correct.all()), "accuracy": float(correct.mean()), "mae": float(mae),
            "inference_us": timings}


def evaluate(folder):
    manifest, records = load_frozen(folder)
    panel = manifest["panel"]
    specs = {(suite, seed, group, budget): tasks
             for suite in manifest["suites"]
             for seed, group, budget, tasks in groups(panel, suite, manifest["seeds"], manifest["cpu_override"])}
    for row in records:
        suite, seed, group, budget = (row[key] for key in ("suite", "seed", "group", "budget"))
        observations = data(suite, seed, group, specs[suite, seed, group, budget], (3,))
        for model, (_, x, y, _, _) in zip(row["tasks"], observations, strict=True):
            model["test"] = grade(model["program"], x[0], y[0])
    write_json(folder / "test.json", records)
    print(f"v5.5 {panel} evaluated {sum(len(row['tasks']) for row in records)} programs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--panel", choices=SEEDS, default="historical")
    training.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    training.add_argument("--seeds", nargs="+", type=int)
    training.add_argument("--cpu", type=float)
    training.add_argument("--capacity", type=int, default=48)
    training.add_argument("--workspace", type=float, default=24.)
    training.add_argument("--representatives", type=int, default=1)
    training.add_argument("--alias-policy", choices=("smallest", "first", "distinct", "checked"), default="smallest")
    training.add_argument("--ordering", choices=("unified", "staged"), default="unified")
    training.add_argument("--reset", action="store_true")
    training.add_argument("--no-fast-pairs", action="store_true")
    training.add_argument("--no-cache", action="store_true")
    testing = sub.add_parser("evaluate")
    testing.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        if args.cpu is not None and args.cpu <= 0:
            parser.error("--cpu must be positive")
        train(args)
    else:
        evaluate(args.output)


if __name__ == "__main__":
    main()
