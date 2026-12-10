"""Freeze and evaluate matched process-CPU raw MNIST arms."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.mnist import data, evaluate
from benchmarks.mnist.__main__ import source_hashes
from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
from rca.approximate import learn_approx, measured_metrics, warmup
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, to_data

ARMS = {
    "v8-one": {"population": 1, "evidence_policy": "progressive"},
    "greedy": {"development": "greedy"},
    "nonmonotonic": {"development": "nonmonotonic"},
    "dynamic": {"development": "dynamic"},
    "greedy-full": {"development": "greedy", "verification": "full"},
}


def train(output, dataset, arms, cpu, safety, smoke, setup):
    sources = source_hashes()
    for key in arms:
        directory = output / key
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "frozen.json").exists():
            raise FileExistsError(directory / "frozen.json")
        started = perf_counter(), process_time()
        rows = data.training(dataset, data.SEED, "smoke" if smoke else "full")
        inputs = tuple(rows[k].images for k in data.SPLITS)
        targets = tuple(evaluate.supervision(rows[k].labels) for k in data.SPLITS)
        run = learn_approx(inputs, targets, seed=data.SEED, seconds=cpu * safety, cpu_seconds=cpu,
                           started=started, name=key, **ARMS[key])
        root = run.pop("program")
        records = {"model": {"task": "categorical", "program": to_data(root)},
                   "history": run.pop("history"), "edits": run.pop("edits"),
                   "language": {"definitions": run.pop("library"), "abstractions": run.pop("abstractions")},
                   "training": run | {"structure": structure(root), "setup": setup, "environment": environment()}}
        for name, record in records.items():
            write_json(directory / f"{name}.json", record)
        write_json(directory / "frozen.json", {
            "seed": data.SEED, "sources": sources, "benchmark_sha256": digest(Path(__file__)),
            "cost_sha256": digest(COST), "dataset_checksums": data.FILES,
            "options": ARMS[key], "split_rows": run["split_rows"], "cpu_allowance": cpu,
            "wall_allowance": cpu * safety, "files": {f"{name}.json": digest(directory / f"{name}.json")
                                                   for name in records}})
        (directory / "README.md").write_text(f"""# {key}

[Executable](model.json), [checkpoints](history.json), [edit lineage](edits.json), [evidence and timing](training.json), [language](language.json), and [checksum manifest](frozen.json).
""")
        validation = run["metrics"]["validation"]
        print(f"{key}: wall {run['wall_seconds']:.2f}s, CPU {run['cpu_seconds']:.2f}s, validation {validation}", flush=True)

def retrospective(output, dataset, arms, smoke):
    models = {}
    for name in arms:
        directory = output / name
        manifest = read_json(directory / "frozen.json")
        for filename, expected in manifest["files"].items():
            if digest(directory / filename) != expected:
                raise ValueError(f"Frozen file changed in {name}: {filename}")
        if manifest["dataset_checksums"] != data.FILES or manifest["cost_sha256"] != digest(COST):
            raise ValueError(f"Protocol changed in {name}")
        expected_fit = data.SMOKE[0] if smoke else data.FULL[0]
        if manifest["split_rows"]["fit"] != expected_fit:
            raise ValueError(f"Unexpected fit size in {name}")
        models[name] = from_data(read_json(directory / "model.json")["program"])
    partitions = data.training(dataset, data.SEED, "smoke" if smoke else "full")
    partitions["test"] = data.official_test(dataset)
    all_metrics = {}
    for name, root in models.items():
        plan = compile_native(root)
        scores = {}
        for split, rows in partitions.items():
            logits, cost = evaluate.scored_batches(plan, rows.images)
            scores[split] = measured_metrics(logits, evaluate.supervision(rows.labels), "categorical",
                                              plan.size_bytes, cost)
        record = {"metrics": scores, "structure": structure(root),
                  "inference": evaluate.latency(plan.predict, partitions["test"].images)}
        all_metrics[name] = record
        write_json(output / name / "evaluation.json", record)
        print(f"{name}: test {scores['test']}", flush=True)
    write_json(output / "evaluation.json", all_metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=("greedy", "nonmonotonic", "dynamic", "greedy-full"))
    parser.add_argument("--output", type=Path, default=Path("results/v81/mnist"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cpu-seconds", type=float, default=30.)
    parser.add_argument("--wall-factor", type=float, default=8.)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    setup = warmup()
    set_operation_costs(read_json(COST))
    if args.action == "train":
        train(args.output, args.data, args.arms, args.cpu_seconds, args.wall_factor, args.smoke, setup)
    else:
        retrospective(args.output, args.data, args.arms, args.smoke)


if __name__ == "__main__":
    main()
