"""Freeze and evaluate raw MNIST developmental programs."""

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
    "full30": (30., None, {}),
    "one30": (30., None, {"population": 1}),
    "evidence30": (30., None, {"evidence_policy": "full"}),
    "full60": (60., None, {}),
    "full-cpu": (150., 30., {}),
    "one-cpu": (150., 30., {"population": 1}),
}


def identity():
    return source_hashes() | {p.as_posix(): digest(p) for p in
                              (Path(__file__).relative_to(Path.cwd()), COST)}


def freeze(arms, output, dataset, smoke, setup):
    sources = identity()
    for name in arms:
        directory = output / name
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "frozen.json").exists():
            raise FileExistsError(directory / "frozen.json")
        seconds, cpu, options = ARMS[name]
        if smoke:
            seconds, cpu = 2., None
        started = perf_counter(), process_time()
        rows = data.training(dataset, data.SEED, "smoke" if smoke else "full")
        xs = tuple(rows[k].images for k in data.SPLITS)
        ys = tuple(evaluate.supervision(rows[k].labels) for k in data.SPLITS)
        run = learn_approx(xs, ys, seed=data.SEED, seconds=seconds, cpu_seconds=cpu,
                           started=started, name=name, **options)
        root = run.pop("program")
        records = {"model": {"task": "categorical", "program": to_data(root)},
                   "history": run.pop("history"), "edits": run.pop("edits"),
                   "language": {"definitions": run.pop("library"), "abstractions": run.pop("abstractions")},
                   "training": run | {"structure": structure(root), "setup": setup, "environment": environment()}}
        for key, value in records.items():
            write_json(directory / f"{key}.json", value)
        write_json(directory / "frozen.json",
                   {"seed": data.SEED, "seconds": seconds, "cpu_allowance": cpu, "options": options,
                    "selection": "minimum validation objective across start, 20%, 50%, 80%, and final protected checkpoints",
                    "split_rows": run["split_rows"], "sources": sources, "dataset_checksums": data.FILES,
                    "files": {f"{k}.json": digest(directory / f"{k}.json") for k in records}})
        (directory / "README.md").write_text(f"""# {name}

[Executable model](model.json), [checkpoints](history.json), [lineage edits](edits.json), [counters and configuration](training.json), [language](language.json), and [frozen checksums](frozen.json).
""")
        print(f"{name} wall {run['wall_seconds']:.2f}s CPU {run['cpu_seconds']:.2f}s "
              f"validation {run['metrics']['validation']}", flush=True)


def retrospective(arms, output, dataset, smoke):
    models = {}
    for name in arms:
        directory = output / name
        manifest = read_json(directory / "frozen.json")
        for file, expected in manifest["files"].items():
            if digest(directory / file) != expected:
                raise ValueError(f"Frozen file changed in {name}: {file}")
        expected_fit = data.SMOKE[0] if smoke else data.FULL[0]
        if manifest["split_rows"]["fit"] != expected_fit or manifest["dataset_checksums"] != data.FILES:
            raise ValueError(f"Frozen protocol differs in {name}")
        models[name] = from_data(read_json(directory / "model.json")["program"])
    training = data.training(dataset, data.SEED, "smoke" if smoke else "full")
    partitions = training | {"test": data.official_test(dataset)}
    aggregate = {}
    for name, root in models.items():
        plan = compile_native(root)
        quality = {}
        for split, rows in partitions.items():
            logits, cost = evaluate.scored_batches(plan, rows.images)
            targets = evaluate.supervision(rows.labels)
            quality[split] = measured_metrics(logits, targets, "categorical", plan.size_bytes, cost)
        timings = evaluate.latency(plan.predict, partitions["test"].images)
        aggregate[name] = {"metrics": quality, "inference": timings, "structure": structure(root)}
        write_json(output / name / "evaluation.json", aggregate[name])
        print(f"{name} test {quality['test']}", flush=True)
    write_json(output / "mnist_evaluation.json", aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=("full30", "one30", "evidence30", "full60"))
    parser.add_argument("--output", type=Path, default=Path("results/v8/mnist"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    setup = warmup()
    set_operation_costs(read_json(COST))
    if args.action == "train":
        freeze(args.arms, args.output, args.data, args.smoke, setup)
    else:
        retrospective(args.arms, args.output, args.data, args.smoke)


if __name__ == "__main__":
    main()
