"""Train one continuing raw MNIST trajectory, then evaluate its frozen checkpoints."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.mnist import data, evaluate
from benchmarks.mnist.__main__ import source_hashes
from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
from rca.approximate import LearningSession, learn_approx, measured_metrics, warmup
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, to_data


TICKS = (10., 30., 60., 120., 300.)


def train(output, dataset, ticks, factor, smoke, ordinary, setup):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "frozen.json").exists():
        raise FileExistsError(output / "frozen.json")
    sources = source_hashes()
    started = perf_counter(), process_time()
    partitions = data.training(dataset, data.SEED, "smoke" if smoke else "full")
    xs = tuple(partitions[name].images for name in data.SPLITS)
    ys = tuple(evaluate.supervision(partitions[name].labels) for name in data.SPLITS)
    checkpoints = []

    def freeze_checkpoint(record, session):
        name = f"{len(checkpoints):02d}"
        state_path = output / f"{name}-session.pkl"
        tracked = (f"{name}-model.json", f"{name}-record.json", f"{name}-language.json", state_path.name)
        write_json(output / tracked[0], {"task": "categorical", "program": record["program"]})
        write_json(output / tracked[1], record)
        search = session.search
        write_json(output / tracked[2], {"definitions": search.library.snapshot(),
                                         "abstractions": search.library.language.snapshot()})
        wall, cpu = perf_counter(), process_time()
        session.save(state_path)
        checkpoints.append({"name": name, "scheduled": record["scheduled"], "cpu_seconds": record["cpu_seconds"],
                            "files": tracked, "save_wall_seconds": perf_counter() - wall,
                            "save_cpu_seconds": process_time() - cpu, "session_bytes": state_path.stat().st_size})
        print(f"{record['scheduled']} at {record['cpu_seconds']:.2f} CPU s, "
              f"{record['wall_seconds']:.2f} wall s, validation {record['validation']['accuracy']:.4f}", flush=True)

    session = LearningSession()
    result = learn_approx(xs, ys, session=session, started=started, seed=data.SEED, name="mnist",
                          seconds=factor * ticks[-1], cpu_seconds=ticks[-1], ordinary_only=ordinary,
                          checkpoints=ticks, on_checkpoint=freeze_checkpoint)
    selected = result.pop("program")
    write_json(output / "model.json", {"task": "categorical", "program": to_data(selected)})
    write_json(output / "training.json", result | {"environment": environment(), "warmup": setup})
    files = ["model.json", "training.json", *(f for row in checkpoints for f in row["files"])]
    write_json(output / "frozen.json", {
        "seed": data.SEED, "sources": sources, "benchmark_sha256": digest(Path(__file__)),
        "cost_sha256": digest(COST), "dataset_checksums": data.FILES, "ordinary_only": ordinary,
        "split_rows": result["split_rows"], "cpu_allowance": ticks[-1], "wall_allowance": factor * ticks[-1],
        "checkpoints": checkpoints, "files": {f: digest(output / f) for f in files},
    })


def retrospective(output, dataset, smoke):
    frozen = read_json(output / "frozen.json")
    for name, expected in frozen["files"].items():
        if digest(output / name) != expected:
            raise ValueError(f"Frozen record changed: {name}")
    if frozen["dataset_checksums"] != data.FILES or frozen["cost_sha256"] != digest(COST):
        raise ValueError("MNIST dataset or cost calibration changed")
    if frozen["split_rows"]["fit"] != (data.SMOKE if smoke else data.FULL)[0]:
        raise ValueError("The evaluation split protocol must match training")
    inputs = data.official_test(dataset)
    targets = evaluate.supervision(inputs.labels)
    report = []
    for row in frozen["checkpoints"]:
        name = row["name"]
        root = from_data(read_json(output / f"{name}-model.json")["program"])
        record = read_json(output / f"{name}-record.json")
        plan = compile_native(root)
        values, cost = evaluate.scored_batches(plan, inputs.images)
        test = measured_metrics(values, targets, "categorical", plan.size_bytes, cost)
        report.append({"name": name, "scheduled": row["scheduled"], "cpu_seconds": record["cpu_seconds"],
                       "wall_seconds": record["wall_seconds"], "fit": record["fit"],
                       "validation": record["validation"], "test": test, "promotion": record["score"],
                       "coverage": record["coverage"], "counts": record["counts"],
                       "peak_rss_mib": record["peak_rss_mib"], "structure": structure(root),
                       "inference": evaluate.latency(plan.predict, inputs.images)})
        print(f"{row['scheduled']}: {test['accuracy']:.4f} test accuracy", flush=True)
    write_json(output / "evaluation.json", report)
    plot(report, output / "curves.png")


def plot(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    cpu = [r["cpu_seconds"] for r in report]
    size = [r["test"]["size_bytes"] / 1024 for r in report]
    for split, label in (("test", "Official test"), ("validation", "Validation"), ("fit", "Fit")):
        accuracy = [r[split]["accuracy"] * 100 for r in report]
        axes[0].plot(cpu, accuracy, "o-", label=label)
        axes[1].plot(size, accuracy, "o-", label=label)
    axes[0].set(xlabel="Learning CPU seconds", ylabel="Accuracy (%)")
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="Deployed program (KiB)", ylabel="Accuracy (%)")
    axes[2].plot(cpu, [r["coverage"].get("recipe_slots", 0) for r in report], "o-", label="Ordinary recipe slots")
    axes[2].plot(cpu, [r["counts"].get("ordinary_screened", 0) for r in report],
                 "o-", label="Ordinary pilot screens")
    axes[2].set(xlabel="Learning CPU seconds", ylabel="Cumulative investigations")
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=.25)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, default=Path("results/v85/mnist"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=float, nargs="+", default=TICKS)
    parser.add_argument("--wall-factor", type=float, default=8.)
    parser.add_argument("--ordinary-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    setup = warmup()
    set_operation_costs(read_json(COST))
    if args.action == "train":
        ticks = tuple(sorted(set(args.checkpoints)))
        if ticks[0] <= 0:
            parser.error("Checkpoints must have positive CPU times")
        train(args.output, args.data, ticks, args.wall_factor, args.smoke, args.ordinary_only, setup)
    else:
        retrospective(args.output, args.data, args.smoke)


if __name__ == "__main__":
    main()
