"""Run a 30-CPU-second raw MNIST trajectory and score its frozen programs."""

import argparse
import inspect
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.mnist import data, evaluate
from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
import rca
from rca import approximate as approx, native, representation

TICKS = (1., 5., 10., 20., 30.)


def training_arrays(dataset):
    split = data.training(dataset, data.SEED, "full")
    return (tuple(split[k].images for k in data.SPLITS),
            tuple(evaluate.supervision(split[k].labels) for k in data.SPLITS))


def train(out, dataset, version, profile):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "frozen.json").exists():
        raise FileExistsError(out / "frozen.json")
    warmup = approx.warmup()
    native.set_operation_costs(read_json(COST))
    legacy = "checkpoints" not in inspect.signature(approx.learn_approx).parameters
    if legacy:
        approx.CHECKPOINTS = tuple(t / 30. for t in TICKS[:-1])
        original = approx.ApproximateSearch.checkpoint

        def capture(self, *args):
            result = original(self, *args)
            row = self.history[-1]
            row["counts"] = dict(self.counts)
            row["phases"] = {k: dict(v) for k, v in self.budget.phases.items()}
            row["peak_rss_mib"] = approx.peak_rss()
            return result

        approx.ApproximateSearch.checkpoint = capture
    tracer = None
    if profile:
        from .instrument import Monitor
        tracer = Monitor()
        tracer.install()
    started = perf_counter(), process_time()
    try:
        xs, ys = training_arrays(dataset)
        options = {} if legacy else {"checkpoints": TICKS}
        result = approx.learn_approx(xs, ys, started=started, seed=data.SEED,
                                     name="throughput", seconds=240., cpu_seconds=30., **options)
    finally:
        if tracer:
            tracer.stop()
    result.pop("program")
    history = result.pop("history")
    result.pop("last_checkpoint", None)
    for field in ("library", "abstractions", "edits"):
        result.pop(field, None)
    if legacy:
        labels = (0., *TICKS)
        for label, row in zip(labels, history):
            row["scheduled"] = label
    paths = []
    for i, row in enumerate(history):
        if "program" not in row:
            raise ValueError(f"{version} checkpoint doesn't include an executable")
        stem = f"{i:02}"
        model = {"task": "categorical", "program": row.pop("program")}
        for key in ("developing_program", "selected_program"):
            row.pop(key, None)
        write_json(out / f"{stem}-model.json", model)
        write_json(out / f"{stem}-record.json", row)
        paths.extend((f"{stem}-model.json", f"{stem}-record.json"))
        print(f"{version} {row['scheduled']}: {row['cpu_seconds']:.2f} CPU s", flush=True)
    write_json(out / "training.json", result)
    paths.append("training.json")
    if tracer:
        write_json(out / "profile.json", tracer.record())
        tracer.profiler.dump_stats(str(out / "python.pstats"))
        paths.extend(("profile.json", "python.pstats"))
    source = Path(rca.__file__).parent
    write_json(out / "frozen.json", {"version": version, "profiled": profile,
               "sources": {p.name: digest(p) for p in sorted(source.glob("*.py"))},
               "harness_sha256": digest(Path(__file__)), "calibration_sha256": digest(COST),
               "dataset_checksums": data.FILES, "seed": data.SEED, "setup": warmup,
               "environment": environment(), "files": {p: digest(out / p) for p in paths}})


def score(out, dataset):
    frozen = read_json(out / "frozen.json")
    for filename, expected in frozen["files"].items():
        if digest(out / filename) != expected:
            raise ValueError(f"Changed frozen artifact: {filename}")
    if frozen["dataset_checksums"] != data.FILES or frozen["calibration_sha256"] != digest(COST):
        raise ValueError("Dataset or calibration changed")
    approx.warmup()
    native.set_operation_costs(read_json(COST))
    train, ys = training_arrays(dataset)
    test = data.official_test(dataset)
    test_y = evaluate.supervision(test.labels)
    rows = []
    for path in sorted(out.glob("*-model.json")):
        root = representation.from_data(read_json(path)["program"])
        row = read_json(out / path.name.replace("model", "record"))
        plan = native.compile_native(root)
        row.update(test=approx.metrics(root, test.images, test_y, "categorical"),
                   structure=structure(root), inference=evaluate.latency(plan.predict, test.images))
        if "fit" not in row:
            row["fit"] = approx.metrics(root, train[0], ys[0], "categorical")
        rows.append(row)
        print(f"{frozen['version']} at {row['cpu_seconds']:.2f}: {row['test']['accuracy']:.3%}", flush=True)
    write_json(out / "evaluation.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--version", default="v8.5")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.action == "train":
        train(args.output, args.data, args.version, args.profile)
    else:
        score(args.output, args.data)


if __name__ == "__main__":
    main()
