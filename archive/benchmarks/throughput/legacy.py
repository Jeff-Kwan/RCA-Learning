"""Rerun the preserved v5.5 executable and time archived MNIST executables."""

import argparse
from collections import Counter
import cProfile
from pathlib import Path
import pstats
from statistics import median
import sys
from time import process_time
from zipfile import ZipFile

import numpy as np

from benchmarks.mnist import data, evaluate
from benchmarks.records import digest, environment, peak_rss_mib, read_json, write_json
from benchmarks.v7.common import COST, structure
from rca import native
from rca.approximate import warmup
from rca.representation import from_data


def exact(directory):
    archive, task = directory / "standalone.zip", directory / "task.npz"
    sys.path.insert(0, str(archive.resolve()))
    from rca_v55.learner import Config, learn
    from rca_v55.library import Library

    with np.load(task, allow_pickle=False) as loaded:
        x, y = (tuple(loaded[f"{name}_{split}"] for split in ("fit", "score", "validation"))
                for name in ("x", "y"))

    def once():
        result, costs = learn(x, (y,), ("bool",), Library(), Config(seconds=.52), task="smoke")
        return result[0] | costs

    one = once()
    elapsed, counts, phases, exact_runs = [], Counter(), Counter(), 0
    for _ in range(25):
        start = process_time()
        run = once()
        elapsed.append(process_time() - start)
        counts.update(run["counts"])
        phases.update(run["phases"])
        exact_runs += int(run["fit_validation_exact"])
    profiler = cProfile.Profile(timer=process_time)
    profiler.enable()
    for _ in range(5):
        once()
    profiler.disable()
    path = directory / "python.pstats"
    profiler.dump_stats(str(path))
    stats = pstats.Stats(profiler)
    top = sorted(({"function": k[2], "file": k[0], "line": k[1], "calls": row[1],
                   "self_cpu": row[2], "cumulative_cpu": row[3]} for k, row in stats.stats.items()),
                 key=lambda row: -row["self_cpu"])[:15]
    with ZipFile(archive) as source:
        from hashlib import sha256
        source_hashes = {n: sha256(source.read(n)).hexdigest() for n in source.namelist()}
    write_json(directory / "runtime.json", {"protocol": "standalone fixed Boolean exact synthesis, 64/64/64 rows",
               "repeats_unprofiled": len(elapsed), "profiled_repeats": 5,
               "unprofiled_cpu": elapsed, "cpu_seconds": sum(elapsed), "median_cpu_seconds": median(elapsed),
               "counts": dict(counts), "phase_cpu_sums": dict(phases), "exact": exact_runs,
               "profile_top": top, "example": one, "peak_rss_mib": peak_rss_mib(), "sources": source_hashes,
               "environment": environment(), "files": {p.name: digest(p) for p in (archive, task, path)}})
    print(f"v5.5: {exact_runs}/{len(elapsed)} exact, {median(elapsed)*1000:.2f} CPU ms median", flush=True)


def portable(directory, dataset):
    warmup()
    native.set_operation_costs(read_json(COST))
    split = data.training(dataset, data.SEED, "full")["validation"]
    targets = evaluate.supervision(split.labels)
    rows = {}
    for label, name in (("v6", "v6/direct"), ("v6.1", "v61/direct"), ("v6.1 bounded", "v61/bounded/direct"),
                        ("v6.5", "v65/mnist"), ("v7", "v7/mnist")):
        path = Path("results") / name
        model = path / "model.json"
        frozen = read_json(path / "frozen.json")
        assert digest(model) == frozen["files"]["model.json"]
        root = from_data(read_json(model)["program"])
        lowering = []
        for _ in range(5):
            start = process_time()
            plan = native.compile_native(root)
            lowering.append(process_time() - start)
        plain, profiled = [], []
        for _ in range(5):
            start = process_time()
            a = plan.run(split.images)
            plain.append(process_time() - start)
            start = process_time()
            b, cost = plan.run(split.images, profile=True)
            profiled.append(process_time() - start)
        np.testing.assert_array_equal(a, b)
        actual_hash = digest(Path(native.__file__))
        runtime_match = frozen["sources"].get("rca/native.py") == actual_hash
        rows[label] = {"model_path": str(model), "model_sha256": digest(model), "same_archived_native_source": runtime_match,
                       "active_native_sha256": actual_hash, "rows": len(targets), "native_bytes": plan.size_bytes,
                       "plain_cpu_seconds": plain, "cost_profiled_cpu_seconds": profiled, "lowering": lowering,
                       "median_plain_cpu_us_per_image": median(plain)*1e6/len(targets),
                       "median_profiled_cpu_us_per_image": median(profiled)*1e6/len(targets),
                       "estimated_cpu_us_per_image": cost, "validation_accuracy": float(np.mean(a.argmax(axis=1) ==
                                                                                                  targets.argmax(axis=1))),
                       "structure": structure(root), "inference": evaluate.latency(plan.predict, split.images)}
        print(label, rows[label]["median_plain_cpu_us_per_image"], runtime_match, flush=True)
    write_json(directory / "portable-runtime.json",
               {"protocol": "The same active runtime executes frozen programs on existing validation rows",
                "calibration_sha256": digest(COST), "environment": environment(), "versions": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("exact", "portable"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.mode == "exact":
        exact(args.directory)
    else:
        portable(args.directory, args.data)


if __name__ == "__main__":
    main()
