"""Frozen and integrated v8.1 verification policy comparisons."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
from benchmarks.v8.development import SIZES, observations
from benchmarks.v8.evidence_diagnostics import frozen_pairs, replay_data
from benchmarks.v8.organization import large_program, large_observations
from rca.approximate import learn_approx, metrics, warmup
from rca.evidence import paired_compare
from rca.incremental import Partition
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, term, to_data

ROOT = Path("results/v81/verification")
SEEDS = (59, 60, 61)
POLICIES = ("full", "reject", "two_sided")
REPLAY_ROWS = 16384
DEVELOPMENTAL_CEILING = .05
PREPARATION_REPEATS = 7
MNIST_MODEL = Path("results/v8/mnist/full-cpu/model.json")


def cases():
    known = frozen_pairs()
    parent = known["small_harm"][0]
    close = term("affine", term("at", 0), .77, 0.)
    return {name: (reference, candidate, 0.) for name, (reference, candidate) in known.items()} | {
        "developmental_deterioration": (parent, close, DEVELOPMENTAL_CEILING)
    }


def frozen_replay(output):
    paths = (Path(__file__), Path("rca/evidence.py"), Path("rca/incremental.py"), Path("rca/native.py"),
             Path("benchmarks/v8/evidence_diagnostics.py"), Path("benchmarks/v8/organization.py"), COST)
    protocol = output / "replay_protocol.json"
    write_json(protocol, {"seeds": SEEDS, "rows": REPLAY_ROWS, "policies": POLICIES,
                          "sources": {str(path.absolute().relative_to(Path.cwd())): digest(path) for path in paths},
                          "reference_cases": {name: {"parent": to_data(old), "candidate": to_data(new),
                                                     "early_rejection_threshold": threshold}
                                              for name, (old, new, threshold) in cases().items()}})
    recordings = []
    for seed in SEEDS:
        x, y = replay_data(seed, REPLAY_ROWS, 11)
        for index, (label, (parent, candidate, ceiling)) in enumerate(cases().items()):
            prepared_at = process_time()
            reference, proposed = (compile_native(node) for node in (parent, candidate))
            preparation = process_time() - prepared_at

            def block(rows):
                old, old_cost = reference.run(x[rows], profile=True)
                new, new_cost = proposed.run(x[rows], profile=True)
                loss_delta = (new - y[rows])**2 - (old - y[rows])**2
                return loss_delta, .002 * (new_cost - old_cost)

            arms = {}
            first = (seed + index) % len(POLICIES)
            for policy in (*POLICIES[first:], *POLICIES[:first]):
                started = process_time()
                result = paired_compare(block, len(x), policy=policy, reject_threshold=ceiling,
                                        offset=.02 * (proposed.size_bytes - reference.size_bytes) / 65536)
                arms[policy] = result.as_dict() | {"comparison_cpu_seconds": process_time() - started}
            recordings.append({"seed": seed, "case": label, "reject_threshold": ceiling,
                               "preparation_cpu_seconds": preparation, "arms": arms})
    summary = {}
    for policy in POLICIES:
        record = Counter()
        for row in recordings:
            candidate, full = (row["arms"][mode] for mode in (policy, "full"))
            record["observations"] += candidate["observations"]
            record["comparison_cpu_seconds"] += candidate["comparison_cpu_seconds"]
            record["decision_sign_agreement"] += candidate["decision"] == full["decision"]
            early = not candidate["complete"]
            record["early_rejections"] += early and candidate["decision"] == "unfavorable"
            record["early_favorable"] += early and candidate["decision"] == "favorable"
            record["false_early_rejection"] += (early and candidate["decision"] == "unfavorable"
                                               and full["mean"] < row["reject_threshold"])
            record["false_early_favorable"] += early and candidate["decision"] == "favorable" and full["mean"] >= 0.
        summary[policy] = dict(record)
    path = output / "frozen_replay.json"
    write_json(path, {"protocol_sha256": digest(protocol), "seeds": SEEDS, "rows": REPLAY_ROWS,
                      "environment": environment(), "policies": summary, "comparisons": recordings})
    for policy, row in summary.items():
        print(policy, row, flush=True)


def preparation_trial(root, replacement, x, *, reuse):
    prepared_at = process_time()
    reference, prepared = (compile_native(node) for node in (root, replacement))
    lower_cpu = process_time() - prepared_at
    execution_cpu = 0.
    observations = []
    for bounds in (slice(0, 256), slice(256, 512), slice(512, 2048), slice(2048, len(x))):
        if bounds.start >= bounds.stop:
            continue
        if reuse:
            block_plan = prepared
        else:
            clock = process_time()
            block_plan = compile_native(replacement)
            lower_cpu += process_time() - clock
        clock = process_time()
        partition = Partition(x[bounds], capacity=0)
        partition.reset(root, reference.run(partition.x))
        output, size, cost = partition.measure(root, (), replacement, replacement, plan=block_plan)
        execution_cpu += process_time() - clock
        observations.append((output, size, cost))
    return {"lower_seconds": lower_cpu, "execute_seconds": execution_cpu}, observations


def preparation_replay(output):
    synthetic = large_program()
    sample, _ = large_observations(59, 0, synthetic)
    mnist = from_data(read_json(MNIST_MODEL)["program"])
    rng = np.random.default_rng(59)
    pixels = rng.integers(0, 256, (4096, 28, 28), dtype=np.uint8)
    cases = {"structural": (synthetic, term("combine", synthetic, term("scalar", .0001)), sample),
             "mnist_shape": (mnist, term("combine", mnist, term("scores", (.01,) * 10)), pixels)}
    report = {}
    for label, (parent, candidate, x) in cases.items():
        timings = {False: [], True: []}
        for i in range(PREPARATION_REPEATS):
            results = {}
            for reuse in (bool(i % 2), not bool(i % 2)):
                timing, results[reuse] = preparation_trial(parent, candidate, x, reuse=reuse)
                timings[reuse].append(timing)
            for (old, size_a, cost_a), (new, size_b, cost_b) in zip(results[False], results[True], strict=True):
                np.testing.assert_array_equal(old, new)
                assert size_a == size_b and cost_a == cost_b
        report[label] = {"observations": len(x), "candidate_size_bytes": compile_native(candidate).size_bytes,
                         "modes": {name: {"runs": timings[reuse],
                                          "plan_preparations": 2 if reuse else 2 + len(results[reuse]),
                                          "median_lower_seconds": median(r["lower_seconds"] for r in timings[reuse]),
                                          "median_execute_seconds": median(r["execute_seconds"] for r in timings[reuse]),
                                          "median_total_seconds": median(sum(r.values()) for r in timings[reuse])}
                                   for reuse, name in ((False, "repeated"), (True, "reused"))}}
    write_json(output / "preparation_replay.json", {"source_model_sha256": digest(MNIST_MODEL), "cases": report})


def sources():
    names = (Path(__file__), Path("benchmarks/v8/development.py"), COST, *sorted(Path("rca").glob("*.py")))
    return {str(path.absolute().relative_to(Path.cwd())): digest(path) for path in names}


def train(output, cpu_seconds, wall_factor, setup):
    protocol = {"seeds": list(SEEDS), "policies": list(POLICIES), "development": "greedy",
                "fit_policy": "progressive", "generator": "v8 simple", "partitions": list(SIZES),
                "cpu_allowance_seconds": cpu_seconds, "wall_allowance_seconds": wall_factor * cpu_seconds,
                "sources": sources(), "environment": environment(), "setup": setup}
    protocol_path = output / "learning_protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Use a fresh output directory for training. Found {protocol_path}")
    write_json(protocol_path, protocol)
    for index, seed in enumerate(SEEDS):
        for policy in (*POLICIES[index:], *POLICIES[:index]):
            started = perf_counter(), process_time()
            inputs, targets = zip(*(observations("simple", seed, split) for split in range(4)), strict=True)
            result = learn_approx(inputs, targets, task="mse", name=f"verification-{seed}-{policy}", seed=seed,
                                  seconds=wall_factor * cpu_seconds, cpu_seconds=cpu_seconds, started=started,
                                  verification=policy, development="greedy")
            directory = output / f"{seed}-{policy}"
            directory.mkdir()
            frozen = {"model": {"program": to_data(result.pop("program")), "task": "mse"},
                      "language": {"definitions": result.pop("library"), "abstractions": result.pop("abstractions")},
                      "training": result}
            for name, record in frozen.items():
                write_json(directory / f"{name}.json", record)
            write_json(directory / "frozen.json", {"protocol_sha256": digest(protocol_path),
                                                    "files": {f"{key}.json": digest(directory / f"{key}.json")
                                                              for key in frozen}})
            (directory / "README.md").write_text(
                f"# Seed {seed}, {policy} comparison\n\n"
                "[Model](model.json) · [Training](training.json) · [Language](language.json) · [Checksums](frozen.json)\n")
            print(seed, policy, f"{result['cpu_seconds']:.3f} CPU s", result["metrics"]["validation"], flush=True)


def retrospective(output):
    protocol_path = output / "learning_protocol.json"
    protocol = read_json(protocol_path)
    if protocol["sources"] != sources():
        raise ValueError("Current sources differ from the frozen verification comparison")
    directories = [(seed, policy, output / f"{seed}-{policy}")
                   for seed in protocol["seeds"] for policy in protocol["policies"]]
    for seed, policy, directory in directories:
        record = read_json(directory / "frozen.json")
        if record["protocol_sha256"] != digest(protocol_path) or any(
                digest(directory / file) != expected for file, expected in record["files"].items()):
            raise ValueError(f"Frozen experiment changed in {directory}")
    report = {}
    for seed, policy, directory in directories:
        result = read_json(directory / "training.json")
        model = from_data(read_json(directory / "model.json")["program"])
        final = metrics(model, *observations("simple", seed, 4), "mse")
        before = result["history"][0]["validation"]["objective"]
        after = result["metrics"]["validation"]["objective"]
        report[directory.name] = {"seed": seed, "policy": policy, "heldout": final,
                                  "objective_gain_per_cpu_s": (before - after) / result["cpu_seconds"],
                                  "counts": result["counts"], "phases": result["phases"],
                                  "incremental": result["incremental"],
                                  "cpu_seconds": result["cpu_seconds"], "wall_seconds": result["wall_seconds"],
                                  "organization": structure(model), "termination": result["termination"],
                                  "peak_rss_mib": result["peak_rss_mib"],
                                  "history": [point | {"program": None} for point in result["history"]]}
    write_json(output / "learning.json", report)
    plot_learning(output, report)


def plot_learning(output, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), layout="constrained")
    labels = {"full": "Full scoring", "reject": "Reject then score", "two_sided": "Two-sided screening"}
    for i, policy in enumerate(POLICIES):
        runs = [record for record in report.values() if record["policy"] == policy]
        for run in runs:
            trace = run["history"]
            axes[0].plot([point["cpu_seconds"] for point in trace],
                         [point["validation"]["objective"] for point in trace],
                         marker=".", alpha=.8 if run["seed"] == SEEDS[0] else .25,
                         color=f"C{i}", label=labels[policy] if run["seed"] == SEEDS[0] else None)
        rows = [run["counts"].get("comparative_observations", 0) / 1e6 for run in runs]
        axes[1].scatter([i] * len(rows), rows, color=f"C{i}")
    axes[0].set(xlabel="Training CPU seconds", ylabel="Validation objective", yscale="log")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(xticks=range(len(POLICIES)), xticklabels=[labels[policy] for policy in POLICIES],
                ylabel="Comparative observations (millions)")
    axes[1].tick_params(axis="x", labelrotation=12, labelsize=8)
    for axis in axes:
        axis.grid(alpha=.25)
    figure.savefig(output / "learning.png", dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "train", "evaluate", "run"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--cpu-seconds", type=float, default=6.)
    parser.add_argument("--wall-factor", type=float, default=6.)
    args = parser.parse_args()
    if args.cpu_seconds <= .25 or args.wall_factor < 1.:
        parser.error("Use a positive CPU allowance and a wall factor of at least one.")
    args.output.mkdir(parents=True, exist_ok=True)
    setup = warmup()
    set_operation_costs(read_json(COST))
    if args.action in ("replay", "run"):
        frozen_replay(args.output)
        preparation_replay(args.output)
    if args.action in ("train", "run"):
        train(args.output, args.cpu_seconds, args.wall_factor, setup)
    if args.action in ("evaluate", "run"):
        retrospective(args.output)


if __name__ == "__main__":
    main()
