"""Run the full approximate learner on the frozen 48-read pure interactions."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v82.docking_diagnostics import SEEDS, variant
from rca.approximate import learn_approx, metrics, warmup
from rca.native import set_operation_costs
from rca.representation import from_data, subterms, to_data

CASES = {"xor_distractors": "boolean", "product_distractors": "mse"}
PARTITIONS = ((0, 1024), (2, 1024), (3, 1024), (4, 512))


def task_pair(node, op):
    for n in subterms(node):
        if n.op != op:
            continue
        cols = {read.args[0] for read in subterms(n) if read.op in ("at", "read")}
        if cols == {0, 1}:
            return True
    return False


def run(output, cpu, seeds):
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol.json"
    if protocol.exists():
        raise FileExistsError(protocol)
    write_json(protocol, {"harness_sha256": digest(Path(__file__)), "environment": environment(),
                          "sources": {p.as_posix(): digest(p) for p in sorted(Path("rca").glob("*.py"))},
                          "dataset_generator_sha256": digest(Path("benchmarks/v82/docking_diagnostics.py")),
                          "cases": CASES, "seeds": seeds, "partitions": PARTITIONS, "test_split": 1,
                          "cpu_allowance": cpu, "options": "Same learner settings and no supplied definitions."})
    setup = warmup()
    set_operation_costs(read_json(Path("results/v8/language_transfer.json"))["setup"]["native"]["operation_cost_us"])
    trained = []
    for case, task in CASES.items():
        for seed in seeds:
            started = perf_counter(), process_time()
            data = [variant(case, seed, split) for split, _ in PARTITIONS]
            xs = [x[:rows] for (x, _), (_, rows) in zip(data, PARTITIONS, strict=True)]
            ys = [y[:rows] for (_, y), (_, rows) in zip(data, PARTITIONS, strict=True)]
            result = learn_approx(xs, ys, task=task, seed=seed, name=f"{case}-{seed}", started=started,
                                  seconds=cpu * 12, cpu_seconds=cpu)
            root = result["program"]
            op = "xor" if task == "boolean" else "mul"
            row = {key: result[key] for key in ("cpu_seconds", "wall_seconds", "metrics", "counts", "phases",
                                                "coverage", "history", "termination")}
            row.update(case=case, task=task, seed=seed, target_pair_in_executable=task_pair(root, op),
                       program=to_data(root))
            print(case, seed, row["metrics"]["validation"]["loss"], row["target_pair_in_executable"], flush=True)
            trained.append(row)
    frozen = output / "frozen.json"
    write_json(frozen, {"protocol_sha256": digest(protocol), "arms": trained})
    archived = read_json(frozen)
    assert archived["protocol_sha256"] == digest(protocol)
    for row in archived["arms"]:
        x, y = variant(row["case"], row["seed"], 1)
        row["heldout"] = metrics(from_data(row["program"]), x, y, row["task"])
    write_json(output / "interactions.json",
               {"frozen_sha256": digest(frozen), "warmup": setup, "arms": archived["arms"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-seconds", type=float, default=4.)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    run(args.output, args.cpu_seconds, args.seeds)


if __name__ == "__main__":
    main()
