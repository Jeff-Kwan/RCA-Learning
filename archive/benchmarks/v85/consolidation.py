"""Repeat the supplied global shared-guard protocol on RCA v8.5."""

import argparse
from pathlib import Path
from statistics import median
from time import process_time

from benchmarks.records import digest, read_json, write_json
from benchmarks.v81.consolidation import retrospective, train
from benchmarks.v7.common import COST, structure
from benchmarks.v8.organization import large_observations
from rca.approximate import metrics, warmup
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, replace, to_data


def stages(output):
    protocol = read_json(output / "protocol.json")
    all_stages = {}
    initial = from_data(protocol["initial_program"])
    for seed in protocol["seed"]:
        x, y = large_observations(seed, 4, initial)
        for scope in protocol["scopes"]:
            arm = f"{seed}-{scope}"
            directory = output / arm
            trace = read_json(directory / "training.json")
            program = initial
            replay = []

            def measure(root):
                plan = compile_native(root)
                plan.run(x)
                samples = []
                for _ in range(5):
                    start = process_time()
                    plan.run(x)
                    samples.append(1e6 * (process_time() - start) / len(x))
                return {"heldout": metrics(root, x, y, "mse"), "measured_cpu_us_per_row": median(samples),
                        "structure": structure(root), "program": to_data(root)}

            replay.append(measure(program))
            for edit in trace["edits"]:
                if not edit.get("consolidation"):
                    continue
                cursor = program
                for slot in edit["path"]:
                    cursor = cursor.args[slot]
                if cursor != from_data(edit["original"]):
                    raise ValueError(f"Consolidation trace diverged before {arm} edit {edit['id']}")
                program = replace(program, tuple(edit["path"]), from_data(edit["replacement"]))
                replay.append({**measure(program), "at_learning_cpu_seconds": edit["cpu_seconds"],
                               "promoted": edit["promoted"], **edit["consolidation"]})
            all_stages[arm] = {"stages": replay, "learning_cpu_seconds": trace["cpu_seconds"],
                               "wall_seconds": trace["wall_seconds"], "phases": trace["phases"]}
    write_json(output / "stages.json", {"protocol_sha256": digest(output / "protocol.json"), "arms": all_stages})
    (output / "README.md").write_text(
        "# Supplied shared-guard consolidation\n\n[Matched historical protocol](protocol.json), "
        "[held-out evaluation](consolidation.json), and [before and after stages](stages.json). "
        "Each arm holds its protected executable and learning trace. The stages reconstruct the actual "
        "accepted edits from the frozen development trace.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-seconds", type=float, default=.85)
    parser.add_argument("--wall-factor", type=float, default=12.)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    setup = warmup()
    set_operation_costs(read_json(COST))
    train(args.output, args.cpu_seconds, args.wall_factor, setup)
    retrospective(args.output)
    stages(args.output)


if __name__ == "__main__":
    main()
