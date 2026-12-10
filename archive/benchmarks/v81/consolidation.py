"""Service a frozen nonadjacent shared-guard group through the common agenda."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
from benchmarks.v8.organization import large_observations, large_program
from rca.approximate import learn_approx, metrics, warmup
from rca.native import set_operation_costs
from rca.representation import from_data, to_data

ROOT = Path("results/v81/consolidation")
SEEDS = (59, 60, 61)
SCOPES = ("local", "global")


def train(output, seconds, wall_factor, setup):
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Use a fresh output directory. Found {protocol_path}")
    initial = large_program()
    paths = (Path(__file__), Path("benchmarks/v8/organization.py"), COST, *sorted(Path("rca").glob("*.py")))
    sources = {str(path.absolute().relative_to(Path.cwd())): digest(path) for path in paths}
    write_json(protocol_path, {"description": "v8 frozen nonadjacent shared-guard diagnostic",
                               "seed": SEEDS, "scopes": SCOPES, "initial_program": to_data(initial),
                               "cpu_seconds_per_run": seconds, "wall_seconds_per_run": seconds * wall_factor,
                               "split_rows": [2048] * 5, "development": "greedy", "verification": "reject",
                               "sources": sources, "environment": environment(), "native_setup": setup})
    for seed in SEEDS:
        for scope in SCOPES:
            started = perf_counter(), process_time()
            x, y = zip(*(large_observations(seed, i, initial) for i in range(4)), strict=True)
            result = learn_approx(x, y, task="mse", name=f"consolidation-{seed}-{scope}", seed=seed,
                                  seconds=seconds * wall_factor, cpu_seconds=seconds, started=started,
                                  development="greedy", verification="reject",
                                  initial_program=initial, consolidation_only=True,
                                  consolidation_scope=scope, abstract=False)
            directory = output / f"{seed}-{scope}"
            directory.mkdir()
            records = {"model": {"program": to_data(result.pop("program")), "task": "mse"}, "training": result}
            for key, record in records.items():
                write_json(directory / f"{key}.json", record)
            write_json(directory / "frozen.json", {"protocol_sha256": digest(protocol_path),
                                                    "files": {f"{k}.json": digest(directory / f"{k}.json")
                                                              for k in records}})
            (directory / "README.md").write_text(f"# Seed {seed}, {scope} scope\n\n"
                                               "[Model](model.json) · [Training and agenda trace](training.json) · "
                                               "[Checksums](frozen.json)\n")
            print(seed, scope, f"{result['cpu_seconds']:.3f} CPU s", result["metrics"]["validation"], flush=True)


def retrospective(output):
    protocol_path = output / "protocol.json"
    protocol = read_json(protocol_path)
    for name, value in protocol["sources"].items():
        if digest(Path(name)) != value:
            raise ValueError(f"Source changed after freeze: {name}")
    directories = [(seed, scope, output / f"{seed}-{scope}") for seed in protocol["seed"] for scope in protocol["scopes"]]
    for seed, scope, directory in directories:
        record = read_json(directory / "frozen.json")
        if record["protocol_sha256"] != digest(protocol_path) or any(
                digest(directory / file) != expected for file, expected in record["files"].items()):
            raise ValueError(f"Frozen models changed in {directory}")
    summary = {}
    before = from_data(protocol["initial_program"])
    for seed, scope, directory in directories:
        result = read_json(directory / "training.json")
        model = from_data(read_json(directory / "model.json")["program"])
        heldout = large_observations(seed, 4, before)
        summary[directory.name] = {
            "seed": seed, "scope": scope, "before": metrics(before, *heldout, "mse"),
            "heldout": metrics(model, *heldout, "mse"), "structure": structure(model),
            "cpu_seconds": result["cpu_seconds"], "wall_seconds": result["wall_seconds"],
            "termination": result["termination"], "counts": result["counts"], "phases": result["phases"],
            "edits": [edit.get("consolidation") for edit in result["edits"] if edit.get("consolidation")],
            "agenda": result.get("agenda", {}), "arm_path": directory.name,
        }
    write_json(output / "consolidation.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "run"), nargs="?", default="run")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--cpu-seconds", type=float, default=.85)
    parser.add_argument("--wall-factor", type=float, default=6.)
    args = parser.parse_args()
    if args.cpu_seconds <= .25 or args.wall_factor < 1.:
        parser.error("Use a positive CPU allowance and a wall factor of at least one.")
    args.output.mkdir(parents=True, exist_ok=True)
    setup = warmup()
    set_operation_costs(read_json(COST))
    if args.action in ("train", "run"):
        train(args.output, args.cpu_seconds, args.wall_factor, setup)
    if args.action in ("evaluate", "run"):
        retrospective(args.output)


if __name__ == "__main__":
    main()
