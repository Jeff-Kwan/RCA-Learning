"""Matched-CPU comparison of v8.1 developmental trajectories."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
from benchmarks.v8.development import SEEDS, SIZES, SPLITS, THRESHOLDS, barrier_reference, observations
from rca.approximate import learn_approx, metrics, warmup
from rca.native import set_operation_costs
from rca.representation import from_data, to_data

ROOT = Path("results/v81/trajectories")
MODES = ("greedy", "nonmonotonic", "dynamic")
CASES = ("simple", "nested", "local_barrier")


def variants(seeds):
    return [{"problem": case, "seed": seed, "mode": mode,
             "name": f"{case}-{seed}-{mode}"}
            for case in CASES for seed in (seeds if case == "simple" else seeds[:1]) for mode in MODES]


def protocol_for(cpu, wall, seeds):
    files = sorted((*Path("rca").glob("*.py"), Path(__file__).resolve().relative_to(Path.cwd()),
                    Path("benchmarks/v8/development.py"), COST))
    return {"cpu_seconds": cpu, "wall_seconds": wall, "seeds": list(seeds),
            "split_rows": dict(zip(SPLITS, SIZES, strict=True)), "thresholds": THRESHOLDS,
            "cases": variants(seeds), "sources": {p.as_posix(): digest(p) for p in files},
            "verification": "reject", "dynamic_capacity": 4}


def freeze(output, protocol):
    setup = warmup()
    set_operation_costs(read_json(COST))
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Existing trajectory protocol differs")
    write_json(protocol_path, protocol)
    write_json(output / "local_barrier.json", barrier_reference(protocol["seeds"][0]))
    env = environment()
    for arm in protocol["cases"]:
        problem, seed, mode, name = (arm[k] for k in ("problem", "seed", "mode", "name"))
        directory = output / name
        directory.mkdir(exist_ok=True)
        if (directory / "frozen.json").exists():
            continue
        started = perf_counter(), process_time()
        xs, ys = zip(*(observations(problem, seed, split) for split in range(4)), strict=True)
        result = learn_approx(xs, ys, task="mse", name=name, seed=seed, started=started,
                              seconds=protocol["wall_seconds"], cpu_seconds=protocol["cpu_seconds"],
                              development=mode, verification=protocol["verification"])
        expression = result.pop("program")
        language = {"definitions": result.pop("library"), "abstractions": result.pop("abstractions")}
        contents = {"model.json": {"task": "mse", "program": to_data(expression)},
                    "training.json": result, "language.json": language}
        for file, value in contents.items():
            write_json(directory / file, value)
        write_json(directory / "frozen.json", {"arm": arm, "generic_warmup": setup, "environment": env,
                                              "protocol_sha256": digest(protocol_path),
                                              "files": {file: digest(directory / file) for file in contents}})
        (directory / "README.md").write_text(f"# {name}\n\n[Program](model.json), [training](training.json), "
                                              "[language](language.json), and [checksums](frozen.json).\n")
        result_val = result["metrics"]["validation"]
        print(f"{name} {result['cpu_seconds']:.2f}s CPU / {result['wall_seconds']:.2f}s wall "
              f"validation MSE {result_val['loss']:.5g}", flush=True)


def uphill_ancestry(events, edits):
    actions = {"continuation", "fork", "provisional", "rollback"}
    graph = {event["id"]: event for event in events if event["event"] in actions}
    changes = {edit["id"]: edit for edit in edits if "id" in edit}
    results = []
    for event in events:
        if event["event"] != "promotion":
            continue
        current, route = graph.get(event["id"]), []
        while current is not None:
            route.append(current)
            current = graph.get(current.get("parent"))
        route.reverse()
        climbs = [row for row in route if row.get("delta", 0.) > 1e-8]
        if climbs:
            worst = max(climbs, key=lambda row: row["delta"])
            results.append({"promotion": event, "strongest_deterioration": worst,
                            "lineage": [r["id"] for r in route],
                            "developmental_edits": [changes[r["id"]] for r in route[route.index(worst):]
                                                    if r["id"] in changes]})
    return results


def occupancy_time(population):
    """Account occupancy in CPU charged to active trajectories."""
    spent = sum(row["cpu"] for row in population["trajectories"])
    times = Counter()
    since, count = 0., 1
    for event in population["trace"]:
        times[count] += event["cpu"] - since
        since, count = event["cpu"], event["active"]
    times[count] += spent - since
    return dict(times)


def evaluate(output):
    path = output / "protocol.json"
    protocol = read_json(path)
    if protocol != protocol_for(protocol["cpu_seconds"], protocol["wall_seconds"], protocol["seeds"]):
        raise ValueError("Frozen protocol source or generator changed")
    for arm in protocol["cases"]:
        directory = output / arm["name"]
        frozen = read_json(directory / "frozen.json")
        if frozen["protocol_sha256"] != digest(path) or any(
                digest(directory / file) != checksum for file, checksum in frozen["files"].items()):
            raise ValueError(f"Frozen arm changed at {directory}")
    warmup()
    set_operation_costs(read_json(COST))
    results = {}
    for arm in protocol["cases"]:
        directory = output / arm["name"]
        model = from_data(read_json(directory / "model.json")["program"])
        training = read_json(directory / "training.json")
        checkpoint = next((r for r in training["history"]
                           if r["validation"]["loss"] <= THRESHOLDS[arm["problem"]]), None)
        population = training["population"]
        events = population["trace"]
        uphill = uphill_ancestry(events, training["edits"])
        results[arm["name"]] = {"config": arm, "held_out": metrics(
            model, *observations(arm["problem"], arm["seed"], 4), "mse"), "structure": structure(model),
            "first_checkpoint_under_threshold_cpu_seconds": None if checkpoint is None else checkpoint["cpu_seconds"],
            "counts": training["counts"], "population_events": dict(Counter(e["event"] for e in events)),
            "uphill_ancestry_promotions": uphill,
            "distinct_uphill_steps_with_promotions": len({row["strongest_deterioration"]["id"] for row in uphill}),
            "peak_population": population["peak"], "developmental_cpu_by_occupancy": occupancy_time(population),
            "member_cpu": population["trajectories"],
            "history": [{k: v for k, v in row.items() if k != "program"} for row in training["history"]],
            **{key: training[key] for key in ("cpu_seconds", "wall_seconds", "peak_rss_mib", "termination")}}
    write_json(output / "trajectories.json", {"protocol_sha256": digest(path),
                                               "local_barrier": read_json(output / "local_barrier.json"),
                                               "arms": results})
    figure(output, results)


def figure(output, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(CASES), figsize=(11.6, 3.6), layout="constrained")
    for axis, case in zip(axes, CASES, strict=True):
        for row in results.values():
            config = row["config"]
            if config["problem"] != case:
                continue
            mode, seed = config["mode"], config["seed"]
            h = row["history"]
            axis.plot([p["cpu_seconds"] for p in h], [max(1e-12, p["validation"]["loss"]) for p in h],
                      ".-", color=f"C{MODES.index(mode)}", alpha=1. if seed == SEEDS[0] else .25,
                      label=mode if seed == SEEDS[0] else None)
        axis.set(title=case.replace("_", " ").capitalize(), xlabel="Training CPU seconds",
                 ylabel="Validation MSE", yscale="log")
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(output / "trajectories.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "train", "evaluate"), default="run", nargs="?")
    parser.add_argument("--cpu-seconds", type=float, default=8.)
    parser.add_argument("--wall-factor", type=float, default=5.)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.cpu_seconds <= 0. or args.wall_factor < 1.:
        parser.error("Use a positive CPU allowance and a wall factor of at least one")
    if args.action != "evaluate":
        freeze(args.output, protocol_for(args.cpu_seconds, args.cpu_seconds * args.wall_factor, args.seeds))
    if args.action != "train":
        evaluate(args.output)


if __name__ == "__main__":
    main()
