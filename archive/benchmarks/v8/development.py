"""Matched-CPU v8 evidence and population controls with frozen learned programs."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from rca.approximate import learn_approx, metrics, warmup
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, subterms, term, to_data


ROOT = Path("results/v8/development")
COST = Path("results/v6/cost_model.json")
SPLITS = ("fit", "comparative", "validation", "promotion", "held_out")
SIZES = (32768, 4096, 4096, 2048, 16384)
SEEDS = (59, 60, 61)
THRESHOLDS = {"simple": 1., "nested": 1.5, "local_barrier": 1.5}


@dataclass(frozen=True, slots=True)
class Arm:
    problem: str
    seed: int
    population: int
    evidence_policy: str = "progressive"

    @property
    def name(self):
        return f"{self.problem}-{self.seed}-p{self.population}-{self.evidence_policy}"


def experiment_arms(suite):
    rows = []
    if suite in ("integrated", "all"):
        sizes = (1, 2, 4)
        for seed in SEEDS:
            rows.extend(Arm("simple", seed, capacity) for capacity in sizes)
            rows.extend(Arm("simple", seed, 4, policy) for policy in ("full", "fit_only"))
        rows.extend(Arm("nested", SEEDS[0], capacity) for capacity in sizes)
    if suite in ("trap", "all"):
        rows.extend(Arm("local_barrier", SEEDS[0], capacity) for capacity in (1, 4))
    return rows


def observations(problem, seed, split):
    rng = np.random.default_rng(np.random.SeedSequence((seed, split, 881)))
    n = SIZES[split]
    if problem == "local_barrier":
        # The full pools balance all sixteen patterns. Partial prefixes need
        # not have exactly zero marginal association.
        patterns = np.array(list(product((-1, 1), repeat=4)), dtype=np.int32)
        x = np.repeat(patterns, n // len(patterns), axis=0)
        rng.shuffle(x)
        y = 1.5 * np.prod(x, axis=1) + .01 * x[:, 0]
        return x, y
    x = rng.integers(-5, 6, (n, 14 if problem == "nested" else 8), dtype=np.int32)
    if problem == "nested":
        inner = np.where(x[:, 3] > 1, 1.5 * x[:, 5] - .5 * x[:, 2], -x[:, 5] + .25 * x[:, 2])
        other = .75 * np.abs(x[:, 5] - x[:, 2]) + .5 * x[:, 11]
        y = np.where(x[:, 9] > 0, inner, other)
    else:
        y = np.where(x[:, 5] > 1, 1.7 * x[:, 2], -.65 * x[:, 2]) + .32 * x[:, 7]
    return x, y + rng.normal(0., .65, len(x))


def barrier_reference(seed):
    parent = term("scalar", 0.)
    split = term("choose", term("threshold", term("at", 0), 0.), term("scalar", -.01), term("scalar", .01))
    # This is only a frozen local comparison. It is never passed to the learner.
    x, y = observations("local_barrier", seed, 1)
    old, new = (metrics(node, x, y, "mse") for node in (parent, split))
    return {"parent": to_data(parent), "local_split": to_data(split), "metrics": {"parent": old, "local_split": new},
            "comparative_objective_disadvantage": new["objective"] - old["objective"]}


def protocol_for(arms, cpu, wall):
    tracked = [Path(__file__).resolve().relative_to(Path.cwd()), COST, *sorted(Path("rca").glob("*.py"))]
    return {"cpu_seconds_per_arm": cpu, "wall_limit_seconds_per_arm": wall,
            "thresholds": THRESHOLDS, "split_rows": dict(zip(SPLITS, SIZES, strict=True)),
            "arms": [asdict(arm) for arm in arms], "sources": {str(path): digest(path) for path in tracked}}


def train(output, cpu, wall, arms):
    setup = warmup()
    set_operation_costs(read_json(COST))
    output.mkdir(parents=True, exist_ok=True)
    protocol = protocol_for(arms, cpu, wall)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError(f"The frozen comparison protocol differs in {output}")
    write_json(protocol_path, protocol)
    if any(arm.problem == "local_barrier" for arm in arms):
        write_json(output / "local_barrier.json", barrier_reference(SEEDS[0]))
    for arm in arms:
        directory = output / arm.name
        directory.mkdir(exist_ok=True)
        if (directory / "frozen.json").exists():
            continue
        xs, ys = zip(*(observations(arm.problem, arm.seed, split) for split in range(4)), strict=True)
        result = learn_approx(xs, ys, task="mse", name=arm.name, seed=arm.seed, seconds=wall,
                              cpu_seconds=cpu, population=arm.population, evidence_policy=arm.evidence_policy)
        serialized = to_data(result.pop("program"))
        language = {"definitions": result.pop("library"), "abstractions": result.pop("abstractions")}
        files = {"model.json": {"task": "mse", "program": serialized}, "training.json": result,
                 "language.json": language}
        for filename, record in files.items():
            write_json(directory / filename, record)
        write_json(directory / "frozen.json", {"config": asdict(arm), "generic_warmup": setup,
                                              "environment": environment(), "protocol_sha256": digest(protocol_path),
                                              "files": {name: digest(directory / name) for name in files}})
        (directory / "README.md").write_text(f"# {arm.name}\n\n"
                                              "[Model](model.json), [training](training.json), "
                                              "[language](language.json), and [checksums](frozen.json).\n")
        print(f"{arm.name}: {result['cpu_seconds']:.2f} CPU s, "
              f"validation MSE {result['metrics']['validation']['loss']:.5f}", flush=True)


def design_from_protocol(output):
    protocol = read_json(output / "protocol.json")
    arms = [Arm(**arm) for arm in protocol["arms"]]
    if protocol != protocol_for(arms, protocol["cpu_seconds_per_arm"], protocol["wall_limit_seconds_per_arm"]):
        raise ValueError("The frozen seeds, objective, observation generators or implementation changed")
    return protocol, arms


def validated_paths(output, arms):
    paths = []
    for arm in arms:
        directory = output / arm.name
        frozen = read_json(directory / "frozen.json")
        if frozen["protocol_sha256"] != digest(output / "protocol.json"):
            raise ValueError(f"Protocol differs from frozen arm {arm.name}")
        if any(digest(directory / path) != checksum for path, checksum in frozen["files"].items()):
            raise ValueError(f"Frozen arm {arm.name} changed")
        paths.append(directory)
    return paths


def lineage(population):
    events = [event for event in population.get("trace", ()) if event["event"] in ("promotion", "provisional")]
    graph = {event["id"]: event for event in events}
    routes = []
    for event in events:
        if event["event"] != "promotion":
            continue
        chain, current = [], event
        while current is not None:
            chain.append(current)
            current = graph.get(current["parent"])
        roots = [prior for prior in reversed(chain)
                 if prior["event"] == "provisional" and prior["delta"] > 1e-8]
        if roots:
            routes.append({"promotion": event["id"], "comparative_deterioration": roots[0]["delta"],
                           "opportunity": roots[0]["opportunity"],
                           "lineage": [node["id"] for node in reversed(chain)],
                           "after": event["after"], "before": event["before"]})
    return routes


def evaluate(output):
    protocol, arms = design_from_protocol(output)
    paths = validated_paths(output, arms)
    warmup()
    set_operation_costs(read_json(COST))
    report = {}
    for arm, directory in zip(arms, paths, strict=True):
        model = from_data(read_json(directory / "model.json")["program"])
        training = read_json(directory / "training.json")
        population = training.get("population", {})
        events = Counter(event["event"] for event in population.get("trace", ()))
        checkpoint = next((point for point in training["history"]
                           if point.get("validation", {}).get("loss", np.inf) <= THRESHOLDS[arm.problem]), None)
        checkpoints = [{key: row[key] for key in ("cpu_seconds", "wall_seconds", "validation") if key in row}
                       for row in training["history"] if row.get("validation")]
        independent = metrics(model, *observations(arm.problem, arm.seed, 4), "mse")
        report[arm.name] = {"held_out": independent, "config": asdict(arm), "program_bytes": compile_native(model).size_bytes,
                            "distinct_structure": dict(Counter(node.op for node in subterms(model))),
                            "termination": training.get("termination"), "cpu_seconds": training["cpu_seconds"],
                            "wall_seconds": training["wall_seconds"], "peak_rss_mib": training["peak_rss_mib"],
                            "counts": training["counts"], "population_events": dict(events),
                            "population_peak": population.get("peak"), "uphill_ancestry_promotions": lineage(population),
                            "validation_threshold": THRESHOLDS[arm.problem],
                            "first_checkpoint_under_threshold_cpu_seconds": None if checkpoint is None else checkpoint["cpu_seconds"],
                            "checkpoints": checkpoints, "frozen_path": f"{arm.name}/frozen.json"}
    summary = {"protocol": protocol, "arms": report}
    if (output / "local_barrier.json").exists():
        summary["local_barrier_reference"] = read_json(output / "local_barrier.json")
    write_json(output / "development.json", summary)
    plot(output, report)


def plot(output, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = []
    if any(row["config"]["problem"] == "simple" for row in report.values()):
        cases = [("Evidence policy · population four", "simple", "evidence_policy"),
                 ("Population capacity · simple", "simple", "population"),
                 ("Population capacity · nested", "nested", "population")]
    if any(row["config"]["problem"] == "local_barrier" for row in report.values()):
        cases.append(("Population capacity · local barrier", "local_barrier", "population"))
    fig, axes = plt.subplots(1, len(cases), squeeze=False, figsize=(4.3 * len(cases), 3.4), layout="constrained")
    for axis, (title, problem, factor) in zip(axes[0], cases, strict=True):
        colors = {}
        for record in report.values():
            config = record["config"]
            if config["problem"] != problem or (factor == "population" and config["evidence_policy"] != "progressive"):
                continue
            if factor == "evidence_policy" and config["population"] != 4:
                continue
            label = str(config[factor]).replace("_", " ")
            if label not in colors:
                colors[label] = f"C{len(colors)}"
            data = [row for row in record["checkpoints"] if "cpu_seconds" in row]
            axis.plot([d["cpu_seconds"] for d in data], [d["validation"]["loss"] for d in data],
                      marker=".", color=colors[label], alpha=.85 if config["seed"] == SEEDS[0] else .32,
                      label=label if config["seed"] == SEEDS[0] else None)
        axis.set(title=title, xlabel="Training CPU seconds", ylabel="Validation MSE", yscale="log")
        axis.legend(frameon=False)
    fig.savefig(output / "development_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate", "run"), nargs="?", default="run")
    parser.add_argument("--suite", choices=("all", "integrated", "trap"), default="all")
    parser.add_argument("--cpu-seconds", type=float, default=10.)
    parser.add_argument("--wall-factor", type=float, default=2.)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.cpu_seconds <= 0. or args.wall_factor < 1.:
        parser.error("--cpu-seconds must be positive and --wall-factor must be at least one")
    if args.mode in ("train", "run"):
        train(args.output, args.cpu_seconds, args.cpu_seconds * args.wall_factor, experiment_arms(args.suite))
    if args.mode in ("evaluate", "run"):
        evaluate(args.output)


if __name__ == "__main__":
    main()
