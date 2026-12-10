"""Measure whether narrow autonomous donors improve composition on a fresh wide client."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_transfer import captures, observations
from rca.approximate import learn_approx, metrics, warmup
from rca.library import Library
from rca.native import set_operation_costs
from rca.representation import from_data, to_data
from .baseline_composition import inputs
from .composition import TargetTrace, structure

ROOT = Path("results/v82/cumulative")
DONORS = tuple({"name": f"absolute-{i}", "width": 14, "index": 92 + i, "noise": .45,
                "terms": [(hi, hi - 5)], "coefficients": [1.25], "lag": 5, "rule": "mixed"}
               for i, hi in enumerate((5, 7, 10, 12)))
CLIENT_SEED = 67
CONDITIONS = ("empty", "bound", "autonomous", "supplied")


def episode(spec, task, library, label, cpu, abstract):
    started = perf_counter(), process_time()
    xs, ys = zip(*(observations(spec, task, split) for split in range(4)), strict=True)
    trace = TargetTrace(task)
    with ExitStack() as stack:
        trace.install(stack)
        result = learn_approx(xs, ys, library, task="mse", started=started, seed=spec["seed"],
                              abstract=abstract, name=label, cpu_seconds=cpu, seconds=cpu * 8,
                              development="nonmonotonic", verification="reject", docking=True)
    root = result["program"]
    return {"program": to_data(root), "task": task["name"], "label": label,
            "selected_ast": structure(root, task), "motifs": captures((root,), task),
            "history": [{"cpu_seconds": h["cpu_seconds"], "loss": h["validation"]["loss"]}
                        for h in result["history"]], "target_funnel": dict(trace.resources),
            "target_funnel_examples": trace.examples,
            **{key: result[key] for key in ("cpu_seconds", "wall_seconds", "counts", "metrics",
                                           "phases", "knowledge", "composition", "abstraction_counts")
               if key in result}}


def run(output, donor_cpu, client_cpu):
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "protocol.json"
    if metadata.exists():
        raise FileExistsError(metadata)
    source, archive, data, client = inputs()
    write_json(metadata, {
        "source_protocol": digest(source), "source_archive": digest(archive),
        "generator_sha256": digest(Path("benchmarks/v8/language_transfer.py")),
        "study_sha256": digest(Path(__file__)), "sources": {p.as_posix(): digest(p) for p in
                                                          sorted(Path("rca").glob("*.py"))},
        "conditional_seed": CLIENT_SEED, "conditional": client, "donors": DONORS,
        "conditions": CONDITIONS, "observation_seeds": {"donors": data["seed"], "clients": CLIENT_SEED},
        "donor_cpu_allowance": donor_cpu, "client_cpu_allowance": client_cpu,
        "wall_factor": 8, "conditions_use_one_archive": "bound, autonomous and supplied",
        "environment": environment(),
    })
    setup = warmup()
    set_operation_costs(read_json(Path("results/v8/language_transfer.json"))["setup"]["native"]["operation_cost_us"])
    shared = Library()
    donors = []
    for item in DONORS:
        arm = episode(data, item, shared, item["name"], donor_cpu, True)
        arm["templates_acquired_total"] = shared.language.snapshot()
        donors.append(arm)
        print(arm["task"], f"{arm['cpu_seconds']:.2f} CPU s",
              f"validation MSE {arm['metrics']['validation']['loss']:.4f}", flush=True)
    archive_path = output / "language.json"
    write_json(archive_path, {"bound": shared.snapshot(), "autonomous": shared.language.snapshot(),
                              "supplied": [data["supplied_abstraction"]]})
    archive = read_json(archive_path)
    configs = {"empty": ((), ()), "bound": (archive["bound"], ()),
               "autonomous": (archive["bound"], archive["autonomous"]),
               "supplied": (archive["bound"], archive["supplied"])}
    spec = data | {"seed": CLIENT_SEED}
    clients = []
    for condition, (bound, templates) in configs.items():
        arm = episode(spec, client, Library.restore(bound, abstractions=templates), condition, client_cpu, False)
        clients.append(arm)
        print(condition, f"{arm['cpu_seconds']:.2f} CPU s",
              f"validation MSE {arm['metrics']['validation']['loss']:.4f}", flush=True)
    frozen = output / "frozen.json"
    write_json(frozen, {"protocol_sha256": digest(metadata), "language_sha256": digest(archive_path),
                        "donors": donors, "clients": clients})
    records = read_json(frozen)
    for task, row in zip(DONORS, records["donors"], strict=True):
        x, y = observations(data, task, 4)
        row["holdout"] = metrics(from_data(row["program"]), x, y, "mse")
    x, y = observations(spec, client, 4)
    acquisition = sum(arm["cpu_seconds"] for arm in records["donors"])
    for row in records["clients"]:
        row["holdout"] = metrics(from_data(row["program"]), x, y, "mse")
        row["client_only_cpu_seconds"] = row["cpu_seconds"]
        row["acquisition_inclusive_cpu_seconds"] = row["cpu_seconds"] + (0 if row["label"] == "empty" else acquisition)
    write_json(output / "cumulative.json", {"warmup": setup, "frozen_sha256": digest(frozen),
                                            "donor_acquisition_cpu_seconds": acquisition, **records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--donor-cpu-seconds", type=float, default=2.5)
    parser.add_argument("--client-cpu-seconds", type=float, default=4.)
    args = parser.parse_args()
    run(args.output, args.donor_cpu_seconds, args.client_cpu_seconds)


if __name__ == "__main__":
    main()
